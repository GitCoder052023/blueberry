"""Multi-rate patient: the fast cardiovascular core plus slow physiological layers.

Time scales
-----------
* Cardiovascular core (physio/cv_core.py): 0.5 ms steps, beat-to-beat.
* Slow layers (renal/fluid, drugs, electrolytes, glucose, coagulation, labs...): one
  step every `dt_slow` seconds (default 10 s), using CV observables averaged over
  that interval.

Coupling
--------
* Slow layers never overwrite CV parameters directly. Each contributes a
  multiplicative factor per parameter (`set_effect`), and the patient composes
  base x product(factors) before every CV chunk. Absolute settings that are not
  multiplicative (e.g. effusion volume, rhythm) use `set_abs` (last writer wins,
  writers are recorded).
* Volume: the fluid layer owns plasma volume; changes are applied to the CV
  compartments with `add_blood_volume` (proportional to compartment volume).

Fast-forward
------------
`advance(seconds, mode="fast")` runs the CV core for `cv_window` seconds per slow
step instead of the whole step (quasi-steady circulation), which is ~5-10x cheaper
for multi-day runs. Use mode="full" whenever beat-level fidelity matters (acute
events, waveforms, alarms).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import cv_core as cv
from .cvsim import CVSim, calibrate_reflex_reference, observables
from .params import default_params


@dataclass
class PatientSpec:
    """Who the patient is. Disease modules and variability modify the defaults."""
    age: float = 40.0
    sex: str = "M"
    weight_kg: float = 70.0
    height_cm: float = 175.0
    hct: float = 0.43              # haematocrit (fraction)
    notes: str = ""

    @property
    def bsa_m2(self) -> float:
        # Mosteller formula
        return float(np.sqrt(self.height_cm * self.weight_kg / 3600.0))


class Module:
    """Base class for slow layers. Subclasses keep all state in `self.s` (dict of floats
    or numpy arrays) so snapshot/restore is generic."""
    name = "module"

    def __init__(self) -> None:
        self.s: dict[str, Any] = {}

    def init(self, pt: "Patient") -> None:  # called once, after the CV core is settled
        pass

    def step(self, pt: "Patient", dt: float, o: dict[str, float]) -> None:
        """Advance by dt seconds given CV observables `o` averaged over the last interval."""

    def outputs(self, pt: "Patient") -> dict[str, float]:
        """Observable values this module exposes (labs, volumes, rates...)."""
        return {}


@dataclass
class Patient:
    spec: PatientSpec = field(default_factory=PatientSpec)
    seed: int = 0
    dt_slow: float = 10.0
    cv_window: float = 6.0          # seconds of CV simulated per slow step in fast mode
    obs_tau: float = 20.0           # s, smoothing of CV observables passed to slow layers
    # s of circulation averaged to set the slow layers' resting references. Heart-rate variability and
    # slow autonomic fluctuations make short windows noisy: 6-s means of MAP vary with SD of about
    # 3 mmHg, and a 20-s sample left the kidneys calibrated to a pressure the patient does not keep
    # (plasma volume drifted +1.1% in 6 h).
    init_window: float = 300.0
    modules: list[Module] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.base = default_params()
        self.cv = CVSim(params=self.base.copy(), seed=self.seed)
        self._effects: dict[str, dict[str, float]] = {}
        # shared slow-layer channel: drug effects, intake rates, hormone-like signals
        self.signals: dict[str, float] = {}
        self._abs: dict[str, tuple[float, str]] = {}
        self.t = 0.0                # world time, s
        self.last_obs: dict[str, float] = {}
        self.slow_obs: dict[str, float] = {}
        self.log: list[tuple[float, str, str]] = []   # (t, source, message)
        self._initialised = False
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, 1]))

    # ------------------------------------------------------------------ setup
    def add(self, m: Module) -> "Patient":
        self.modules.append(m)
        return self

    def module(self, name: str) -> Module:
        for m in self.modules:
            if m.name == name:
                return m
        raise KeyError(name)

    def initialise(self, settle_s: float = 60.0) -> "Patient":
        """Calibrate reflex reference, settle the circulation, initialise slow layers."""
        self._compose()
        calibrate_reflex_reference(self.cv)
        self.cv.settle(settle_s)
        r = self.cv.run(self.init_window)
        self.last_obs = observables(r)
        self.slow_obs = {k: float(v) for k, v in self.last_obs.items()
                         if not k.startswith("_") and isinstance(v, (float, int, np.floating))}
        for m in self.modules:
            m.init(self)
        self._initialised = True
        return self

    # ------------------------------------------------------------------ effects
    def set_effect(self, param: str, source: str, factor: float) -> None:
        """Multiplicative effect of `source` on CV parameter `param` (1 = none)."""
        self._effects.setdefault(param, {})[source] = float(factor)

    def set_abs(self, param: str, value: float, source: str) -> None:
        self._abs[param] = (float(value), source)

    def _compose(self) -> None:
        p = self.base.copy()
        for name, srcs in self._effects.items():
            i = cv.PARAM_NAMES.index(name)
            f = 1.0
            for v in srcs.values():
                f *= v
            p[i] *= f
        for name, (v, _src) in self._abs.items():
            p[cv.PARAM_NAMES.index(name)] = v
        # keep reflex references (calibrated at initialisation) and state-dependent params
        for keep in ("br_sigref", "br_fevref"):
            i = cv.PARAM_NAMES.index(keep)
            p[i] = self.cv.params[i]
        self.cv.params[:] = p

    # ------------------------------------------------------------------ volume
    def blood_volume(self) -> float:
        return self.cv.blood_volume()

    def add_blood_volume(self, dv_ml: float) -> None:
        """Add (or remove, if negative) blood volume, spread over all vascular
        compartments in proportion to their current volume (slow exchange)."""
        v = self.cv.y[:14]
        tot = v.sum()
        if tot <= 0:
            return
        if dv_ml < 0 and -dv_ml > 0.5 * tot:
            raise ValueError("cannot remove more than half the blood volume in one step")
        self.cv.y[:14] = v * (1.0 + dv_ml / tot)

    # ------------------------------------------------------------------ running
    def advance(self, seconds: float, mode: str = "full") -> dict[str, float]:
        """Advance world time by `seconds`. Returns the last CV observables."""
        if not self._initialised:
            raise RuntimeError("call initialise() first")
        remaining = seconds
        while remaining > 1e-9:
            dt = min(self.dt_slow, remaining)
            self._compose()
            run_s = dt if mode == "full" else min(dt, self.cv_window)
            r = self.cv.run(run_s)
            o = observables(r)
            o["_beats"] = r.beats
            o["_atrial"] = r.atrial
            o["_t1"] = r.t1
            self.last_obs = o
            # slow layers see an exponentially smoothed view of the circulation (beat-to-beat and
            # respiratory variation in a short window would otherwise alias into renal signals)
            a = 1.0 - np.exp(-dt / self.obs_tau)
            for k, v in o.items():
                if k.startswith("_") or not isinstance(v, (float, int, np.floating)) or not np.isfinite(v):
                    continue
                prev = self.slow_obs.get(k)
                self.slow_obs[k] = float(v) if prev is None else prev + a * (float(v) - prev)
            for m in self.modules:
                m.step(self, dt, self.slow_obs)
            self.t += dt
            remaining -= dt
        return self.last_obs

    # ------------------------------------------------------------------ observation
    def observe(self) -> dict[str, float]:
        """All current observables: CV (last interval) + every module's outputs."""
        o = {k: v for k, v in self.last_obs.items() if not k.startswith("_")}
        for m in self.modules:
            o.update(m.outputs(self))
        o["t_s"] = self.t
        return o

    # ------------------------------------------------------------------ persistence
    def snapshot(self) -> dict:
        return {
            "t": self.t,
            "cv": self.cv.snapshot(),
            "base": self.base.copy(),
            "effects": copy.deepcopy(self._effects),
            "abs": copy.deepcopy(self._abs),
            "signals": copy.deepcopy(self.signals),
            "modules": [copy.deepcopy(m.s) for m in self.modules],
            "rng": copy.deepcopy(self.rng.bit_generator.state),
            "last_obs": copy.deepcopy({k: v for k, v in self.last_obs.items()}),
            "slow_obs": copy.deepcopy(self.slow_obs),
        }

    def restore(self, snap: dict) -> None:
        self.t = snap["t"]
        self.cv.restore(snap["cv"])
        self.base = snap["base"].copy()
        self._effects = copy.deepcopy(snap["effects"])
        self._abs = copy.deepcopy(snap["abs"])
        self.signals = copy.deepcopy(snap.get("signals", {}))
        for m, st in zip(self.modules, snap["modules"]):
            m.s = copy.deepcopy(st)
        self.rng.bit_generator.state = copy.deepcopy(snap["rng"])
        self.last_obs = copy.deepcopy(snap["last_obs"])
        self.slow_obs = copy.deepcopy(snap["slow_obs"])
        self._initialised = True
