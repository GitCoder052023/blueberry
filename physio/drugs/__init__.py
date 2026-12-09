"""Drug layer: orders -> pharmacokinetics (per drug) -> pharmacodynamics -> patient.

Each drug is a `DrugDef`: a linear PK model (physio/drugs/pk.py) plus a list of `Effect`s.
An effect has a *driver* (effect-site concentration, plasma concentration, or the rate at which
unchanged drug enters the urine, which is what reaches tubular targets such as NKCC2), a
*target* (a slow-layer signal such as ``loop_block`` or a CV parameter), and a potency.

Drugs acting on the same target combine by Loewe additivity: each drug contributes
driver / EC50 (its "potency-equivalent" units), the contributions are summed, and the target's
shared sigmoid (emax, hill) is applied once. So 40 mg furosemide plus an equipotent bumetanide
dose acts like 80 mg furosemide, not like two independent half-blocks.

Orders: ``give`` (bolus by route), ``infuse`` (continuous IV rate, dose-unit per hour), ``stop``.
State lives in ``self.s`` so the patient's snapshot/restore covers it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..patient import Module
from .pk import PK, DrugState, PKModel, emax


@dataclass(frozen=True)
class Target:
    """A shared pharmacodynamic target (e.g. NKCC2): one sigmoid for all drugs acting on it."""
    name: str
    kind: str                   # "signal": writes pt.signals[name]; "effect": pt.set_effect(name, ...)
    emax: float                 # signal: maximal value (e.g. 1.0 = full block); effect: maximal fractional change
    hill: float = 1.0
    provenance: str = ""


@dataclass(frozen=True)
class Effect:
    target: str
    driver: str                 # "ce" (effect site), "cp" (plasma), "urine" (amount/min entering urine)
    ec50: float                 # in driver units (dose-unit/L, or dose-unit/min for "urine")
    provenance: str = ""


@dataclass(frozen=True)
class DrugDef:
    name: str
    unit: str                   # dose unit: mg, mcg, units, mmol
    pk: PKModel
    effects: tuple[Effect, ...] = ()
    provenance: dict = field(default_factory=dict)   # PK parameter -> source key / calibrated label


class Drugs(Module):
    name = "drugs"

    def __init__(self, formulary: dict[str, DrugDef], targets: dict[str, Target]) -> None:
        super().__init__()
        self.formulary = formulary
        self.targets = targets
        self._pk: dict[str, PK] = {}

    # ------------------------------------------------------------------ lifecycle
    def init(self, pt) -> None:
        self.s = {"state": {}, "orders": []}
        self._pk = {}

    def _engine(self, pt, name: str) -> PK:
        if name not in self._pk:
            self._pk[name] = PK(self.formulary[name].pk, pt.spec.weight_kg)
        return self._pk[name]

    def _state(self, name: str) -> DrugState:
        st = self.s["state"].get(name)
        if st is None:
            st = self.s["state"][name] = DrugState()
        return st

    # ------------------------------------------------------------------ orders
    def give(self, pt, name: str, amount: float, route: str = "iv") -> None:
        if name not in self.formulary:
            raise KeyError(f"unknown drug {name!r}")
        self._engine(pt, name).bolus(self._state(name), float(amount), route)
        self.s["orders"].append((pt.t, name, "give", float(amount), route))

    def infuse(self, pt, name: str, rate_per_h: float) -> None:
        if name not in self.formulary:
            raise KeyError(f"unknown drug {name!r}")
        self._state(name).infusion = max(float(rate_per_h), 0.0)
        self.s["orders"].append((pt.t, name, "infuse", float(rate_per_h), "iv"))

    def stop(self, pt, name: str) -> None:
        if name in self.s["state"]:
            self.s["state"][name].infusion = 0.0
        self.s["orders"].append((pt.t, name, "stop", 0.0, ""))

    # ------------------------------------------------------------------ stepping
    @staticmethod
    def _gfr_rel(pt) -> float:
        try:
            fr = pt.module("fluid_renal")
        except KeyError:
            return 1.0
        return fr.gfr_rel()

    def step(self, pt, dt: float, o: dict) -> None:
        gfr_rel = self._gfr_rel(pt)
        units: dict[str, float] = {}
        for name, st in self.s["state"].items():
            d = self.formulary[name]
            pk = self._engine(pt, name)
            pk.step(st, dt / 3600.0, gfr_rel)
            for e in d.effects:
                if e.driver == "ce":
                    drv = pk.ce(st)
                elif e.driver == "cp":
                    drv = pk.cp(st)
                elif e.driver == "urine":
                    drv = pk.renal_excretion_rate(st, gfr_rel) / 60.0      # dose-unit per min
                else:
                    raise ValueError(e.driver)
                units[e.target] = units.get(e.target, 0.0) + max(drv, 0.0) / e.ec50
        for tname, tgt in self.targets.items():
            u = units.get(tname, 0.0)
            val = emax(u, tgt.emax, 1.0, tgt.hill) if u > 0 else 0.0
            if tgt.kind == "signal":
                if u > 0 or tname in pt.signals:
                    pt.signals[tname] = val
            elif tgt.kind == "effect":
                pt.set_effect(tname, "drugs", 1.0 + val)
            else:
                raise ValueError(tgt.kind)

    # ------------------------------------------------------------------ observation
    def outputs(self, pt) -> dict[str, float]:
        out = {}
        for name, st in self.s["state"].items():
            pk = self._engine(pt, name)
            out[f"drug_{name}_cp"] = pk.cp(st)
            out[f"drug_{name}_urine_cum"] = st.renal_excreted
            if not math.isfinite(out[f"drug_{name}_cp"]):
                raise FloatingPointError(name)
        return out
