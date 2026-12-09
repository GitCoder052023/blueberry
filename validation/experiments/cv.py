"""Cardiovascular / autonomic experiment protocols."""
from __future__ import annotations

import numpy as np

import physio.cv_core as cv
from physio.cvsim import CVSim, calibrate_reflex_reference, observables
from physio.params import default_params

from ..registry import experiment

_REF_SNAP: dict[int, dict] = {}


def reference_sim(seed: int = 0) -> CVSim:
    """A fresh copy of the calibrated, settled reference patient (healthy adult, supine)."""
    if seed not in _REF_SNAP:
        s = CVSim(params=default_params(), seed=seed)
        calibrate_reflex_reference(s)
        s.settle(60.0)
        _REF_SNAP[seed] = s.snapshot()
    s = CVSim(params=default_params(), seed=seed)
    s.restore(_REF_SNAP[seed])
    return s


def resp_pulsus(res, resp_rate: float) -> float:
    """Mean over complete breaths of (max - min) beat systolic pressure: the clinical
    paradoxical-pulse measurement (Korotkoff onset in expiration vs inspiration)."""
    b = res.beats[1:]
    if len(b) < 4:
        return float("nan")
    period = 60.0 / resp_rate
    idx = np.floor(b[:, cv.B_T_ONSET] / period).astype(int)
    vals = []
    for k in np.unique(idx)[1:-1]:  # drop partial first/last breaths
        sb = b[idx == k, cv.B_SBP]
        if len(sb) >= 2:
            vals.append(sb.max() - sb.min())
    return float(np.mean(vals)) if vals else float("nan")


def measure(sim: CVSim, seconds: float = 30.0) -> dict:
    res = sim.run(seconds)
    o = observables(res)
    o["pulsus_paradoxus_mmhg"] = resp_pulsus(res, sim.get_param("resp_rate"))
    o["_beats"] = res.beats
    return o


@experiment("cv.rest")
def rest(ctx) -> dict:
    return measure(reference_sim(ctx.seed), 60.0)


@experiment("cv.hemorrhage")
def hemorrhage(ctx, frac: float, minutes: float = 10.0, after_min: float = 0.0) -> dict:
    """Remove `frac` of total blood volume from the venous reservoirs at a constant rate
    over `minutes`, then wait `after_min`, then measure. No transcapillary refill or
    renal compensation (cardiovascular core only)."""
    s = reference_sim(ctx.seed)
    total = s.blood_volume() * frac
    i_spl = cv.STATE_NAMES.index("V_spl")
    i_oth = cv.STATE_NAMES.index("V_oth")
    n = int(minutes * 60)
    for _ in range(n):
        s.y[i_spl] -= 0.4 * total / n
        s.y[i_oth] -= 0.6 * total / n
        s.run(1.0)
    if after_min > 0:
        s.settle(after_min * 60.0)
    return measure(s, 30.0)


@experiment("cv.effusion")
def effusion(ctx, ml: float) -> dict:
    s = reference_sim(ctx.seed)
    s.set_param("peri_veff", ml)
    s.settle(60.0)
    return measure(s, 60.0)


@experiment("cv.rhythm")
def rhythm(ctx, code: int) -> dict:
    s = reference_sim(ctx.seed)
    s.set_param("rhythm", float(code))
    s.settle(60.0)
    return measure(s, 120.0)


@experiment("cv.param")
def param_change(ctx, name: str, value: float, settle_s: float = 90.0) -> dict:
    s = reference_sim(ctx.seed)
    s.set_param(name, value)
    s.settle(settle_s)
    return measure(s, 60.0)
