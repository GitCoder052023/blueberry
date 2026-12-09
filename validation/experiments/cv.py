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


# ---------------------------------------------------------------------------- added 2026-12-10 (round 1)
SYSTEMIC = ("ao", "sa", "cer", "ren", "spl", "oth", "vc")


def _v0_eff(s: CVSim, comp: str) -> float:
    """Unstressed volume of a vascular compartment, including reflex/drug modulation."""
    if comp == "spl":
        return (s.get_param("spl_v0") + s.y[cv.STATE_NAMES.index("x_vuspl")]) * s.get_param("m_vu")
    if comp == "oth":
        return (s.get_param("oth_v0") + s.y[cv.STATE_NAMES.index("x_vuoth")]) * s.get_param("m_vu")
    return s.get_param(f"{comp}_v0")


@experiment("cv.volumes")
def volumes(ctx) -> dict:
    """Stressed volume and mean systemic filling pressure of the settled reference circulation.
    MSFP is the static estimate: systemic stressed volume / systemic compliance."""
    s = reference_sim(ctx.seed)
    s.run(5.0)
    v = {c: s.y[cv.STATE_NAMES.index("V_" + c)] for c in SYSTEMIC + ("pa", "pc", "pv")}
    stressed_sys = sum(v[c] - _v0_eff(s, c) for c in SYSTEMIC)
    comp_sys = sum(s.get_param(f"{c}_c") for c in SYSTEMIC)
    stressed_all = stressed_sys + sum(v[c] - s.get_param(f"{c}_v0") for c in ("pa", "pc", "pv"))
    return {"stressed_fraction": stressed_all / s.blood_volume(), "msfp_mmhg": stressed_sys / comp_sys,
            "stressed_systemic_ml": stressed_sys}


@experiment("cv.elastance")
def elastance(ctx) -> dict:
    """Effective LV end-systolic elastance (with reflex inotropy) and arterial elastance Ea = ESP/SV,
    ESP estimated as 0.9 x systolic pressure."""
    s = reference_sim(ctx.seed)
    o = measure(s, 30.0)
    ees = s.get_param("lv_ees") * s.get_param("m_elv") * (1.0 + s.y[cv.STATE_NAMES.index("x_elv")])
    ea = 0.9 * o["sbp_mmhg"] / o["sv_ml"]
    return {"ees": ees, "ea": ea, "ea_ees": ea / ees}


@experiment("cv.pacing")
def pacing(ctx, steps: tuple = (31.0, 51.0), step_min: float = 3.0) -> list[dict]:
    """Right-atrial pacing in steps above the resting rate; one sample per 30 s."""
    s = reference_sim(ctx.seed)
    base = measure(s, 30.0)
    out = [dict(base, t_min=0.0)]
    t = 0.0
    for dhr in steps:
        s.set_param("pace_rate", base["hr_bpm"] + dhr)
        for _ in range(int(step_min * 2)):
            o = measure(s, 30.0)
            t += 0.5
            out.append(dict(o, t_min=t))
    return out


@experiment("cv.valve")
def valve(ctx, param: str, value: float, settle_s: float = 90.0, **extra) -> dict:
    """Change one valve (or other) parameter, settle, and measure beat-level detail from waveforms:
    mean transaortic gradient during ejection, peak aortic jet velocity, LA v wave."""
    s = reference_sim(ctx.seed)
    s.set_param(param, value)
    for k, v in extra.items():
        s.set_param(k, v)
    s.settle(settle_s)
    res = s.run(20.0, wave_every=4)
    o = observables(res)
    w = res.wave
    F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}
    q = w[:, F["q_av"]]
    ej = q > 5.0
    grad = w[ej, F["p_lv"]] - w[ej, F["p_ao"]]
    o["av_mean_gradient_mmhg"] = float(grad.mean()) if ej.any() else float("nan")
    o["av_vmax_ms"] = float(q.max() / s.get_param("av_eoa") / 100.0)
    b = res.beats[1:]
    o["la_vwave_mmhg"] = float(np.mean(b[:, cv.B_LA_MAX])) if len(b) else float("nan")
    return o


@experiment("cv.volume_step")
def volume_step(ctx, frac: float, settle_s: float = 120.0, **params) -> dict:
    """Add (frac > 0) or remove blood volume in proportion to every compartment, optionally change
    parameters, settle, measure (cardiac function curve)."""
    s = reference_sim(ctx.seed)
    for k, v in params.items():
        s.set_param(k, v)
    s.y[:14] *= (1.0 + frac)
    s.settle(settle_s)
    return measure(s, 30.0)


@experiment("cv.tamponade")
def tamponade(ctx, co_fall: float = 0.35) -> dict:
    """Severe tamponade: the smallest effusion (25 mL steps) that lowers cardiac output by `co_fall`."""
    base = measure(reference_sim(ctx.seed), 30.0)
    ml = 0.0
    while ml < 2000.0:
        ml += 25.0
        o = ctx.get("cv.effusion", ml=ml)
        if o["co_lpm"] <= (1.0 - co_fall) * base["co_lpm"]:
            o = dict(o)
            o["effusion_ml"] = ml
            o["base"] = base
            return o
    raise RuntimeError("no effusion volume reached the cardiac-output fall")
