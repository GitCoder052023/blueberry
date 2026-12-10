"""Calibrate the arterial baroreflex (Ursino 1998 structure) and heart-rate variability against cited
autonomic tests, jointly (the reflex shapes the variability, and the variability changes the reflex tests).

Run after the circulation fit (tools/calibrate_cv.py): the reflex acts on that circulation. The resting
state is unchanged by construction (calibrate_reflex_reference puts every effector at zero at rest); the
fit changes only how strongly and how fast the reflex responds.

Loss (validation/targets/autonomic.yaml), each measured with the same protocol and metric code as the
scorecard (validation/experiments/cv.py, validation/bindings/autonomic.py):
  - auto.baro.young_men_cardiac_gain        pressor-ramp R-R/SBP slope, 21 [9, 33] ms/mmHg
  - auto.valsalva.ratio_young_men           Valsalva ratio, 40 mmHg for 15 s, 2.01 [1.68, 2.49]
  - auto.valsalva.strain_duration_response  ratio and late phase II diastolic rise after 10 s and 15 s
  - auto.valsalva.phases                    every phase present (the binding's thresholds, with margin)
  - auto.hrv.sdnn_5min, auto.hrv.rmssd_5min  5 min at rest: 50 [32, 93] and 42 [19, 75] ms
  - auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio   21.1 [3, 39] bpm and 1.35 [1.0, 1.71]
  - auto.baro.control_spontaneous_gain      sequence-method BRS at rest, 9.4 [3, 16] ms/mmHg
  - guard (structural, not a target): beat-to-beat SBP SD at rest <= 8 mmHg, against reflex instability
Held out as independent checks: haemorrhage 1 L and ATLS classes (cv.hemorrhage.*), blood donation
(auto.donation.*), atrial pacing MAP change.

    uv run python tools/calibrate_reflex.py --report
    uv run python tools/calibrate_reflex.py --maxiter 40 -j 9      # writes tools/out/reflex_calib.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from validation.cool import DEFAULT_JOBS, background_self  # noqa: E402
import physio.cv_core as cv  # noqa: E402
from physio.cvsim import CVSim, calibrate_reflex_reference  # noqa: E402
from physio.params import DEFAULTS, default_params  # noqa: E402
from validation.bindings.autonomic import (deep_breathing_metrics, ramp_brs,  # noqa: E402
                                           spontaneous_brs_from, valsalva_metrics)
from validation.experiments.cv import deep_breathing_on, pressor_ramp_on, valsalva_on  # noqa: E402

# (name, low, high, log-scale). Time constants and delays stay at the Ursino 1998 values.
PARAMS = [
    ("br_ka", 6.0, 40.0, True),        # afferent sigmoid slope (mmHg): saturation of the carotid sinus input
    ("g_tv", 0.03, 0.5, True),         # vagal effect on heart period
    ("g_ts", -0.5, -0.03, False),      # sympathetic effect on heart period
    ("g_rspl", 0.05, 1.0, True),       # splanchnic arteriolar resistance
    ("g_roth", 0.1, 1.5, True),        # other (muscle, skin) arteriolar resistance
    ("g_vuspl", -600.0, -40.0, False),  # splanchnic unstressed volume
    ("g_vuoth", -400.0, -20.0, False),  # other unstressed volume
    ("g_elv", 0.05, 0.5, True),        # LV contractility
    ("g_erv", 0.05, 0.5, True),        # RV contractility
    ("rsa_k", 0.05, 1.0, True),        # respiratory gating of cardiac vagal outflow
    ("n_sd_sym", 0.01, 0.5, True),     # central sympathetic fluctuation (relative SD)
    ("n_sd_vag", 0.01, 0.5, True),     # central vagal fluctuation (relative SD)
    ("n_tau", 0.25, 20.0, True),       # their correlation time, s (r1 ended at the old lower bound, 1 s)
]
FIT = list(PARAMS)       # the entries being fitted (--only); the others stay at FIXED
FIXED: dict = {}

# (metric, centre, scale, kind): "c" two-sided; "lo" penalise only below centre; "hi" only above
GOALS = [
    ("brs_ramp", 21.0, 6.0, "c"),
    ("ratio15", 2.01, 0.2, "c"),
    ("ratio10", 1.86, 0.2, "c"),
    ("dbp_rise15", 17.3, 5.0, "c"),
    ("dbp_rise10", 8.6, 3.0, "c"),
    # auto.valsalva.phases: the binding's thresholds x1.5 as margin
    ("phase1_rise", 7.5, 2.0, "lo"),
    ("phase2e_fall", 7.5, 2.0, "lo"),
    ("strain_tachy", 7.5, 2.0, "lo"),
    ("phase2l_recovery", 4.5, 1.5, "lo"),
    ("phase3_drop", 4.5, 1.5, "lo"),
    ("phase4_overshoot", 7.5, 2.0, "lo"),
    ("phase4_brady", 4.5, 1.5, "lo"),
    ("sbp_sd_rest", 8.0, 1.5, "hi"),
    ("sdnn", 50.0, 12.0, "c"),
    ("rmssd", 42.0, 10.0, "c"),
    ("db_hr_diff", 21.1, 6.0, "c"),
    ("db_ei", 1.35, 0.1, "c"),
    ("brs_seq", 9.4, 3.0, "c"),
]
ACTIVE = [g[0] for g in GOALS]   # goals in the loss (--goals)
GROUPS = {"rest": ("sbp_sd_rest", "sdnn", "rmssd", "brs_seq"), "deep": ("db_hr_diff", "db_ei"),
          "ramp": ("brs_ramp",)}   # every other goal comes from the two Valsalva protocols


def _setup(fit_names, fixed, active) -> None:
    """Restrict the fit to some parameters and goals (also run in each worker process)."""
    global FIT, FIXED, ACTIVE
    FIT = [e for e in PARAMS if e[0] in fit_names]
    FIXED = dict(fixed)
    ACTIVE = list(active)


def _worker_init(fit_names, fixed, active) -> None:
    background_self()
    _setup(fit_names, fixed, active)


def evaluate(overrides: dict, need=None) -> dict:
    """Metrics of a parameter set; `need` (goal names) skips the protocols no listed goal uses."""
    need = set(need) if need is not None else {g[0] for g in GOALS}
    want = {k: bool(need & set(v)) for k, v in GROUPS.items()}
    want["valsalva"] = bool(need - set().union(*GROUPS.values()))
    s = CVSim(params=default_params(**overrides), seed=0)
    calibrate_reflex_reference(s)
    s.settle(60.0)
    snap = s.snapshot()
    m: dict[str, float] = {}
    if want["rest"]:
        _rest(s, m)
        s.restore(snap)
    if want["deep"]:
        db = deep_breathing_metrics(deep_breathing_on(s))
        m["db_hr_diff"], m["db_ei"] = db["hr_diff"], db["ei"]
        s.restore(snap)
    if want["ramp"]:
        m["brs_ramp"] = ramp_brs(pressor_ramp_on(s, 1.6, 30.0, 30.0))
        s.restore(snap)
    if want["valsalva"]:
        v15 = valsalva_metrics(valsalva_on(s, 40.0, 15.0))
        s.restore(snap)
        v10 = valsalva_metrics(valsalva_on(s, 40.0, 10.0))
        m.update({k: v for k, v in v15.items() if k not in ("ratio", "late2_dbp_rise")})
        m["ratio15"], m["dbp_rise15"] = v15["ratio"], v15["late2_dbp_rise"]
        m["ratio10"], m["dbp_rise10"] = v10["ratio"], v10["late2_dbp_rise"]
    return {k: float(v) for k, v in m.items()}


def _rest(s: CVSim, m: dict) -> None:
    b = s.run(300.0).beats                     # cv.beats_rest: 5 min at rest
    m["sbp_sd_rest"] = float(np.std(b[:, cv.B_SBP])) if len(b) > 3 else float("nan")
    rr = 1000.0 * b[:, cv.B_RR]
    m["sdnn"] = float(np.std(rr))
    m["rmssd"] = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
    m["brs_seq"] = spontaneous_brs_from({"rr_ms": rr, "sbp": b[:, cv.B_SBP]})


def loss_terms(m: dict) -> dict:
    out = {}
    for k, c, sc, kind in GOALS:
        if k not in ACTIVE:
            continue
        x = m.get(k, float("nan"))
        if not np.isfinite(x):
            out[k] = 100.0
        elif kind == "lo":
            out[k] = ((c - x) / sc) ** 2 if x < c else 0.0
        elif kind == "hi":
            out[k] = ((x - c) / sc) ** 2 if x > c else 0.0
        else:
            out[k] = ((x - c) / sc) ** 2
    return out


def to_params(z: np.ndarray) -> dict:
    d = dict(FIXED)
    for (n, lo, hi, lg), u in zip(FIT, z):
        d[n] = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))) if lg else lo + u * (hi - lo)
    return d


def to_unit(d: dict) -> np.ndarray:
    z = []
    for n, lo, hi, lg in FIT:
        x = min(max(d[n], lo), hi)
        z.append((math.log(x) - math.log(lo)) / (math.log(hi) - math.log(lo)) if lg else (x - lo) / (hi - lo))
    return np.array(z)


def objective(z: np.ndarray) -> float:
    try:
        m = evaluate(to_params(z), ACTIVE)
    except Exception:  # noqa: BLE001 - numerical failure of a candidate
        return 1e6
    return float(sum(loss_terms(m).values()))


def report(d: dict, title: str) -> None:
    m = evaluate(d)
    terms = loss_terms(m)
    print(f"== {title}: loss {sum(terms.values()):.2f}")
    for k, c, sc, kind in GOALS:
        t = f"term {terms[k]:.2f}" if k in terms else "(not in loss)"
        print(f"  {k:18s} {m.get(k, float('nan')):9.3f}   goal {c:g} ({kind}, scale {sc:g})   {t}")


def main() -> None:
    background_self()
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--maxiter", type=int, default=40)
    ap.add_argument("--popsize", type=int, default=8)
    ap.add_argument("-j", "--jobs", type=int, default=DEFAULT_JOBS)
    ap.add_argument("--start", default=None, help="JSON file of parameter values to start from")
    ap.add_argument("--out", default=str(ROOT / "tools" / "out" / "reflex_calib.json"))
    ap.add_argument("--only", default=None, help="comma-separated parameters to fit; the rest stay fixed")
    ap.add_argument("--goals", default=None, help="comma-separated goals in the loss (default: all)")
    a = ap.parse_args()
    base = {n: DEFAULTS[n][0] for n, *_ in PARAMS}
    x0 = dict(base)
    if a.start:
        x0.update(json.loads(Path(a.start).read_text())["params"])
    fit_names = a.only.split(",") if a.only else [n for n, *_ in PARAMS]
    unknown = set(fit_names) - {n for n, *_ in PARAMS}
    if unknown:
        raise SystemExit(f"unknown parameters: {sorted(unknown)}")
    if not a.only:
        base = x0                                 # whole fit: --start sets every value
    fixed = {n: base[n] for n, *_ in PARAMS if n not in fit_names}
    active = a.goals.split(",") if a.goals else [g[0] for g in GOALS]
    _setup(fit_names, fixed, active)
    base = {**fixed, **{n: x0[n] for n in fit_names}}
    if a.report:
        report(base, "start")
        return
    from scipy.optimize import differential_evolution

    def fitted(z) -> dict:   # only the fitted parameters go to the output (apply_cv_calib relabels each one)
        return {n: v for n, v in to_params(z).items() if n in fit_names}
    t0 = time.time()
    hist = []

    def cb(xk, convergence=None):
        f = objective(xk)
        hist.append(f)
        print(f"  gen {len(hist):3d}  best {f:9.3f}  ({time.time() - t0:5.0f} s)", flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"loss": f, "params": fitted(xk)}, indent=1))

    from multiprocessing import Pool
    pool = (Pool(a.jobs, initializer=_worker_init, initargs=(fit_names, fixed, active))   # efficiency cores
            if a.jobs > 1 else None)
    try:
        r = differential_evolution(objective, [(0.0, 1.0)] * len(FIT), x0=to_unit(base), maxiter=a.maxiter,
                                   popsize=a.popsize, seed=1, workers=pool.map if pool else 1, updating="deferred",
                                   polish=False, tol=1e-6, callback=cb, init="latinhypercube")
    finally:
        if pool:
            pool.close()
            pool.join()
    best = to_params(r.x)
    Path(a.out).write_text(json.dumps({"loss": float(r.fun), "params": fitted(r.x)}, indent=1))
    report(best, "best")


if __name__ == "__main__":
    main()
