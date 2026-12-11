"""Calibrate the circulation (heart + vessels) against resting and dynamic targets.

The loss uses resting haemodynamics and volumes (validation/targets/cardiovascular.yaml), right-ventricular
CMR volumes and the respiratory variation of filling and caval flow (validation/targets/cv_respiration.yaml,
each with its paper's own comparison: validation/experiments/cv.py resp_target_metrics), the normal mitral
inflow pattern, the left ventricular ejection time (Weissler index), the open-loop Frank-Starling slope and
the response to atrial pacing. --no-breathing leaves out the 240-s breathing run (round-3 goals only).
Round 5 adds the left-atrial a and v waves, pulmonary-vein S/D/Ar inflow and the normal aortic ejection pulse
(acceleration time, peak flow per stroke volume, first-third share of the velocity-time integral, peak velocity).
Held out of the loss and used as independent checks afterwards: haemorrhage (cv.hemorrhage.*),
AF atrial kick, valve disease, tamponade and pulsus paradoxus.

    uv run python tools/calibrate_cv.py --report               # metrics of the current defaults
    uv run python tools/calibrate_cv.py --maxiter 60 -j 8      # optimise; writes tools/out/cv_calib.json

Deterministic: fixed seed for the simulator and the optimiser.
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
from physio.cvsim import CVSim, calibrate_reflex_reference, observables  # noqa: E402
from physio.params import DEFAULTS, default_params  # noqa: E402
from validation.experiments.cv import (as_jet_features, atrial_timing_features, atrial_volume_features,  # noqa: E402
                                      heart_volume_features, la_pv_features,  # noqa: E402
                                      ra_wave_features, resp_target_metrics, resp_variation,
                                      systolic_intervals)

# (name, low, high, log-scale)
PARAMS = [
    ("lv_ees", 1.2, 3.5, False), ("lv_vd", -10.0, 25.0, False), ("lv_p0", 0.1, 3.0, True),
    ("lv_lam", 0.010, 0.035, False), ("lv_v0", 20.0, 70.0, False),
    ("rv_ees", 0.35, 1.2, False), ("rv_p0", 0.1, 3.0, True), ("rv_lam", 0.005, 0.035, False),
    ("la_ees", 0.15, 0.7, False), ("la_p0", 0.1, 6.0, True), ("la_lam", 0.008, 0.10, True),
    ("ra_lam", 0.008, 0.10, True),
    ("mv_l", 5e-5, 6e-4, True), ("tv_l", 4e-5, 5e-4, True),
    ("v_tau1", 0.20, 0.40, False), ("v_tau2", 0.38, 0.65, False),   # double-Hill activation (act_shape 1)
    ("t0_heart", 0.55, 0.80, False),
    ("sa_c", 0.4, 2.0, False), ("ao_c", 0.03, 1.0, True),
    ("cer_ra", 4.0, 10.0, False), ("ren_ra", 3.0, 7.0, False), ("spl_ra", 2.5, 6.0, False),
    ("oth_ra", 1.8, 5.0, False),
    ("spl_c", 30.0, 90.0, False), ("oth_c", 25.0, 80.0, False),
    ("spl_v0", 500.0, 1100.0, False), ("oth_v0", 900.0, 1500.0, False),
    ("spl_rv", 0.08, 0.5, True), ("oth_rv", 0.06, 0.4, True),
    ("iap0", 2.0, 5.5, False),
    ("r_pa_pc", 0.02, 0.08, False), ("r_pc_pv", 0.01, 0.05, False),
    ("pa_c", 2.0, 6.0, False),
    # round 4: right-ventricular volumes and the central (thoracic great-vein) pool that sits between the
    # venous return and the right heart
    ("rv_vd", 0.0, 60.0, False), ("rv_v0", 20.0, 90.0, False),
    ("vc_c", 3.0, 20.0, True), ("vc_v0", 40.0, 200.0, False), ("r_vc_ra", 0.003, 0.03, True),
    # round 5: atrial electromechanical delay and contraction shape, atrioventricular-plane coupling, exponential
    # pulmonary veins (replaces the linear pv_c), ostial narrowing in atrial systole (bounded by lickfett2005:
    # 32.5% diameter fall read as one axis, 0.325, or isotropic, 0.544), and the proximal aorta (root resistance,
    # small root compliance) that shapes the ejection pulse
    ("a_emd", 0.0, 0.12, False), ("tc_a", 0.06, 0.14, False), ("tr_a", 0.06, 0.16, False),
    # k_avp bounded by la_reservoir_from_av_descent_estimate (round 6): AV-plane descent supplies 23-37 mL of LA
    # reservoir filling, k_avp about 0.22-0.37 with the measured or modelled atrial areas; k_tvp has no source and
    # stays calibrated to the RA phasic goals
    ("k_avp", 0.15, 0.40, False), ("k_tvp", 0.0, 0.8, False),
    ("pv_lam", 0.004, 0.03, True), ("pv_p0", 0.5, 8.0, True), ("pv_v0", 40.0, 110.0, False),
    ("pv_orif", 0.325, 0.544, False),
    ("r_ao_sa", 0.008, 0.15, True), ("av_l", 1e-4, 1.5e-3, True),
    # round 6: the rest of both atrial curves (passive offset and scale, active elastance and dead volume); the
    # atria were calibrated to pressures only and held far too little blood (rv_compliance.yaml)
    ("ra_p0", 0.2, 8.0, True), ("ra_v0", 0.0, 50.0, False), ("ra_ees", 0.06, 0.6, True), ("ra_vd", 0.0, 45.0, False),
    ("la_v0", 0.0, 50.0, False), ("la_vd", 0.0, 45.0, False),
]
# held at cited values during the fit (polaczek2019 total ostial area)
FIXED = {"pv_area": 6.03}
ROUND3 = 34          # PARAMS[:ROUND3] are the round-3 parameters

# goal: (metric, centre, scale, kind) ; kind "c" = (m - centre)/scale, "lo" = penalise only below centre,
# "band" = penalise only outside [centre, scale] (here centre=lo, scale=hi)
GOALS = [
    ("hr_bpm", 70.0, 8.0, "c"),              # cv.rest.hr (73; 51-98)
    ("sbp_mmhg", 116.0, 8.0, "c"),           # cv.rest.sbp
    ("dbp_mmhg", 69.0, 6.0, "c"),            # cv.rest.dbp
    ("ci", 3.0, 0.4, "c"),                   # cv.rest.ci (2.5-4.0)
    ("svr_dyn_s_cm5", 1050.0, 120.0, "c"),   # cv.rest.svr (800-1200)
    ("rap_mean_mmhg", 3.0, 1.5, "c"),        # cv.rest.rap
    ("pasp_mmhg", 25.0, 3.0, "c"),           # cv.rest.pasp
    ("mpap_mmhg", 14.0, 2.5, "c"),           # cv.rest.mpap
    ("pcwp_mmhg", 9.0, 2.0, "c"),            # cv.rest.pcwp
    ("lvedp_mmhg", 9.0, 2.0, "c"),           # cv.rest.lvedp
    ("pvr_wood", 1.0, 0.5, "c"),             # cv.rest.pvr (0.3-2.0)
    ("lvedv_ml", 166.0, 35.0, "c"),          # cv.cmr.lvedv_male (wide; conflicts with EF x CO at HR 70)
    ("lvef_pct", 58.0, 4.0, "c"),            # cv.cmr.lvef_male
    ("stressed_fraction", 0.30, 0.03, "c"),  # cv.volume.stressed_fraction
    ("msfp_mmhg", 8.0, 1.5, "c"),            # cv.volume.msfp (2-10; ~8 with reflexes blocked)
    ("cerebral_flow_mlmin", 750.0, 60.0, "c"),   # cv.flow.cerebral
    ("renal_blood_flow_mlmin", 1100.0, 100.0, "c"),  # cv.flow.renal
    ("splanchnic_flow_mlmin", 1250.0, 150.0, "c"),   # cv.flow.splanchnic (800-1500)
    ("ees", 2.3, 0.8, "c"),                  # cv.pv.ees
    ("ea_ees", 0.85, 0.15, "c"),             # cv.pv.ea_ees_ratio (0.6-1.2)
    ("cpo_w", 0.95, 0.10, "c"),              # cv.shock.cpo_normal (0.8-1.1)
    ("e_a", 1.4, 0.35, "c"),                 # mitral E/A at ~40 y (nagueh2009 Table 1: 1.53 / 1.28)
    ("dt_ms", 175.0, 20.0, "c"),             # E deceleration time at ~40 y (nagueh2009: 166 / 181 ms)
    ("lvet_index", 413.0, 10.0, "c"),        # cv.sti.lvet_index_male: LVET + 1.7 x HR, 413 +/- 10 ms
    ("starling_slope", 0.30, 0.10, "lo"),    # cv.pv.cardiac_function_curve (open loop, >= 0.3 L/min/mmHg)
    ("pace_co_pct", 0.0, 6.0, "c"),          # cv.rate.atrial_pacing
    ("pace_sv_pct", -43.0, 5.0, "c"),        # cv.rate.atrial_pacing
    ("pace_map", 4.0, 3.0, "c"),             # cv.rate.atrial_pacing
    # round 4. Right ventricle (Petersen 2017, men; scale = 1 SD) and RV/LV ratio (Altmayer 2016)
    ("rvedv_ml", 182.0, 36.0, "c"),          # cv.cmr.rvedv_male
    ("rvef_pct", 54.0, 6.0, "c"),            # cv.cmr.rvef_male
    ("rv_lv_edv_ratio", 1.1, 0.09, "c"),     # cv.cmr.rv_lv_edv_ratio_male
    # breathing (cv.resp.*): centre = reported mean, scale = 1 SD where reported, else a quarter of the band
    ("rvedv_insp_change_pct", 18.0, 8.0, "c"),
    ("rvsv_insp_change_pct", 21.0, 10.0, "c"),
    ("lvedv_exp_change_pct", 5.0, 7.0, "c"),
    ("lvsv_exp_change_pct", 4.0, 10.0, "c"),
    ("mpa_flow_insp_change_pct", 6.5, 2.5, "c"),
    ("ivc_flow_endinsp_change_pct", -17.2, 4.75, "c"),
    ("svc_vti_insp_exp_ratio", 1.34, 0.085, "c"),
    ("tricuspid_e_insp_change_pct", 15.0, 5.0, "c"),
    ("tricuspid_vti_insp_change_pct", 27.0, 6.5, "c"),
    ("mitral_e_insp_change_pct", -5.0, 3.75, "c"),
    ("mitral_vti_insp_change_pct", -16.0, 4.0, "c"),
    # round 5: left-atrial waves (cv.la.*), pulmonary-vein inflow (cv.pv_flow.*; velocity = flow / pv_area) and the
    # normal aortic ejection pulse (cv.flow.aortic_*); centre = reported mean, scale = a quarter of the band
    ("lap_a_wave_mmhg", 10.0, 3.0, "c"),     # cv.la.a_wave_normal (4-16)
    ("lap_v_wave_mmhg", 11.8, 3.7, "c"),     # cv.la.v_wave_normal (4.4-19.2)
    ("pv_sd_ratio", 1.21, 0.2, "c"),         # cv.pv_flow.sd_ratio_normal (0.81-1.61)
    ("pv_ar_cms", 23.0, 3.0, "c"),           # cv.pv_flow.ar_velocity_normal (17-29)
    ("pv_ar_duration_ms", 112.0, 15.0, "c"),  # cv.pv_flow.ar_duration_normal (82-142)
    ("pv_s_cms", 55.0, 16.0, "c"),           # cv.pv_flow.s_velocity_no_mr (23-87)
    ("pv_d_cms", 43.0, 13.0, "c"),           # cv.pv_flow.d_velocity_no_mr (17-69)
    ("av_at", 93.0, 18.0, "c"),              # cv.flow.aortic_acceleration_time_normal (57-129 ms)
    ("av_qpk_sv", 4.64, 0.58, "c"),          # cv.flow.aortic_peak_flow_per_sv_normal (3.5-5.8 /s)
    ("av_vti13", 0.362, 0.054, "c"),         # cv.flow.aortic_vti_first_third_normal (0.254-0.47)
    ("av_vmax", 1.21, 0.19, "c"),            # cv.flow.aortic_peak_velocity_normal (0.83-1.59 m/s)
    # round 6: right-atrial phasic volumes (CMR, men) and RA a and v waves relative to the mean
    # (validation/params/rv_compliance.yaml; scale = judgement, about a third of the reported spread)
    ("ra_max_ml", 109.0, 15.0, "c"),         # ra_maximal_volume_cmr_stack_maceira2013 (men 109 mL)
    ("ra_total_ml", 59.0, 10.0, "c"),        # ra_phasic_volumes_cmr_maceira2016 (men: total emptying 59 mL)
    ("ra_passive_ml", 37.0, 8.0, "c"),       # ra_phasic_volumes_cmr_maceira2016 (men: passive emptying 37 mL)
    ("ra_active_ml", 21.0, 6.5, "c"),        # ra_phasic_volumes_cmr_maceira2016 (men: active emptying 21 mL; 6-32)
    ("rap_a_minus_mean", 3.7, 1.5, "c"),     # ra_stiffness_*_controls_wessels2023: a 8.0-8.7 vs mean RAP 4-5
    ("rap_v_minus_mean", 1.2, 1.5, "c"),     # ra_stiffness_*_controls_wessels2023: v 5.5-6.5 vs mean RAP 4-5
    # round 6: left atrium, AV-plane piston and atrial timing (validation/params/la_avplane.yaml; the scorecard
    # targets that share a goal's source are bound same_source in validation/bindings/la_phasic.py)
    ("la_res_compliance", 6.8, 2.5, "c"),    # la_reservoir_compliance_healthy_wright2024 (rest 6.8 mL/mmHg, 56 y)
    ("p_to_a_onset_ms", 63.5, 12.0, "c"),    # p_to_mitral_a_onset_inferred (group values 40-87 ms)
    ("la_max_ml", 75.0, 18.0, "c"),          # cv.la_phasic.max_volume_male (CMR, men pooled; 39-111)
    ("heart_blood_swing_ml", 70.0, 20.0, "c"),  # total_heart_volume_variation_carlsson2004: 8.2 +/- 2.3% of the
    #                                          male total heart volume, 861 mL (Steding 2013 Table 1, same entry)
]
BREATHING_GOALS = {"rvedv_insp_change_pct", "rvsv_insp_change_pct", "lvedv_exp_change_pct", "lvsv_exp_change_pct",
                   "mpa_flow_insp_change_pct", "ivc_flow_endinsp_change_pct", "svc_vti_insp_exp_ratio",
                   "tricuspid_e_insp_change_pct", "tricuspid_vti_insp_change_pct", "mitral_e_insp_change_pct",
                   "mitral_vti_insp_change_pct"}

BSA = 1.849   # reference man, 70 kg / 175 cm (Mosteller)
SYSTEMIC = ("ao", "sa", "cer", "ren", "spl", "oth", "vc")
W = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}
SI = {n: i for i, n in enumerate(cv.STATE_NAMES)}


def _measure(s: CVSim, seconds: float, waves: bool = False):
    res = s.run(seconds, wave_every=2 if waves else 0)
    o = observables(res)
    return o, res


def _filling(s: CVSim, res) -> dict:
    w = res.wave
    t = w[:, W["t"]]
    q = w[:, W["q_mv"]]
    area = s.get_param("mv_eoa")
    ej = (w[:, W["q_av"]] > 5.0).astype(int)
    starts = np.where(np.diff(ej) == 1)[0]
    E, A, DT = [], [], []
    for a, b in zip(starts[:-1], starts[1:]):
        qq, tt = q[a:b], t[a:b]
        pos = np.where(qq > 1.0)[0]
        if len(pos) < 10:
            continue
        i0, i1 = pos[0], pos[-1]
        n = i1 - i0
        e_seg = qq[i0:i0 + int(0.45 * n) + 1]
        a_seg = qq[i0 + int(0.65 * n):i1 + 1]
        iE = i0 + int(np.argmax(e_seg))
        Ep, Ap = qq[iE], float(a_seg.max())
        E.append(Ep / area / 100.0)
        A.append(Ap / area / 100.0)
        after = qq[iE:i0 + int(0.65 * n)]
        i80 = np.where(after < 0.8 * Ep)[0]
        i40 = np.where(after < 0.4 * Ep)[0]
        if len(i80) and len(i40) and i40[0] > i80[0]:
            t80, t40 = tt[iE + i80[0]], tt[iE + i40[0]]
            DT.append(1000.0 * ((t80 - tt[iE]) + 2.0 * (t40 - t80)))
    if not E:
        return dict(e_ms=float("nan"), a_ms=float("nan"), e_a=float("nan"), dt_ms=float("nan"))
    return dict(e_ms=float(np.mean(E)), a_ms=float(np.mean(A)), e_a=float(np.mean(E) / np.mean(A)),
                dt_ms=float(np.mean(DT)) if DT else float("nan"))


def _v0_eff(s: CVSim, comp: str) -> float:
    if comp == "spl":
        return (s.get_param("spl_v0") + s.y[SI["x_vuspl"]]) * s.get_param("m_vu")
    if comp == "oth":
        return (s.get_param("oth_v0") + s.y[SI["x_vuoth"]]) * s.get_param("m_vu")
    return s.get_param(f"{comp}_v0")


def evaluate(overrides: dict, pacing: bool = True, starling: bool = True, breathing: bool = True) -> dict:
    """All calibration metrics for one parameter set (nan on failure)."""
    # same preparation and measurement windows as the scorecard (validation/experiments/cv.py
    # reference_sim + measure), so the fitted values are the scored values
    s = CVSim(params=default_params(**{**FIXED, **overrides}), seed=0)
    calibrate_reflex_reference(s)
    s.settle(60.0)
    ref = s.snapshot()
    o, res = _measure(s, 60.0)              # cv.rest: 60-s window
    m = dict(o)
    _, wres = _measure(s, 8.0, waves=True)
    m.update(_filling(s, wres))
    si = systolic_intervals(wres)               # cv.systolic_intervals (8 s here, 20 s in the scorecard)
    m.update(si)
    m["lvet_index"] = si["lvet_ms"] + 1.7 * si["hr_sti_bpm"]
    la = la_pv_features(wres)                   # cv.la_pv (20 s after 90 s settling in the scorecard)
    area = s.get_param("pv_area") or 6.03
    m.update(lap_a_wave_mmhg=la["lap_a_wave_mmhg"], lap_v_wave_mmhg=la["lap_v_wave_mmhg"],
             pv_sd_ratio=la["pv_s_peak_mls"] / la["pv_d_peak_mls"], pv_ar_cms=-la["pv_ar_peak_mls"] / area,
             pv_ar_duration_ms=la["pv_ar_duration_ms"], pv_s_cms=la["pv_s_peak_mls"] / area,
             pv_d_cms=la["pv_d_peak_mls"] / area)
    m.update(as_jet_features(wres, s.get_param("av_eoa")))   # cv.as_jet at the normal valve area
    m.update(atrial_volume_features(wres))
    m.update(heart_volume_features(wres))
    m["p_to_a_onset_ms"] = atrial_timing_features(wres)["p_to_a_onset_ms"]
    # LA reservoir compliance read the Wright 2024 way: reservoir volume (max - min) over the x-to-v pressure rise
    m["la_res_compliance"] = m["la_total_ml"] / (la["lap_v_wave_mmhg"] - la["lap_x_trough_mmhg"])
    ra = ra_wave_features(wres)
    m["rap_a_minus_mean"] = ra["rap_a_wave_mmhg"] - ra["rap_wave_mean_mmhg"]
    m["rap_v_minus_mean"] = ra["rap_v_wave_mmhg"] - ra["rap_wave_mean_mmhg"]
    m["ci"] = o["co_lpm"] / BSA
    v = {c: s.y[SI["V_" + c]] for c in SYSTEMIC + ("pa", "pc", "pv")}
    st_sys = sum(v[c] - _v0_eff(s, c) for c in SYSTEMIC)
    st_all = st_sys + sum(v[c] - s.get_param(f"{c}_v0") for c in ("pa", "pc", "pv"))
    m["stressed_fraction"] = st_all / s.blood_volume()
    m["msfp_mmhg"] = st_sys / sum(s.get_param(f"{c}_c") for c in SYSTEMIC)
    m["ees"] = s.get_param("lv_ees") * s.get_param("m_elv") * (1.0 + s.y[SI["x_elv"]])
    m["rv_lv_edv_ratio"] = o["rvedv_ml"] / o["lvedv_ml"]
    m["ea_ees"] = 0.9 * o["sbp_mmhg"] / o["sv_ml"] / m["ees"]
    snap = s.snapshot()
    if starling:
        pts = []
        for frac in (-0.05, 0.05):
            s.restore(snap)
            s.set_param("br_on", 0.0)
            s.y[:14] *= (1.0 + frac)
            s.settle(30.0)
            oo, _ = _measure(s, 10.0)
            pts.append((oo["rap_mean_mmhg"], oo["co_lpm"]))
        s.set_param("br_on", 1.0)
        (r1, c1), (r2, c2) = pts
        m["starling_slope"] = (c2 - c1) / (r2 - r1) if abs(r2 - r1) > 1e-6 else float("nan")
    if breathing:
        s.restore(ref)
        m.update(resp_target_metrics(resp_variation(s, 240.0)))   # the cv.respiration run (240 s)
    if pacing:
        s.restore(ref)
        base, _ = _measure(s, 30.0)          # cv.pacing baseline: 30-s window from the settled state
        hr0 = base["hr_bpm"]
        # cv.pacing protocol: +31 then +51 bpm in 3-min steps; the 30-s sample ending at 5.5 min
        s.set_param("pace_rate", hr0 + 31.0)
        s.settle(180.0)
        s.set_param("pace_rate", hr0 + 51.0)
        s.settle(120.0)
        op, _ = _measure(s, 30.0)
        s.set_param("pace_rate", 0.0)
        m["pace_co_pct"] = 100.0 * (op["co_lpm"] / base["co_lpm"] - 1.0)
        m["pace_sv_pct"] = 100.0 * (op["sv_ml"] / base["sv_ml"] - 1.0)
        m["pace_map"] = op["map_mmhg"] - base["map_mmhg"]
    return {k: float(v) for k, v in m.items() if isinstance(v, (int, float, np.floating))}


# run settings shared with the worker processes (set through _worker_init: macOS starts workers by spawning)
CFG = {"breathing": True, "base": {}, "only": None, "goals": None}


def _worker_init(cfg: dict) -> None:
    background_self()
    CFG.update(cfg)


def active_goals() -> list:
    return [g for g in GOALS if (CFG["breathing"] or g[0] not in BREATHING_GOALS)
            and (CFG["goals"] is None or g[0] in CFG["goals"])]


def active_params() -> list:
    return [p for p in PARAMS if CFG["only"] is None or p[0] in CFG["only"]]


def _runs_needed() -> dict:
    names = {g[0] for g in active_goals()}
    return dict(pacing=any(n.startswith("pace_") for n in names), starling="starling_slope" in names,
                breathing=CFG["breathing"] and bool(names & BREATHING_GOALS))


def loss_terms(m: dict) -> dict:
    out = {}
    for k, c, sc, kind in active_goals():
        x = m.get(k, float("nan"))
        if not np.isfinite(x):
            out[k] = 100.0
        elif kind == "lo":
            out[k] = ((c - x) / sc) ** 2 if x < c else 0.0
        else:
            out[k] = ((x - c) / sc) ** 2
    return out


def to_params(z: np.ndarray) -> dict:
    d = dict(CFG["base"])
    for (n, lo, hi, lg), u in zip(active_params(), z):
        d[n] = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))) if lg else lo + u * (hi - lo)
    return d


def to_unit(d: dict) -> np.ndarray:
    z = []
    for n, lo, hi, lg in active_params():
        x = min(max(d[n], lo), hi)
        z.append((math.log(x) - math.log(lo)) / (math.log(hi) - math.log(lo)) if lg else (x - lo) / (hi - lo))
    return np.array(z)


def objective(z: np.ndarray) -> float:
    try:
        m = evaluate(to_params(z), **_runs_needed())
    except Exception:  # noqa: BLE001 - numerical failure of a candidate
        return 1e6
    return float(sum(loss_terms(m).values()))


def report(d: dict, title: str) -> None:
    m = evaluate(d, **_runs_needed())
    terms = loss_terms(m)
    print(f"== {title}: loss {sum(terms.values()):.2f}")
    for k, c, sc, kind in active_goals():
        print(f"  {k:24s} {m.get(k, float('nan')):9.3f}   goal {c:g} ({kind}, scale {sc:g})   term {terms[k]:.2f}")
    for k in ("co_lpm", "sv_ml", "map_mmhg", "lvesv_ml", "e_ms", "a_ms"):
        print(f"  {k:24s} {m.get(k, float('nan')):9.3f}")


def main() -> None:
    background_self()
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--maxiter", type=int, default=60)
    ap.add_argument("--popsize", type=int, default=6)
    ap.add_argument("-j", "--jobs", type=int, default=DEFAULT_JOBS)
    ap.add_argument("--start", default=None, help="JSON file of parameter values to start from")
    ap.add_argument("--radius", type=float, default=1.0,
                    help="search only within this distance of the start in each unit-scaled parameter")
    ap.add_argument("--out", default=str(ROOT / "tools" / "out" / "cv_calib.json"))
    ap.add_argument("--only", default=None, help="comma-separated parameters to fit (others held at the start)")
    ap.add_argument("--goals", default=None, help="comma-separated goals to use (default: all)")
    ap.add_argument("--no-breathing", action="store_true",
                    help="leave out the 240-s breathing run and its goals (round-3 goal set plus RV volumes)")
    a = ap.parse_args()
    CFG["breathing"] = not a.no_breathing
    base = {n: DEFAULTS[n][0] for n, *_ in PARAMS}
    if a.start:
        base.update(json.loads(Path(a.start).read_text())["params"])
    CFG["base"] = dict(base)
    CFG["only"] = set(a.only.split(",")) if a.only else None
    CFG["goals"] = set(a.goals.split(",")) if a.goals else None
    unknown = (CFG["only"] or set()) - {p[0] for p in PARAMS} | (CFG["goals"] or set()) - {g[0] for g in GOALS}
    if unknown:
        sys.exit(f"unknown parameter or goal names: {sorted(unknown)}")
    if a.report:
        report(base, "start")
        return
    from scipy.optimize import differential_evolution
    t0 = time.time()
    x0 = to_unit(base)
    hist = []

    def cb(xk, convergence=None):
        f = objective(xk)
        hist.append(f)
        print(f"  gen {len(hist):3d}  best {f:9.3f}  ({time.time() - t0:5.0f} s)", flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"loss": f, "params": to_params(xk)}, indent=1))

    box = [(max(0.0, u - a.radius), min(1.0, u + a.radius)) for u in x0]
    from multiprocessing import Pool
    pool = (Pool(a.jobs, initializer=_worker_init, initargs=(dict(CFG),))   # workers on the efficiency cores
            if a.jobs > 1 else None)
    try:
        r = differential_evolution(objective, box, x0=x0, maxiter=a.maxiter,
                                   popsize=a.popsize, seed=1, workers=pool.map if pool else 1, updating="deferred",
                                   polish=False, tol=1e-6, callback=cb, init="latinhypercube")
    finally:
        if pool:
            pool.close()
            pool.join()
    best = to_params(r.x)
    Path(a.out).write_text(json.dumps({"loss": float(r.fun), "params": best}, indent=1))
    report(best, "best")


if __name__ == "__main__":
    main()
