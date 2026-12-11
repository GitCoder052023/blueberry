"""Least-squares fits of the heart vectors and wave shapes of physio/ecg.py to verified ECG values.

Anchors are read at run time from the verified entries in validation/params (ecg.yaml, ecg_u_k_p.yaml,
ecg_extra.yaml, ecg_ventricular.yaml, ecg_af_noise.yaml). The stages run in this order, each starting from the
results of the earlier ones; --stage runs one of them on the current ECG_DEFAULTS.

sinus  Normal beats, 21 numbers: the right- and left-atrial P vectors (written back as p_mv, p_theta, p_la_ratio,
       p_split_deg, p_ra_phi, p_la_phi) and one width shared by the two P components (p_ra_sd_ms = p_la_sd_ms;
       with two free widths the data do not fix how the P wave divides between the components, and the fit
       drifts), the QRS vectors q1, q2, q3, the T vector, and the T limb widths t_desc_frac and t_asc_ratio.
       Anchors (men aged 40-49 unless stated):
       * rijnbeek2014: inverse-Dower spatial P, QRS and T maxima and J vector; frontal P, QRS and T axes (VCG and
         leads I/aVF) and the horizontal P axis of the VCG, all from net areas; spatial QRS-T angle; P+ in I, II,
         V1 and V2, P- in V1 and V2; R and S in V1-V6; positive T in the 12 leads.
       * havmoller2007 (healthy people aged 40-49, inverse Dower): largest X and Y, smallest and largest Z of the
         P wave, and the times of these four extremes from P onset, scaled by the model P duration over theirs
         (110 / 121 ms; structural: timing within P taken as proportional; their longer P comes from averaged
         orthogonal leads).
       * prasertwitayakij2026 (healthy men): P-terminal force in V1.
       * haarmark2010 (healthy men, lead V5): T peak to T end and the steepest descending slope over the T
         amplitude. The abstract gives no SD; both get the coefficient of variation of T peak to T end in
         fereniec2014 (13 / 114 ms).
       * scherptong2008 (young men): QRS and T integrals (magnitudes of the signed inverse-Dower area vectors, T
         from the J point), scaled to 40-49 y by the rijnbeek2014 spatial QRS and T maxima (40-49 over 16-19 y);
         and the ventricular gradient: the rijnbeek2014 40-49 y value put on Scherptong's scale (the two papers
         differ by a factor near 2 in this measure; the factor is Scherptong's median over Rijnbeek's 16-19 y
         median, the band whose whole distribution matches Scherptong's at that factor).
paced  Beats of ventricular origin, 12 numbers: w1, w2, w3 and wt. Anchors: haq2021, right-ventricular apical
       pacing on day 1 (DDD, n 20; Kors VCG; protocol QRS 162 ms, R-R 825 ms): QRS and T area vectors (magnitude,
       azimuth, elevation), peak QRS vector (magnitude, azimuth, elevation), peak T magnitude and the sum of the
       absolute X, Y and Z integrals over QRS and T. Direction SDs are the across-patient SDs implied by the
       95% CIs of the circular means (CI width / 3.92 x sqrt(n)). Haq's angles: azimuth from +X toward the back
       (+Z), elevation from +Y (feet), so a direction is (sin el cos az, cos el, sin el sin az). The T time course
       is the sinus one (t_desc_frac, t_asc_ratio), with the paced beat's own QT.
af     The two orthogonal f-wave components (f_*, f2_*), from the analytic lead RMS of the model (each component
       has RMS *_mv / sqrt(2) along its direction): park2019 RMS in II, aVL and V1 (all patients); cheng2013 lead
       I and aVF amplitudes over V1; zink2022 V4, V5 and V6 over aVF. Ratio SDs combine the two leads'
       coefficients of variation as if independent. Fitted as two free vectors, written back as the
       eigen-components of their covariance. Then f_jitter, by root finding: the mean over 16 simulated 5-min V1
       f-wave signals of the SD over time of the f-wave frequency, each 0.5-s window's frequency being the
       least-squares single-sinusoid fit (as a harmonic model fitted to 0.5-s windows), over its mean, equals
       the mean of the six patients' SD/mean in abdollahpur2021.
k      k_st_dep_mv, by root finding: ramadurai2025 gives the share of hypokalaemic patients with ST depression
       of at least 0.1 mV in three K bands; a probit line through the bands (least squares on K medians) gives
       the K at which half the patients reach 0.1 mV; at that K (R-R from the band's mean heart rate) the deepest
       ST point (J + 20 to J + 80 ms) of the most depressed lead other than aVR is set to -0.1 mV.

Common choices (structural): sinus protocol R-R 0.80 s (75/min, about the reference patient's resting rate), PR
160 ms, K at k_ref. Amplitude anchors from Rijnbeek's percentiles get SD (P98 - P2) / 4.11 where both are given,
else (P98 - median) / 2.05, floored at 0.02 mV (amplitudes) or 5 deg (angles). A normal or paced QRS has no
notches (notching, or fragmentation, marks scar), but fixed-time components can sum to a notched complex, so each
lead adds a residual equal to its notch depth (QRS path length beyond a clean Q-R-S path, halved) over 0.02 mV.
Likewise a sinus P wave is upright in I and II (part of what defines sinus rhythm), so any negative part of P in
those leads adds a residual of its depth over 0.01 mV.
The costs have local minima, so the sinus and paced fits start from the current table and from fixed starting
configurations (search seeds, not values: four for the QRS, two for the P) and keep the lowest cost; a later
start must beat the best so far by more than 0.01 in cost, because smaller differences lie along directions the
data do not resolve, and keeping the earlier start makes the fitted table a fixed point of the fit. Medians of different quantities need not
belong to one ECG, so some residuals stay non-zero.

    taskpolicy -b uv run python tools/fit_ecg_vcg.py [--stage sinus|paced|af|k]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import physio.cv_core as cv  # noqa: E402
from physio.ecg import (DOWER_ROWS, LEAD_INDEX, LEADS, EcgRecorder, ecg_params, frontal_axis,  # noqa: E402
                        heart_vector, project)

RR_S, PR_S = 0.80, 0.160
SEX, BAND, YOUNG = "male", "40-49", "16-19"
VECTORS = ("q1", "q2", "q3", "t")
WIDE = ("w1", "w2", "w3", "wt")
PREC = ("V1", "V2", "V3", "V4", "V5", "V6")
PARAM_FILES = ("ecg.yaml", "ecg_u_k_p.yaml", "ecg_extra.yaml", "ecg_ventricular.yaml", "ecg_af_noise.yaml")
# Fixed starting vectors (mV, frontal angle, out-of-plane angle) for the sinus multi-start search: search seeds,
# not values; each names where the septal (q1) and terminal (q3) vectors start.
STARTS = {
    "septal right-anterior": dict(q1=(0.3, 160, -60), q2=(1.6, 40, 20), q3=(0.5, -120, 60), t=(0.5, 30, -30)),
    "septal right-superior": dict(q1=(0.3, -150, -40), q2=(1.6, 50, 10), q3=(0.6, -100, 40), t=(0.5, 30, -30)),
    "septal anterior-inferior": dict(q1=(0.3, 100, -70), q2=(1.5, 30, 30), q3=(0.6, 180, 60), t=(0.5, 30, -30)),
    "terminal superior": dict(q1=(0.25, 120, -60), q2=(1.6, 50, 25), q3=(0.6, -90, 50), t=(0.5, 30, -30)),
}
# Starting P configurations (right- and left-atrial (mV, frontal, out-of-plane) and the common component SD, ms):
# search seeds, not values.
P_STARTS = {
    "broad, small split": dict(ra=(0.08, 65.0, -30.0), la=(0.06, 30.0, 30.0), sd=20.0),
    "narrow, wide split": dict(ra=(0.09, 75.0, -20.0), la=(0.07, 10.0, 25.0), sd=14.0),
}
# Paced protocol (haq2021 day 1, DDD) and search seeds for the wide-beat vectors, as (Haq azimuth, Haq
# elevation) turns away from the target QRS area direction for w1 and w3 (search seeds, not values).
PACED_QRS_MS, PACED_RR_S, HAQ_N = 162.0, 0.825, 20
PACED_STARTS = {"aligned": (0.0, 0.0), "initial left, terminal right": (-40.0, 40.0),
                "initial inferior, terminal superior": (25.0, -25.0)}
AF_SEEDS, AF_REC_S, AF_FS, AF_WIN_S = tuple(range(16)), 300.0, 50.0, 0.5
MAX_NFEV = 500           # least-squares evaluation cap per start (converged starts need 20-130)
COST_TIE = 0.01          # a later start replaces the best so far only if its cost is lower by more than this


# ------------------------------------------------------------------------------------------------ data
def _entries() -> dict:
    out = {}
    for fn in PARAM_FILES:
        for grp in yaml.safe_load((ROOT / "validation/params" / fn).read_text())["groups"].values():
            for e in grp["params"]:
                assert e["name"] not in out, e["name"]
                out[e["name"]] = e
    return out


def _sd(stat: list, floor: float) -> float:
    sd = (stat[2] - stat[1]) / (2 * 2.054) if len(stat) == 3 else (stat[1] - stat[0]) / 2.054
    return max(sd, floor)


def _wrap(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def residuals(m: dict[str, float], anc: list) -> np.ndarray:
    return np.array([(_wrap(m[key] - med) if is_angle else m[key] - med) / sd for _l, key, med, sd, is_angle in anc])


def polar(xyz: np.ndarray) -> tuple[float, float, float]:
    """Frank X, Y, Z -> (magnitude, frontal angle, out-of-plane angle), the inverse of heart_vector."""
    mag = float(np.linalg.norm(xyz))
    return mag, math.degrees(math.atan2(xyz[1], xyz[0])), math.degrees(math.asin(xyz[2] / mag))


def kors_transform(entries: dict) -> np.ndarray:
    """Kors regression matrix reordered to DOWER_ROWS (I, II, V1..V6)."""
    k = entries["kors_regression_matrix"]["values"]
    idx = [k["inputs"].index(n) for n in DOWER_ROWS]
    return np.array([[k["rows"][ax][i] for i in idx] for ax in ("X", "Y", "Z")])


def recorder(p: dict[str, float], origin: int = cv.ORIGIN_SINUS, rr: float = RR_S, pr: float = PR_S,
             k: float | None = None, n: int = 5) -> EcgRecorder:
    """A recorder holding n identical beats of one origin at R-R rr (P waves pr before sinus beats)."""
    rec = EcgRecorder(params=p, sex="M")
    t = 1.0 + rr * np.arange(n)
    b = np.zeros((n, cv.N_BEAT))
    b[:, cv.B_T_ONSET] = t
    b[:, cv.B_RR] = rr
    b[:, cv.B_ORIGIN] = origin
    sinus = origin == cv.ORIGIN_SINUS
    b[:, cv.B_PR] = pr if sinus else -1.0
    rec.add_arrays(b, t - pr if sinus else np.zeros(0), float(t[-1] + rr), k)
    return rec


def _vertex(t: np.ndarray, y: np.ndarray, i: int) -> tuple[float, float]:
    """Time and value of the extremum of y near sample i, from the parabola through samples i-1, i and i+1, so
    that measured times move smoothly with the parameters (finite-difference Jacobians see them)."""
    if 0 < i < y.size - 1:
        y0, y1, y2 = float(y[i - 1]), float(y[i]), float(y[i + 1])
        den = y0 - 2.0 * y1 + y2
        if den != 0.0:
            d = max(-1.0, min(1.0, 0.5 * (y0 - y2) / den))
            return float(t[i] + d * (t[i + 1] - t[i])), y1 - 0.25 * (y0 - y2) * d
    return float(t[i]), float(y[i])


def _tangent_end(t: np.ndarray, y: np.ndarray, j: float, end: float) -> tuple[float, float, float, float]:
    """T peak time and amplitude, steepest descending slope (per s) and tangent-method T end (s) of a positive T
    wave in y."""
    i_pk = int(np.argmax(np.where((t > j) & (t <= end), y, -np.inf)))
    t_pk, a_pk = _vertex(t, y, i_pk)
    dy = np.gradient(y, t)
    i_s = int(np.argmin(np.where((t > t[i_pk]) & (t <= end + 0.005), dy, np.inf)))
    t_s, s_min = _vertex(t, dy, i_s)
    return t_pk, a_pk, s_min, t_s - float(np.interp(t_s, t, y)) / s_min


def t_shape(rec: EcgRecorder, lead: str = "V5") -> dict[str, float]:
    """T-wave shape of the middle beat in one lead (tangent method) and of the spatial VCG magnitude."""
    s = rec.beat_signals(seconds=rec.t_now)
    t, y = s["t"], s["x"][:, LEAD_INDEX[lead]]
    j, end = s["t_q"] + s["qrs"], s["t_q"] + s["qt"]
    t_pk, amp, slope, t_end = _tangent_end(t, y, j, end)
    seg = (t >= j) & (t <= t_end)
    tt, yy = t[seg], np.clip(y[seg], 0.0, None)
    w = yy / yy.sum()
    mu = float((w * tt).sum())
    var = float((w * (tt - mu) ** 2).sum())
    mag = np.linalg.norm(s["xyz"], axis=1)
    t_pk3, _a, _s, t_end3 = _tangent_end(t, mag, j, end)
    return {f"t_amp_{lead}": amp, f"tpe_{lead}": (t_end - t_pk) * 1000.0, f"t_slope_rel_{lead}": -slope / 1000.0 / amp,
            f"t_area_over_amp_{lead}": float(np.trapezoid(y[seg], tt)) * 1000.0 / amp,
            f"t_skew_{lead}": float((w * (tt - mu) ** 3).sum()) / var ** 1.5,
            f"t_kurt_{lead}": float((w * (tt - mu) ** 4).sum()) / var ** 2 - 3.0,
            "tpe_spatial": (t_end3 - t_pk3) * 1000.0, "qt_model": s["qt"] * 1000.0}


def p_timing(rec: EcgRecorder) -> dict[str, float]:
    """Times (ms from the atrial event, the model's P onset) of the largest X and Y, the smallest and largest Z and
    the last downward-to-upward Z zero crossing of the middle beat's inverse-Dower P wave, and the depth (mV) of
    any negative part of P in leads I and II."""
    s = rec.beat_signals(seconds=rec.t_now)
    w = s["w_p"]
    t, xyz = (s["t"][w] - s["ta"]) * 1000.0, s["xyz"][w]
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    up = np.nonzero((z[:-1] < 0.0) & (z[1:] >= 0.0))[0]
    if up.size:
        k = up[-1]
        cross = float(t[k] - z[k] * (t[k + 1] - t[k]) / (z[k + 1] - z[k]))
    else:
        cross = float("nan")
    return {"p_x_max_ms": _vertex(t, x, int(np.argmax(x)))[0], "p_y_max_ms": _vertex(t, y, int(np.argmax(y)))[0],
            "p_z_min_ms": _vertex(t, z, int(np.argmin(z)))[0], "p_z_max_ms": _vertex(t, z, int(np.argmax(z)))[0],
            "p_z_cross_ms": cross,
            **{f"p_neg_depth_{ld}": float(max(0.0, -s["x"][w, LEAD_INDEX[ld]].min())) for ld in ("I", "II")}}


def _report(title: str, anc: list, m: dict[str, float]) -> None:
    print(f"\n{title} (target, SD; model; scaled residual):")
    for (label, key, med, sd, _a), ri in zip(anc, residuals(m, anc)):
        print(f"  {label:44s} {med:9.4g} {sd:8.3g}   {m[key]:9.4g}   {ri:+6.2f}")


def _summary(fit, anc: list, r: np.ndarray) -> None:
    data = np.array(["structural" not in a[0] for a in anc])
    notch = np.array(["notch" in a[0] for a in anc])
    print(f"cost {fit.cost:.3f}; {data.sum()} data anchors: RMS scaled residual {math.sqrt(np.mean(r[data] ** 2)):.2f}, "
          f"max |scaled residual| {np.max(np.abs(r[data])):.2f}; largest QRS notch {20.0 * np.max(r[notch]):.1f} uV "
          f"({fit.x.size} numbers fitted, status {fit.status}, {fit.nfev} evaluations)")


# ------------------------------------------------------------------------------------------------ sinus
def e_p_dur(_e: dict) -> float:
    """Model P duration (ms) at the protocol (normal K): Havmoller's P-wave times are scaled by this over their
    P duration (structural: the timing within P is taken as proportional)."""
    return ecg_params()["p_dur_ms"]


def sinus_anchors(e: dict) -> tuple[list, list]:
    """Fitted anchors and checks, each (label, measure key, target, SD, is_angle)."""
    v = lambda name, key, band=BAND: e[name]["values"][key][SEX][band]  # noqa: E731
    sp, ax = "vcg_max_spatial_amplitudes_inverse_dower", "vcg_frontal_axes_qrs_t_angle_inverse_dower"
    a = []
    for key, mk in (("p_mV", "vcg_p_max"), ("qrs_mV", "vcg_qrs_max"), ("j_mV", "vcg_j"), ("t_mV", "vcg_t_max")):
        s = v(sp, key)
        a.append((f"rijnbeek2014 spatial {key}", mk, s[0], _sd(s, 0.02), False))
    for key, mk in (("p_frontal_deg", "vcg_p_axis"), ("qrs_frontal_deg", "vcg_qrs_axis"),
                    ("t_frontal_deg", "vcg_t_axis"), ("qrs_t_angle_deg", "vcg_qrs_t_angle")):
        s = v(ax, key)
        a.append((f"rijnbeek2014 VCG {key}", mk, s[0], _sd(s, 5.0), True))
    s = v("p_axes_model_vcg", "p_axis_horizontal_deg")
    a.append(("rijnbeek2014 VCG p_horizontal_deg", "vcg_p_axis_h", s[0], _sd(s, 5.0), True))
    for key, mk in (("p_deg", "axis_p"), ("qrs_deg", "axis_qrs"), ("t_deg", "axis_t")):
        s = v("frontal_axes_limb_leads", key)
        a.append((f"rijnbeek2014 limb-lead {key}", mk, s[0], _sd(s, 5.0), True))
    for name, sign in (("p_amplitude_positive_i_ii_v1_v2", "pos"), ("p_amplitude_negative_v1_v2", "neg")):
        for key, s in e[name]["values"].items():
            lead = {"i": "I", "ii": "II", "v1": "V1", "v2": "V2"}[key.split("_")[0]]
            s = s[SEX][BAND]
            a.append((f"rijnbeek2014 P{'+' if sign == 'pos' else '-'} {lead}", f"p_{sign}_{lead}", s[0],
                      _sd(s, 0.02), False))
    for wave in ("r", "s"):
        for lead in PREC:
            s = v(f"{wave}_amplitude_precordial", lead)
            a.append((f"rijnbeek2014 {wave.upper()} {lead}", f"{wave}_{lead}", s[0], _sd(s, 0.02), False))
    for lead in LEADS:
        s = v("t_amplitude_positive_by_lead", lead)
        a.append((f"rijnbeek2014 T+ {lead}", f"t_pos_{lead}", s[0], _sd(s, 0.02), False))
    hv = e["orthogonal_p_wave_components_healthy"]["values"]["age_40_49_n20"]
    for key, mk in (("x_max_uV", "vcg_p_x_max"), ("y_max_uV", "vcg_p_y_max"), ("z_min_uV", "vcg_p_z_min"),
                    ("z_max_uV", "vcg_p_z_max")):
        a.append((f"havmoller2007 40-49 y P {key}", mk, hv[key][0] / 1000.0, hv[key][1] / 1000.0, False))
    sc_t = e_p_dur(e) / hv["p_duration_ms"][0]
    for key, mk in (("x_max_time_ms", "p_x_max_ms"), ("y_max_time_ms", "p_y_max_ms"), ("z_min_time_ms", "p_z_min_ms"),
                    ("z_max_time_ms", "p_z_max_ms")):
        a.append((f"havmoller2007 40-49 y P {key} x {sc_t:.3f}", mk, hv[key][0] * sc_t, hv[key][1] * sc_t, False))
    pt = e["ptfv1_healthy_adults"]["values"]["ptfv1_uV_ms_men"]
    a.append(("prasertwitayakij2026 PTFV1 mV*ms", "ptf_v1", pt["mean"] / 1000.0, pt["sd"] / 1000.0, False))
    hm = e["t_wave_morphology_v5_healthy"]["values"]["male"]
    ft = e["u_timing_bspm_healthy"]["values"]["tpeak_to_tend_ms"]
    cv_tpe = ft["sd"] / ft["mean"]
    rel = -hm["max_descending_slope_uV_per_ms"] / hm["t_amplitude_uV"]
    a.append(("haarmark2010 V5 T peak-end ms", "tpe_V5", hm["tpeak_tend_ms"], cv_tpe * hm["tpeak_tend_ms"], False))
    a.append(("haarmark2010 V5 steepest descent/amp 1/ms", "t_slope_rel_V5", rel, cv_tpe * rel, False))
    sc = e["spatial_ventricular_gradient_and_qrs_t_angle_young_adults"]["values"]["male"]
    for key, mk, ry in (("qrs_integral_mV_ms", "vcg_qrs_area", "qrs_mV"), ("t_integral_mV_ms", "vcg_t_area", "t_mV")):
        f = v(sp, ry)[0] / v(sp, ry, YOUNG)[0]
        a.append((f"scherptong2008 {key} x {f:.3f}", mk, sc[key]["mean"] * f, sc[key]["sd"] * f, False))
    vg, vg_y = v(sp, "ventricular_gradient_mV_ms"), v(sp, "ventricular_gradient_mV_ms", YOUNG)
    f = sc["svg_median_mV_ms"] / vg_y[0]
    a.append((f"rijnbeek2014 gradient x {f:.3f} (scherptong2008)", "vcg_vg", vg[0] * f, _sd(vg, 2.0) * f, False))
    for lead in LEADS:
        a.append((f"QRS notch {lead} (structural)", f"notch_{lead}", 0.0, 0.02, False))
    for lead in ("I", "II"):
        a.append((f"P upright in {lead}, negative part mV (structural)", f"p_neg_depth_{lead}", 0.0, 0.01, False))
    checks = []
    s = v("p_axes_model_vcg", "p_axis_sagittal_deg")
    checks.append(("rijnbeek2014 VCG p_sagittal_deg", "vcg_p_axis_s", s[0], _sd(s, 5.0), True))
    for key, mk in (("qrs_axis_horizontal_deg", "vcg_qrs_axis_h"), ("t_axis_horizontal_deg", "vcg_t_axis_h")):
        s = v("qrs_t_axes_model_vcg", key)
        checks.append((f"rijnbeek2014 VCG {key}", mk, s[0], _sd(s, 5.0), True))
    for key, mk in (("t_area_mV_ms", "t_area_over_amp_V5"), ("skewness", "t_skew_V5"), ("kurtosis", "t_kurt_V5")):
        val = hm[key] / (hm["t_amplitude_uV"] / 1000.0) if key == "t_area_mV_ms" else hm[key]
        lab = "area/amplitude ms" if key == "t_area_mV_ms" else key
        checks.append((f"haarmark2010 V5 T {lab} (definition unknown)", mk, val, abs(val) * cv_tpe + 0.05, False))
    checks.append(("haarmark2010 V5 T amplitude mV", "t_amp_V5", hm["t_amplitude_uV"] / 1000.0, 0.02, False))
    checks.append(("fereniec2014 T peak-end, RMS of 64 leads, ms", "tpe_spatial", ft["mean"], ft["sd"], False))
    checks.append(("scherptong2008 QRS-T angle deg (young men)", "vcg_qrs_t_angle", sc["qrs_t_angle_deg"]["mean"],
                   sc["qrs_t_angle_deg"]["sd"], True))
    checks.append((f"havmoller2007 40-49 y P z_zero_cross_time_ms x {sc_t:.3f}", "p_z_cross_ms",
                   hv["z_zero_cross_time_ms"][0] * sc_t, hv["z_zero_cross_time_ms"][1] * sc_t, False))
    pr = e["ptfv1_healthy_adults"]["values"]["p_amplitude_lead_ii_mV"]
    checks.append(("prasertwitayakij2026 P amplitude II mV", "p_pos_II", pr["mean"], pr["sd"], False))
    return a, checks


def sinus_x0(p: dict[str, float], seed: dict | None = None, pseed: dict | None = None) -> np.ndarray:
    half = 0.5 * p["p_split_deg"]
    ra = pseed["ra"] if pseed else (p["p_mv"], p["p_theta"] + half, p["p_ra_phi"])
    la = pseed["la"] if pseed else (p["p_mv"] * p["p_la_ratio"], p["p_theta"] - half, p["p_la_phi"])
    sd = pseed["sd"] if pseed else 0.5 * (p["p_ra_sd_ms"] + p["p_la_sd_ms"])
    vec = [c for name in VECTORS for c in heart_vector(*(seed[name] if seed else
                                                          (p[f"{name}_mv"], p[f"{name}_theta"], p[f"{name}_phi"])))]
    return np.array(list(heart_vector(*ra)) + list(heart_vector(*la)) + vec + [p["t_desc_frac"], p["t_asc_ratio"], sd])


def sinus_params(x: np.ndarray, base: dict[str, float]) -> dict[str, float]:
    m_ra, th_ra, ph_ra = polar(x[0:3])
    m_la, th_la, ph_la = polar(x[3:6])
    split = _wrap(th_ra - th_la)
    p = dict(base, p_mv=m_ra, p_la_ratio=m_la / m_ra, p_split_deg=split, p_theta=_wrap(th_la + 0.5 * split),
             p_ra_phi=ph_ra, p_la_phi=ph_la, t_desc_frac=float(x[18]), t_asc_ratio=float(x[19]),
             p_ra_sd_ms=float(x[20]), p_la_sd_ms=float(x[20]))
    for i, name in enumerate(VECTORS):
        p[f"{name}_mv"], p[f"{name}_theta"], p[f"{name}_phi"] = polar(x[6 + 3 * i: 9 + 3 * i])
    return p


def sinus_measure(p: dict[str, float], transform: np.ndarray | None = None) -> dict[str, float]:
    rec = recorder(p)
    return {**rec.morphology(seconds=rec.t_now, transform=transform), **t_shape(rec), **p_timing(rec)}


SINUS_NAMES = (["p_mv", "p_theta", "p_la_ratio", "p_split_deg", "p_ra_phi", "p_la_phi"]
               + [f"{v}_{c}" for v in VECTORS for c in ("mv", "theta", "phi")] + ["t_desc_frac", "t_asc_ratio"]
               + ["p_ra_sd_ms", "p_la_sd_ms"])


def fit_sinus(e: dict, base: dict[str, float]) -> dict[str, float]:
    print("=" * 30, "stage sinus: normal-beat P, QRS and T vectors and T time course")
    anc, checks = sinus_anchors(e)
    lo = np.array([-1.0] * 6 + [-5.0] * 12 + [0.04, 0.5, 8.0])
    hi = np.array([1.0] * 6 + [5.0] * 12 + [0.30, 4.0, 27.0])

    def run(x0: np.ndarray):
        return least_squares(lambda x: residuals(sinus_measure(sinus_params(x, base)), anc),
                             np.clip(x0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), x_scale="jac", ftol=1e-10,
                             xtol=1e-10, gtol=1e-10, max_nfev=MAX_NFEV)

    fit = None
    print("multi-start (cost per start):")
    # The P anchors and the QRS-T anchors involve disjoint parameters, so the QRS seeds are tried first (P from
    # the table) and the P seeds then start from the best QRS-T found.
    for label, seed in [("current table", None)] + list(STARTS.items()):
        f = run(sinus_x0(base, seed))
        print(f"  {label:40s} {f.cost:.4f}   ({f.nfev} evaluations, status {f.status})", flush=True)
        if fit is None or f.cost < fit.cost - COST_TIE:
            fit = f
    best = sinus_params(fit.x, base)
    for label, pseed in P_STARTS.items():
        f = run(sinus_x0(best, None, pseed))
        print(f"  {'best QRS-T, P ' + label:40s} {f.cost:.4f}   ({f.nfev} evaluations, status {f.status})", flush=True)
        if f.cost < fit.cost - COST_TIE:
            fit = f
    p = sinus_params(fit.x, base)
    m = sinus_measure(p)
    _summary(fit, anc, residuals(m, anc))
    print("\nfitted parameters (old -> new):")
    for k in SINUS_NAMES:
        print(f"  {k:12s} {base[k]:9.4g} -> {p[k]:9.4g}")
    _report("anchors", anc, m)
    _report("checks, not fitted", checks, m)
    qt = m["qt_model"]
    print(f"  (QT {qt:.0f} ms at R-R {RR_S} s; T limb SDs {p['t_desc_frac'] * qt:.1f} (descending) / "
          f"{p['t_asc_ratio'] * p['t_desc_frac'] * qt:.1f} ms (ascending); Havmoller P duration "
          f"{e['orthogonal_p_wave_components_healthy']['values']['age_40_49_n20']['p_duration_ms'][0]} ms vs model "
          f"{p['p_dur_ms']:.0f} ms)")
    kt = kors_transform(e)
    mk = sinus_measure(p, transform=kt)
    ak = []
    sp = e["vcg_max_spatial_amplitudes_inverse_dower"]["values"]["ventricular_gradient_mV_ms"][SEX][YOUNG][0]
    f_vg = e["spatial_ventricular_gradient_and_qrs_t_angle_young_adults"]["values"]["male"]["svg_median_mV_ms"] / sp
    for key, mkey in (("p_mV", "vcg_p_max"), ("qrs_mV", "vcg_qrs_max"), ("j_mV", "vcg_j"), ("t_mV", "vcg_t_max"),
                      ("ventricular_gradient_mV_ms", "vcg_vg")):
        s = e["vcg_max_spatial_amplitudes_kors"]["values"][key][SEX][BAND]
        f = f_vg if key.startswith("ventricular") else 1.0
        lab = f"Kors gradient x {f_vg:.3f}" if f != 1.0 else f"Kors spatial {key}"
        ak.append((lab, mkey, s[0] * f, _sd(s, 0.02) * f, False))
    for key, mkey in (("p_frontal_deg", "vcg_p_axis"), ("qrs_frontal_deg", "vcg_qrs_axis"),
                      ("t_frontal_deg", "vcg_t_axis"), ("qrs_t_angle_deg", "vcg_qrs_t_angle")):
        s = e["vcg_frontal_axes_qrs_t_angle_kors"]["values"][key][SEX][BAND]
        ak.append((f"Kors VCG {key}", mkey, s[0], _sd(s, 5.0), True))
    _report("checks, Kors regression VCG", ak, mk)
    lvh = e["lvh_voltage_indices"]["values"]
    sok = m["s_V1"] + max(m["r_V5"], m["r_V6"])
    cor = m["r_aVL"] + m["s_V3"]
    print("\nchecks, LVH voltage indices (median, P98; model):")
    for label, key, val in (("Sokolow-Lyon mV", "sokolow_lyon_voltage_mV", sok),
                            ("Cornell mV", "cornell_voltage_mV", cor),
                            ("Sokolow-Lyon product mV*ms", "sokolow_lyon_product_mV_ms", sok * p["qrs_ms"]),
                            ("Cornell product mV*ms", "cornell_product_mV_ms", cor * p["qrs_ms"])):
        s = lvh[key][SEX][BAND]
        print(f"  {label:44s} {s[0]:9.4g} {s[1]:8.3g}   {val:9.4g}")
    return p


# ------------------------------------------------------------------------------------------------ paced
def haq_dir(az: float, el: float) -> np.ndarray:
    a, b = math.radians(az), math.radians(el)
    return np.array([math.sin(b) * math.cos(a), math.cos(b), math.sin(b) * math.sin(a)])


def haq_angles(v: np.ndarray) -> tuple[float, float]:
    n = float(np.linalg.norm(v))
    return math.degrees(math.atan2(v[2], v[0])), math.degrees(math.acos(max(-1.0, min(1.0, v[1] / n))))


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    c = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def paced_measure(p: dict[str, float], kt: np.ndarray) -> dict[str, float]:
    """Haq-style measures of a wide (ventricular-origin) beat at the paced protocol, through the Kors VCG."""
    rec = recorder(dict(p, w_qrs_ms=PACED_QRS_MS), origin=cv.ORIGIN_VT, rr=PACED_RR_S)
    s = rec.beat_signals(seconds=rec.t_now, transform=kt)
    t, xyz, wq, wt = s["t"], s["xyz"], s["w_q"], s["w_t"]
    a_q = np.trapezoid(xyz[wq], t[wq], axis=0) * 1000.0
    a_t = np.trapezoid(xyz[wt], t[wt], axis=0) * 1000.0
    mag = np.linalg.norm(xyz, axis=1)
    pk_q = xyz[np.nonzero(wq)[0][np.argmax(mag[wq])]]
    pk_t = xyz[np.nonzero(wt)[0][np.argmax(mag[wt])]]
    wqt = wq | wt
    abs_q = np.trapezoid(np.abs(xyz[wq]), t[wq], axis=0) * 1000.0
    abs_t = np.trapezoid(np.abs(xyz[wt]), t[wt], axis=0) * 1000.0
    m = rec.morphology(seconds=rec.t_now, transform=kt)
    out = {f"notch_{lead}": m[f"notch_{lead}"] for lead in LEADS}
    out["qrs_area"], out["t_area"] = float(np.linalg.norm(a_q)), float(np.linalg.norm(a_t))
    out["qrs_area_az"], out["qrs_area_el"] = haq_angles(a_q)
    out["t_area_az"], out["t_area_el"] = haq_angles(a_t)
    out["qrs_peak"], out["t_peak"] = float(np.linalg.norm(pk_q)), float(np.linalg.norm(pk_t))
    out["qrs_peak_az"], out["qrs_peak_el"] = haq_angles(pk_q)
    out["sai_qrst"] = float(np.trapezoid(np.abs(xyz[wqt]), t[wqt], axis=0).sum() * 1000.0)
    out["area_qrs_t_angle"], out["peak_qrs_t_angle"] = _angle(a_q, a_t), _angle(pk_q, pk_t)
    svg = a_q + a_t
    out["svg"] = float(np.linalg.norm(svg))
    out["svg_az"], out["svg_el"] = haq_angles(svg)
    out["abs_area_qrs"], out["abs_area_t"] = float(np.linalg.norm(abs_q)), float(np.linalg.norm(abs_t))
    out["vti_qrs_3d"] = float(np.trapezoid(mag[wq], t[wq])) * 1000.0
    out["qt"], out["qrs"] = s["qt"] * 1000.0, s["qrs"] * 1000.0
    x = s["x"]
    i_i, i_f = LEAD_INDEX["I"], LEAD_INDEX["aVF"]
    out["frontal_qrs_axis"] = frontal_axis(np.trapezoid(x[wq, i_i], t[wq]), np.trapezoid(x[wq, i_f], t[wq]))
    out["frontal_t_axis"] = frontal_axis(np.trapezoid(x[wt, i_i], t[wt]), np.trapezoid(x[wt, i_f], t[wt]))
    out["frontal_qrs_t_angle"] = abs(_wrap(out["frontal_t_axis"] - out["frontal_qrs_axis"]))
    for lead in LEADS:
        out[f"net_{lead}"] = float(np.trapezoid(x[wq, LEAD_INDEX[lead]], t[wq])) * 1000.0
    return out


def paced_anchors(e: dict) -> tuple[list, list]:
    q = e["rv_apical_paced_qrs_vector_within_patient"]["values"]
    tv = e["rv_apical_paced_t_vector_and_spatial_qrs_t_angle"]["values"]
    g = e["ventricular_gradient_vs_activation_sequence_rv_pacing"]["values"]
    d = "ddd_day1"
    k = math.sqrt(HAQ_N) / (2 * 1.96)

    def circ(block: dict, key: str, label: str, mk: str) -> tuple:
        c = block[key][d]
        return (f"haq2021 {label}", mk, c["circ_mean"], (c["ci95"][1] - c["ci95"][0]) * k, True)

    a = [("haq2021 QRS area mV*ms", "qrs_area", q["spatial_qrs_area_mV_ms"][d]["mean"],
          q["spatial_qrs_area_mV_ms"][d]["sd"], False),
         circ(q, "area_qrs_azimuth_deg", "QRS area azimuth", "qrs_area_az"),
         circ(q, "area_qrs_elevation_deg", "QRS area elevation", "qrs_area_el"),
         ("haq2021 peak QRS vector mV", "qrs_peak", q["peak_qrs_vector_mV"][d]["mean"],
          q["peak_qrs_vector_mV"][d]["sd"], False),
         circ(q, "peak_qrs_azimuth_deg", "peak QRS azimuth", "qrs_peak_az"),
         circ(q, "peak_qrs_elevation_deg", "peak QRS elevation", "qrs_peak_el"),
         ("haq2021 T area mV*ms", "t_area", tv["spatial_t_area_mV_ms"][d]["mean"], tv["spatial_t_area_mV_ms"][d]["sd"],
          False),
         circ(tv, "area_t_azimuth_deg", "T area azimuth", "t_area_az"),
         circ(tv, "area_t_elevation_deg", "T area elevation", "t_area_el"),
         ("haq2021 peak T vector mV", "t_peak", tv["peak_t_vector_mV"][d]["mean"], tv["peak_t_vector_mV"][d]["sd"], False),
         ("haq2021 sum of |X|,|Y|,|Z| integrals QRST mV*ms", "sai_qrst", g["sum_absolute_qrst_integral_mV_ms"][d]["mean"],
          g["sum_absolute_qrst_integral_mV_ms"][d]["sd"], False)]
    for lead in LEADS:
        a.append((f"QRS notch {lead} (structural)", f"notch_{lead}", 0.0, 0.02, False))
    checks = [circ(tv, "spatial_area_qrs_t_angle_deg", "area QRS-T angle", "area_qrs_t_angle"),
              circ(tv, "spatial_peak_qrs_t_angle_deg", "peak QRS-T angle", "peak_qrs_t_angle"),
              ("haq2021 gradient mV*ms", "svg", g["area_svg_magnitude_mV_ms"][d]["mean"],
               g["area_svg_magnitude_mV_ms"][d]["sd"], False),
              circ(g, "area_svg_azimuth_deg", "gradient azimuth", "svg_az"),
              circ(g, "area_svg_elevation_deg", "gradient elevation", "svg_el")]
    pal = e["temporary_rv_pacing_change_in_qrs_t_area_and_qtc"]["values"]
    qrs_pal = pal["spontaneous_rhythm"]["qrs_ms"]["median"] + pal["rv_apical_minus_spontaneous"]["d_qrs_ms"]["median"]
    for wave, key, mk, dk in (("QRS", "qrs_area_uVs", "abs_area_qrs", "d_qrs_area_uVs"),
                              ("T", "t_area_uVs", "abs_area_t", "d_t_area_uVs")):
        val = pal["spontaneous_rhythm"][key]["median"] + pal["rv_apical_minus_spontaneous"][dk]["median"]
        checks.append((f"palacios2026 RV apical {wave} |area| (QRS {qrs_pal:.0f} ms)", mk, val,
                       pal["rv_apical_minus_spontaneous"][dk]["iqr_width"] / 1.349, False))
    gu = e["rv_paced_qrs_voltage_time_integral_chronic"]["values"]["chronic_rv_pacing_lvef_ge50_n178"]
    checks.append((f"gupta2026 QRS 3-D VTI (chronic RV pacing, QRS {gu['qrs_ms']['mean']:.0f} ms)", "vti_qrs_3d",
                   gu["vti_qrs_3d_uVs"]["mean"], gu["vti_qrs_3d_uVs"]["sd"], False))
    dn = e["rv_paced_qrs_area_heart_failure_upgrade"]["values"]
    checks.append((f"danielsf2026 QRS area (HF, QRS {dn['rv_paced_qrs_duration_ms']['mean']:.0f} ms)", "qrs_area",
                   dn["rv_paced_qrs_area_uVs"]["mean"], dn["rv_paced_qrs_area_uVs"]["sd"], False))
    sh = e["rv_paced_t_vector_amplitude_and_memory_decline"]["values"]["t_amplitude_paced_ddd_mV"]["baseline"]
    checks.append(("shvilkin2009 paced T amplitude mV (Dower VCG)", "t_peak", sh["mean"], sh["sd"], False))
    rs = e["rv_septal_paced_frontal_axis_and_qrs_t_angle"]["values"]["rv_midseptal_pacing"]
    checks.append(("ramalingam2024 frontal QRS axis (RV mid-septal)", "frontal_qrs_axis",
                   rs["frontal_qrs_axis_deg"]["post"]["mean"], rs["frontal_qrs_axis_deg"]["post"]["sd"], True))
    checks.append(("ramalingam2024 frontal QRS-T angle (RV mid-septal)", "frontal_qrs_t_angle",
                   rs["frontal_qrs_t_angle_deg"]["post"]["mean"], rs["frontal_qrs_t_angle_deg"]["post"]["sd"], False))
    checks.append(("haq2021 QT ms (DDD day 1)", "qt", q["qt_ms"][d]["mean"], q["qt_ms"][d]["sd"], False))
    return a, checks


def paced_x0(p: dict[str, float], start: tuple[float, float] | None, e: dict) -> np.ndarray:
    if start is None:
        return np.array([c for w in WIDE for c in heart_vector(p[f"{w}_mv"], p[f"{w}_theta"], p[f"{w}_phi"])])
    q = e["rv_apical_paced_qrs_vector_within_patient"]["values"]
    tv = e["rv_apical_paced_t_vector_and_spatial_qrs_t_angle"]["values"]
    az, el = q["area_qrs_azimuth_deg"]["ddd_day1"]["circ_mean"], q["area_qrs_elevation_deg"]["ddd_day1"]["circ_mean"]
    taz, tel = tv["area_t_azimuth_deg"]["ddd_day1"]["circ_mean"], tv["area_t_elevation_deg"]["ddd_day1"]["circ_mean"]
    d_az, d_el = start
    vecs = [0.5 * haq_dir(az + d_az, el + d_el), 1.4 * haq_dir(az, el), 0.5 * haq_dir(az - d_az, el - d_el),
            0.8 * haq_dir(taz, tel)]
    return np.concatenate(vecs)


def paced_params(x: np.ndarray, base: dict[str, float]) -> dict[str, float]:
    p = dict(base)
    for i, name in enumerate(WIDE):
        p[f"{name}_mv"], p[f"{name}_theta"], p[f"{name}_phi"] = polar(x[3 * i: 3 * i + 3])
    return p


def fit_paced(e: dict, base: dict[str, float]) -> dict[str, float]:
    print("\n" + "=" * 30, "stage paced: vectors of beats of ventricular origin")
    anc, checks = paced_anchors(e)
    kt = kors_transform(e)
    lo, hi = np.full(12, -5.0), np.full(12, 5.0)
    fit = None
    print("multi-start (cost per start):")
    for label, start in {"current table": None, **PACED_STARTS}.items():
        x0 = paced_x0(base, start, e)
        f = least_squares(lambda x: residuals(paced_measure(paced_params(x, base), kt), anc), x0, bounds=(lo, hi),
                          x_scale="jac", ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=MAX_NFEV)
        print(f"  {label:36s} {f.cost:.4f}   ({f.nfev} evaluations, status {f.status})", flush=True)
        if fit is None or f.cost < fit.cost - COST_TIE:
            fit = f
    p = paced_params(fit.x, base)
    m = paced_measure(p, kt)
    _summary(fit, anc, residuals(m, anc))
    print("\nfitted parameters (old -> new):")
    for k in [f"{w}_{c}" for w in WIDE for c in ("mv", "theta", "phi")]:
        print(f"  {k:12s} {base[k]:9.4g} -> {p[k]:9.4g}")
    _report("anchors", anc, m)
    _report("checks, not fitted", checks, m)
    print("  net QRS area by lead at QRS 162 ms (mV*ms): "
          + ", ".join(f"{lead} {m[f'net_{lead}']:+.0f}" for lead in LEADS))
    for label, origin, rr in (("VT at 180/min", cv.ORIGIN_VT, 60.0 / 180.0),
                              ("ventricular escape at 48/min", cv.ORIGIN_VESC, 60.0 / 47.9)):
        rec = recorder(p, origin=origin, rr=rr, n=40)
        b = rec.beats[-1]
        print(f"  {label}: QRS {b[4]:.1f} ms, QT {b[5]:.0f} ms, QTc Bazett {b[5] / math.sqrt(rr):.0f} ms")
    lw = e["ventricular_escape_rhythm_complete_av_block"]["values"]["presumed_ventricular_escape"]
    print(f"  (loewenstein2026 ventricular escape: QRS {lw['qrs_ms']['mean']} +/- {lw['qrs_ms']['sd']} ms, "
          f"QTc Bazett {lw['qtc_ms']['mean']} +/- {lw['qtc_ms']['sd']} ms)")
    return p


# ------------------------------------------------------------------------------------------------ af
def _lead_matrix() -> np.ndarray:
    return project(np.eye(3)).T          # (12, 3): row L is the lead vector of lead L


def af_anchors(e: dict) -> list:
    """(label, function of the lead-RMS dict, target, SD)."""
    pk = e["af_f_rms_amplitude_and_dominant_rate_by_lead_and_type"]["values"]["rms_amplitude_uV"]["all_patients"]
    a = [(f"park2019 RMS {lead} mV", (lambda r, lead=lead: r[lead]), pk[lead]["center"] / 1000.0,
          pk[lead]["sd"] / 1000.0) for lead in ("II", "aVL", "V1")]
    ch = e["af_f_peak_to_nadir_amplitude_I_aVF_V1"]["values"]
    pooled = {}
    for lead in ("I", "aVF", "V1"):
        g1, g2 = ch["recurrence_group_mV"][lead], ch["no_recurrence_group_mV"][lead]
        n1, n2 = 24, 26                                  # group sizes (entry population)
        mean = (n1 * g1["mean"] + n2 * g2["mean"]) / (n1 + n2)
        var = ((n1 - 1) * g1["sd"] ** 2 + (n2 - 1) * g2["sd"] ** 2 + n1 * (g1["mean"] - mean) ** 2
               + n2 * (g2["mean"] - mean) ** 2) / (n1 + n2 - 1)
        pooled[lead] = (mean, math.sqrt(var) / mean)
    for lead in ("I", "aVF"):
        ratio = pooled[lead][0] / pooled["V1"][0]
        sd = ratio * math.hypot(pooled[lead][1], pooled["V1"][1])
        a.append((f"cheng2013 {lead}/V1", (lambda r, lead=lead: r[lead] / r["V1"]), ratio, sd))
    zk = e["af_f_amplitude_and_rate_extended_ecg_paroxysmal_vs_persistent"]["values"]["f_amplitude_uV"]
    cvf = zk["aVF"]["total"]["sd"] / zk["aVF"]["total"]["mean"]
    for lead in ("V4", "V5", "V6"):
        ratio = zk[lead]["total"]["mean"] / zk["aVF"]["total"]["mean"]
        sd = ratio * math.hypot(zk[lead]["total"]["sd"] / zk[lead]["total"]["mean"], cvf)
        a.append((f"zink2022 {lead}/aVF", (lambda r, lead=lead: r[lead] / r["aVF"]), ratio, sd))
    return a


def af_rms(c: np.ndarray) -> dict[str, float]:
    lm = _lead_matrix()
    return {lead: float(math.sqrt(max(lm[i] @ c @ lm[i], 0.0))) for i, lead in enumerate(LEADS)}


def _f_cov(x: np.ndarray) -> np.ndarray:
    f1, f2 = x[:3], x[3:]
    return 0.5 * (np.outer(f1, f1) + np.outer(f2, f2))


def trend_sd_rel(p: dict[str, float], jitter: float) -> float:
    """Mean over AF_SEEDS of SD / mean of the 0.5-s-window f-wave frequency in V1 (least-squares sinusoid fit
    per window, frequency grid 2-12 Hz refined by a parabola through the best three grid points)."""
    fs, n_win = AF_FS, int(round(AF_WIN_S * AF_FS))
    tau = np.arange(n_win) / fs
    grid = np.arange(2.0, 12.0001, 0.02)
    basis = []
    for f in grid:
        a = np.column_stack([np.cos(2 * math.pi * f * tau), np.sin(2 * math.pi * f * tau), np.ones(n_win)])
        basis.append(np.linalg.qr(a)[0])
    q = np.concatenate(basis, axis=1)                                     # (n_win, 3 * n_grid)
    v1 = _lead_matrix()[LEAD_INDEX["V1"]]
    out = []
    for seed in AF_SEEDS:
        rec = EcgRecorder(params=dict(p, f_jitter=jitter), seed=seed)
        t = 10.0 + np.arange(int(round(AF_REC_S * fs))) / fs
        y = rec.f_waves(t) @ v1
        w = y[: (y.size // n_win) * n_win].reshape(-1, n_win)
        en = ((w @ q) ** 2).reshape(w.shape[0], grid.size, 3).sum(axis=2)
        i = np.clip(np.argmax(en, axis=1), 1, grid.size - 2)
        r = np.arange(w.shape[0])
        y0, y1, y2 = en[r, i - 1], en[r, i], en[r, i + 1]
        den = y0 - 2 * y1 + y2
        off = np.where(np.abs(den) > 1e-18, 0.5 * (y0 - y2) / den, 0.0)
        f_est = grid[i] + np.clip(off, -1.0, 1.0) * 0.02
        out.append(f_est.std() / f_est.mean())
    return float(np.mean(out))


def fit_af(e: dict, base: dict[str, float]) -> dict[str, float]:
    print("\n" + "=" * 30, "stage af: f-wave components and frequency scatter")
    anc = af_anchors(e)

    def res(x: np.ndarray) -> np.ndarray:
        r = af_rms(_f_cov(x))
        return np.array([(fn(r) - tgt) / sd for _l, fn, tgt, sd in anc])

    starts = [np.concatenate([heart_vector(base["f_mv"], base["f_theta"], base["f_phi"]),
                              heart_vector(base["f2_mv"], base["f2_theta"], base["f2_phi"])]),
              np.array([0.0, 0.05, -0.05, 0.05, 0.0, 0.0]), np.array([0.03, 0.03, 0.08, -0.03, 0.06, 0.0]),
              np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.08])]
    fit = None
    for x0 in starts:
        f = least_squares(res, x0, x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=20000)
        if fit is None or f.cost < fit.cost - 1e-12:
            fit = f
    c = _f_cov(fit.x)
    lam, vec = np.linalg.eigh(c)
    p = dict(base)
    for pre, i in (("f", 2), ("f2", 1)):
        u = vec[:, i] * (1.0 if vec[np.argmax(np.abs(vec[:, i])), i] > 0 else -1.0)
        _m, th, ph = polar(u)
        p[f"{pre}_mv"], p[f"{pre}_theta"], p[f"{pre}_phi"] = math.sqrt(2.0 * max(lam[i], 0.0)), th, ph
    r = af_rms(c)
    print(f"cost {fit.cost:.4f}; covariance eigenvalues (mV^2) {np.round(lam, 7)}")
    print("anchors (target, SD; model; scaled residual):")
    for (label, fn, tgt, sd), ri in zip(anc, fit.fun):
        print(f"  {label:44s} {tgt:9.4g} {sd:8.3g}   {fn(r):9.4g}   {ri:+6.2f}")
    print("  model lead RMS (uV): " + ", ".join(f"{lead} {1000 * r[lead]:.1f}" for lead in LEADS))
    pk = e["af_f_rms_amplitude_and_dominant_rate_by_lead_and_type"]["values"]
    print(f"  (park2019 V1 dominant rate {pk['V1_dominant_rate_Hz']['all_patients']['center']} Hz -> f_hz; "
          f"orthogonality of the written-back directions: "
          f"{abs(heart_vector(1, p['f_theta'], p['f_phi']) @ heart_vector(1, p['f2_theta'], p['f2_phi'])):.1e})")
    ab = e["af_f_frequency_trend_variability_and_respiratory_modulation"]["values"]["per_patient_frequency_trend_baseline_Hz"]
    target = float(np.mean([v["sd"] / v["mean"] for v in ab.values()]))
    g = lambda j: trend_sd_rel(p, j) - target  # noqa: E731
    jit = brentq(g, 0.005, 0.5, xtol=1e-4)
    p["f_jitter"] = jit
    print(f"f_jitter: target SD/mean of the 0.5-s frequency trend {100 * target:.2f}% (abdollahpur2021, mean of "
          f"{len(ab)} patients) -> f_jitter {jit:.4f} (model {100 * (g(jit) + target):.2f}%; at the old "
          f"{base['f_jitter']}: {100 * (g(base['f_jitter']) + target):.2f}%)")
    # simulated check: lead RMS of 10-s strips with the fitted components, several seeds
    sims = []
    for seed in range(8):
        rec = EcgRecorder(params=p, seed=seed)
        t = 5.0 + np.arange(5000) / 500.0
        sims.append(np.sqrt((project(rec.f_waves(t)) ** 2).mean(axis=0)))
    sims = np.array(sims) * 1000.0
    print("  simulated 10-s RMS, mean (SD) over 8 strips, uV: "
          + ", ".join(f"{lead} {sims[:, i].mean():.0f} ({sims[:, i].std():.0f})" for i, lead in enumerate(LEADS)))
    print("fitted parameters (old -> new):")
    for k in ("f_mv", "f_theta", "f_phi", "f2_mv", "f2_theta", "f2_phi", "f_jitter"):
        print(f"  {k:12s} {base[k]:9.4g} -> {p[k]:9.4g}")
    return p


# ------------------------------------------------------------------------------------------------ k
ST_LEADS = tuple(lead for lead in LEADS if lead != "aVR")


def st_deepest(p: dict[str, float], k: float, rr: float) -> tuple[float, str]:
    """Deepest point (mV) from J + 20 to J + 80 ms over the leads other than aVR (whose ST-T is negative in a
    normal ECG, so ST depression is not read there), and the lead."""
    rec = recorder(p, rr=rr, k=k)
    s = rec.beat_signals(seconds=rec.t_now)
    t, x = s["t"], s["x"]
    j = s["t_q"] + s["qrs"]
    w = (t >= j + 0.020) & (t <= j + 0.080)
    lows = x[w][:, [LEAD_INDEX[lead] for lead in ST_LEADS]].min(axis=0)
    i = int(np.argmin(lows))
    return float(lows[i]), ST_LEADS[i]


def fit_k(e: dict, base: dict[str, float]) -> dict[str, float]:
    print("\n" + "=" * 30, "stage k: hypokalaemic ST depression")
    r = e["k_st_depression_prevalence_by_k_hypokalaemia"]["values"]
    k_med = np.array(r["k_median_mmol_L"], float)
    z = norm.ppf(np.array(r["st_depression_ge_1mm_pct"]) / 100.0)
    slope, icept = np.polyfit(k_med, z, 1)
    k50 = -icept / slope
    hr = e["u_wave_presence_by_k_hypokalaemia"]["values"]["heart_rate_bpm"]["mean"]
    i_band = int(np.argmin(np.abs(k_med - k50)))
    rr = 60.0 / hr[i_band]
    print(f"ramadurai2025: K medians {[float(x) for x in k_med]}, ST depression >= 0.1 mV in {r['st_depression_ge_1mm_pct']}%; "
          f"probit line z = {icept:.3f} + {slope:.3f} K -> half the patients at K {k50:.3f} mmol/L; "
          f"R-R {rr:.3f} s (mean heart rate {hr[i_band]}/min of the {r['k_band_mmol_L'][i_band]} band)")
    g = lambda d: st_deepest(dict(base, k_st_dep_mv=d), k50, rr)[0] + 0.1  # noqa: E731
    d = brentq(g, 0.0, 0.5, xtol=1e-6)
    p = dict(base, k_st_dep_mv=d)
    lo, lead = st_deepest(p, k50, rr)
    print(f"k_st_dep_mv {base['k_st_dep_mv']:.4g} -> {d:.4g} (deepest ST point {lo:.3f} mV in {lead} at K {k50:.2f}; "
          f"at K 4.2 / 3.2 / 2.7 / 2.2: " + ", ".join(f"{st_deepest(p, kk, rr)[0]:.3f}" for kk in (4.2, 3.2, 2.7, 2.2))
          + " mV)")
    return p


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("sinus", "paced", "af", "k"), help="run one stage (default: all, in order)")
    a = ap.parse_args()
    e = _entries()
    base = ecg_params()
    p = dict(base)
    stages = [a.stage] if a.stage else ["sinus", "paced", "af", "k"]
    for st in stages:
        p = {"sinus": fit_sinus, "paced": fit_paced, "af": fit_af, "k": fit_k}[st](e, p)
    print("\nECG_DEFAULTS values (changed):")
    for k in base:
        if p[k] != base[k]:
            print(f'    "{k}": {p[k]:.4g}')


if __name__ == "__main__":
    main()
