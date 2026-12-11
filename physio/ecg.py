"""Electrocardiogram layer: intervals, axes and a 12-lead ECG that match the simulated beats.

The circulation core decides when the atria and the ventricles depolarise (sinus node and AV conduction,
AF, escape rhythms, VT) and records, for every ventricular beat, its electrical origin and its PR interval
(`cv_core.B_ORIGIN`, `cv_core.B_PR`), plus the time of every P wave (`ChunkResult.atrial`). This layer turns
those events into what an ECG machine and a bedside monitor would show.

Model
-----
* Heart vector. Each wave (P, QRS, ST-T, U, AF fibrillatory waves) is the time course of one 3-D heart
  vector in the Frank frame: X toward the patient's left, Y toward the feet, Z toward the back. Each
  standard lead is a fixed linear projection of that vector (Dower transform), so the twelve leads stay
  mutually consistent: axis, R-wave progression and T-wave concordance follow from a handful of vectors.
  Leads III, aVR, aVL and aVF are derived from I and II exactly as an electrocardiograph derives them.
* Wave shapes. QRS: three Gaussian components (initial septal, main left-ventricular, terminal basal) whose
  centres and widths are fixed fractions of the QRS duration, so the complex spans the QRS duration at
  +/-2 SD. P: a right-atrial then a left-atrial component spanning the P duration the same way. T: an
  asymmetric Gaussian whose descending limb fixes the end of T by the tangent method (end = peak + 2 SD of
  the descending limb, where the steepest tangent meets the baseline). U: an asymmetric Gaussian oriented
  like T that rises from the end of T to its peak over 2 SD and decays over 2 SD of a longer limb. Beats of
  ventricular origin (VT, ventricular escape) use their own three QRS components and T vector, shaped like a
  right-ventricular apical paced beat. AF: fibrillatory waves made of two orthogonal components, each a sum of
  three sinusoids near the dominant f-wave frequency.
* Fitted values (tools/fit_ecg_vcg.py). The normal-beat P, QRS and T vectors, the width of the P components
  and the T time course are fitted to verified normal values of healthy men aged 40-49 where the source gives
  them (the reference patient is a 40-year-old man); the ventricular-origin vectors to right-ventricular
  apical paced beats; the f-wave components to f-wave amplitudes by lead, and the scatter of their frequencies
  to the measured short-term variation of the f-wave frequency; the hypokalaemic ST depression to its
  prevalence by potassium band.
* Intervals. PR comes from the core. QRS duration is the patient's value, longer for beats of ventricular
  origin (separate VT and ventricular-escape durations) and in hyperkalaemia. QT follows a power law of an
  exponentially weighted R-R history (time constant from the QT/RR hysteresis of healthy adults), so it lags
  behind heart-rate changes; a wider QRS lengthens QT by the extra QRS time (JT kept). Serum potassium changes
  T, U, ST, QRS, P and QT.
* Recording noise: broadband noise of a supine resting ECG plus respiratory baseline wander as an
  electrocardiograph shows it after its zero-phase baseline filter.
* Measurement. Like an electrocardiograph: heart rate from R-R, PR/QRS/QT as medians over the strip's
  beats, QTc by Bazett and Fridericia, frontal axes from net wave areas in leads I and aVF, and (morphology)
  per-lead amplitudes plus the vectorcardiogram reconstructed by the inverse Dower transform.

Every number in ECG_DEFAULTS and DOWER carries a provenance like physio/params.py: a key in
validation/sources.yaml (values read from the verified entries in validation/params/ecg*.yaml), a `calibrated:`
label naming what it was fitted to, or `structural` for a modelling choice that is not a measured quantity.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import cv_core as cv

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
LEAD_INDEX = {n: i for i, n in enumerate(LEADS)}

# Dower transform rows (Frank X, Y, Z -> lead, mV per mV), in the order I, II, V1..V6; I and II are referred
# to the right arm, V1-V6 to Wilson's central terminal. Identical, coefficient by coefficient, to the verified
# entry dower_matrix in validation/params/ecg.yaml.
DOWER_ROWS = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
DOWER = np.array([
    [0.632, -0.235, 0.059],
    [0.235, 1.066, -0.132],
    [-0.515, 0.157, -0.917],
    [0.044, 0.164, -1.387],
    [0.882, 0.098, -1.277],
    [1.213, 0.127, -0.601],
    [1.125, 0.127, -0.086],
    [0.831, 0.076, 0.230],
])
DOWER_PROVENANCE = "dower_us5711304"
# Electrocardiographs reconstruct the VCG from I, II and V1-V6 with the inverse Dower transform (Edenbrandt &
# Pahlm), which is the pseudo-inverse of DOWER (the published coefficients agree within 0.0005, verified entry
# inverse_dower_matrix); so the VCG measured from the synthesised leads is the heart vector itself.
INV_DOWER = np.linalg.pinv(DOWER)

# Provenance labels shared by several parameters.
_VCG_FIT = ("calibrated:normal-beat P, QRS and T vectors, P component width and T time course fitted "
            "(tools/fit_ecg_vcg.py, stage sinus) to men aged 40-49: rijnbeek2014 inverse-Dower spatial P/QRS/T "
            "maxima and J vector, P/QRS/T axes from net areas (VCG frontal, VCG horizontal for P, leads I/aVF), "
            "spatial QRS-T angle, P amplitudes in I, II, V1 and V2, R and S in V1-V6, positive T in the 12 leads; "
            "havmoller2007 orthogonal P-wave extremes and their times (healthy adults aged 40-49, times scaled to "
            "the P duration); prasertwitayakij2026 P-terminal force in V1 (men); haarmark2010 V5 T peak-to-end and "
            "steepest descent (men); scherptong2008 QRS and T integrals and ventricular gradient (young men, scaled "
            "to 40-49 y by the rijnbeek2014 age ratios); P upright in I and II and no QRS notching")
_PACED_FIT = ("calibrated:ventricular-origin vectors fitted (tools/fit_ecg_vcg.py, stage paced) to haq2021 "
              "right-ventricular apical paced beats on day 1 (Kors VCG, QRS 162 ms, R-R 825 ms): QRS and T area "
              "vectors and peak QRS vector (magnitude, azimuth, elevation), peak T magnitude and the summed absolute "
              "X, Y and Z integrals over QRS and T; no QRS notching")
_AF_FIT = ("calibrated:f-wave components fitted (tools/fit_ecg_vcg.py, stage af) to park2019 f-wave RMS amplitudes "
           "in II, aVL and V1 (all patients), cheng2013 lead I and aVF amplitudes relative to V1 and zink2022 V4-V6 "
           "amplitudes relative to aVF")
_HYPERK = ("calibrated:rhythm_ecg.electrolyte.hyperkalaemia_ecg_sequence (ECG-layer part of the sequence checked "
           "in tests/test_ecg.py; the magnitude is not fixed by a quantitative source)")
_HYPOK_U = ("calibrated:rhythm_ecg.electrolyte.hypokalaemia_u_wave (U as tall as T at K 2.7 mmol/L, checked in "
            "tests/test_ecg.py)")

# name: (value, provenance, note). Angles: theta is the frontal-plane angle (0 = left, +90 = feet), phi the
# angle out of the frontal plane (+ = posterior), both in degrees.
ECG_DEFAULTS: dict[str, tuple[float, str, str]] = {
    # ---------------- intervals --------------------------------------------------------------------
    "qrs_ms": (100.0, "rijnbeek2014", "QRS duration of conducted beats, men 40-49 y (median)"),
    "qrs_female_ms": (-10.0, "rijnbeek2014", "women minus men, 40-49 y medians (90 vs 100 ms)"),
    "qt_ref_ms": (401.0, "andrsova2022", "QT at a hysteresis-corrected R-R of 1 s, men (individually corrected QTc)"),
    "qt_female_ms": (20.0, "andrsova2022", "women minus men at the same R-R (individually corrected QTc 421 vs 401 ms)"),
    "qt_rr_exp": (0.344, "malik2019", "b in QT = qt_ref * RR^b (RR in s): mean individual log-linear QT/RR slope"),
    "qt_tau_s": (41.7, "andrsova2022", "time constant of the exponential R-R history that drives QT, men "
                 "(95% of the adaptation within 125 s; 125 / ln 20)"),
    "qt_tau_female_s": (39.4, "andrsova2022", "the same in women (118 s / ln 20)"),
    # ---------------- P wave (sinus) ---------------------------------------------------------------
    "p_dur_ms": (110.0, "rijnbeek2014", "P duration, men 40-49 y (median)"),
    "p_ra_sd_ms": (21.4, _VCG_FIT, "SD of the right-atrial Gaussian, centred 2 SD after P onset (with the "
                   "left-atrial one centred 2 SD before P end, the two span the P duration); one SD is fitted for "
                   "both components, since the data do not separate them"),
    "p_la_sd_ms": (21.4, _VCG_FIT, "SD of the left-atrial Gaussian (equal to p_ra_sd_ms)"),
    "p_mv": (0.07544, _VCG_FIT, "right-atrial vector magnitude"),
    "p_theta": (56.97, _VCG_FIT, "mean frontal angle of the right- and left-atrial vectors"),
    "p_la_ratio": (1.023, _VCG_FIT, "left-atrial / right-atrial vector magnitude"),
    "p_split_deg": (27.93, _VCG_FIT, "right-atrial minus left-atrial frontal angle"),
    "p_ra_phi": (-34.78, _VCG_FIT, "right-atrial angle out of the frontal plane (- = anterior)"),
    "p_la_phi": (25.79, _VCG_FIT, "left-atrial angle out of the frontal plane (+ = posterior)"),
    # ---------------- QRS, normal conduction --------------------------------------------------------
    # component centres and SDs as fractions of the QRS duration (onset = q1 centre - 2 SD, offset = q3 centre
    # + 2 SD); the three-Gaussian decomposition is a modelling choice
    "q1_at": (12.0 / 95.0, "structural", "septal component centre / QRS duration"),
    "q1_sd": (6.0 / 95.0, "structural", "septal component SD / QRS duration"),
    "q2_at": (45.0 / 95.0, "structural", "main left-ventricular component centre / QRS duration"),
    "q2_sd": (13.0 / 95.0, "structural", ""),
    "q3_at": (75.0 / 95.0, "structural", "terminal (basal) component centre / QRS duration"),
    "q3_sd": (10.0 / 95.0, "structural", ""),
    "q1_mv": (0.1726, _VCG_FIT, "initial (septal) vector"),
    "q1_theta": (164.8, _VCG_FIT, ""),
    "q1_phi": (-58.5, _VCG_FIT, ""),
    "q2_mv": (1.358, _VCG_FIT, "main left-ventricular vector"),
    "q2_theta": (35.75, _VCG_FIT, ""),
    "q2_phi": (13.22, _VCG_FIT, ""),
    "q3_mv": (0.6134, _VCG_FIT, "terminal (basal) vector"),
    "q3_theta": (-149.7, _VCG_FIT, ""),
    "q3_phi": (61.79, _VCG_FIT, ""),
    # ---------------- T and U ----------------------------------------------------------------------
    "t_mv": (0.4488, _VCG_FIT, "maximal T vector"),
    "t_theta": (28.68, _VCG_FIT, ""),
    "t_phi": (-33.94, _VCG_FIT, ""),
    "t_desc_frac": (0.1334, _VCG_FIT, "SD of the descending T limb as a fraction of QT"),
    "t_asc_ratio": (1.602, _VCG_FIT, "SD of the ascending T limb / SD of the descending limb"),
    "u_ratio": (0.11, "rautaharju2009", "U amplitude / T amplitude at normal K (about 11% where U is largest, V2-V3)"),
    "u_delay_ms": (72.0, "fereniec2014", "U peak after the end of T (72 +/- 12 ms in healthy adults)"),
    "u_sd_ms": (36.0, "fereniec2014", "SD of the rising U limb: U starts at the end of T and peaks 72 ms later, "
                "taken as 2 SD (the module's wave-edge convention)"),
    "u_decay_sd_ms": (78.0, "fereniec2014", "SD of the decaying U limb: U lasts 228 ms, of which 228 - 72 = 156 ms "
                      "after the peak, taken as 2 SD"),
    # ---------------- AF fibrillatory waves: two orthogonal components (main, second), each a sum of three
    # sinusoids near f_hz with random phases; a component's RMS is its *_mv / sqrt(2) -----------------
    "f_mv": (0.06036, _AF_FIT, "main f-wave component amplitude"),
    "f_theta": (-69.52, _AF_FIT, "main component direction"),
    "f_phi": (57.79, _AF_FIT, ""),
    "f2_mv": (0.03804, _AF_FIT, "second f-wave component amplitude (orthogonal to the main one)"),
    "f2_theta": (35.63, _AF_FIT, ""),
    "f2_phi": (9.349, _AF_FIT, ""),
    "f_hz": (5.89, "park2019", "dominant f-wave frequency in V1, patients newly diagnosed with AF (5.89 +/- 1.96 Hz)"),
    "f_jitter": (0.07354, "calibrated:abdollahpur2021 within-recording SD of the V1 f-wave frequency trend over its "
                 "mean (6.15%, mean of six patients), matched by the same measure (least-squares sinusoid frequency "
                 "per 0.5-s window) on 16 simulated 5-min V1 f-wave signals (tools/fit_ecg_vcg.py, stage af)",
                 "SD of each sinusoid's frequency offset, fraction of f_hz"),
    # ---------------- beats of ventricular origin (VT, ventricular escape) ---------------------------
    "w_qrs_ms": (177.8, "kashou2022", "QRS duration of VT (wide-complex tachycardia proven VT, 177.8 +/- 32.9 ms)"),
    "w_qrs_esc_ms": (141.5, "loewenstein2026", "QRS duration of a ventricular escape rhythm in complete AV block "
                     "(141.5 +/- 14.8 ms)"),
    "w1_at": (35.0 / 160.0, "structural", "component centres and SDs as fractions of the wide QRS duration"),
    "w1_sd": (17.0 / 160.0, "structural", ""),
    "w2_at": (85.0 / 160.0, "structural", ""),
    "w2_sd": (25.0 / 160.0, "structural", ""),
    "w3_at": (130.0 / 160.0, "structural", ""),
    "w3_sd": (15.0 / 160.0, "structural", ""),
    "w1_mv": (0.2139, _PACED_FIT, "initial vector of ventricular-origin beats"),
    "w1_theta": (-148.9, _PACED_FIT, ""),
    "w1_phi": (-5.864, _PACED_FIT, ""),
    "w2_mv": (1.358, _PACED_FIT, "main vector"),
    "w2_theta": (-122.4, _PACED_FIT, ""),
    "w2_phi": (56.77, _PACED_FIT, ""),
    "w3_mv": (0.7244, _PACED_FIT, "terminal vector"),
    "w3_theta": (-115.2, _PACED_FIT, ""),
    "w3_phi": (60.97, _PACED_FIT, ""),
    "wt_mv": (0.8024, _PACED_FIT, "discordant T of ventricular-origin beats"),
    "wt_theta": (42.89, _PACED_FIT, ""),
    "wt_phi": (-43.99, _PACED_FIT, ""),
    "w_qt_add_ms": (-1.0, "abdin2026", "QT change of ventricular-origin beats beyond the extra QRS duration: JT "
                    "changed by -1 ms with RV pacing at a matched rate"),
    # ---------------- potassium -------------------------------------------------------------------
    # Krogager 2019: below 4.1 mmol/L the ECG changes steeply with K, between 4.2 and 6.0 only weakly
    "k_ref": (4.2, "krogager2019", "K at which no potassium effect applies (start of the weak-association range)"),
    "k_low_thr": (4.1, "krogager2019", "hypokalaemic changes grow below this K (top of the steep range)"),
    "k_qt_lo_ms": (12.8, "krogager2019", "QT lengthening at R-R 1 s per mmol/L below k_low_thr (QTcF slope)"),
    "k_t_flat": (0.1158, "krogager2019", "relative T-amplitude fall per mmol/L below k_low_thr (43.1 uV per mmol/L "
                 "in V5 over the 372 uV V5 T amplitude at K 4.1 of the same cohort)"),
    "k_p_dur_lo_ms": (2.7, "krogager2019", "P-duration lengthening per mmol/L below k_low_thr"),
    "k_qt_hi_ms": (2.91, "krogager2019_esc", "QT shortening at R-R 1 s per mmol/L above k_ref"),
    "k_t_rise": (0.0335, "krogager2019_esc", "relative T-amplitude rise per mmol/L above k_ref"),
    "k_t_thr": (5.5, _HYPERK, "T peaking begins (mmol/L)"),
    "k_t_gain": (0.45, _HYPERK, "extra relative T-amplitude rise per mmol/L above k_t_thr"),
    "k_t_narrow": (0.35, _HYPERK, "relative narrowing of the ascending T limb per mmol/L above k_t_thr"),
    "k_qrs_thr": (6.5, _HYPERK, "QRS widening begins (mmol/L)"),
    "k_qrs_widen": (0.30, _HYPERK, "relative QRS widening per mmol/L above k_qrs_thr"),
    "k_p_thr": (6.5, _HYPERK, "P flattening begins (mmol/L)"),
    "k_p_loss": (8.0, _HYPERK, "P wave no longer visible (mmol/L)"),
    "k_u_grow": (4.74, _HYPOK_U, "U amplitude factor 1 + k_u_grow * (k_low_thr - K)"),
    "k_st_dep_mv": (0.05991, "calibrated:ramadurai2025 share of hypokalaemic patients with ST depression of at "
                    "least 0.1 mV in three K bands: a probit line through the bands puts half the patients at 0.1 mV "
                    "at K 2.55 mmol/L, matched there (R-R 0.61 s, the band's mean heart rate) by the deepest point "
                    "from J+20 to J+80 ms of the most depressed lead other than aVR (tools/fit_ecg_vcg.py, stage k)",
                    "ST depression along -T per mmol/L below k_low_thr"),
    # ---------------- recording noise (diagnostic 12-lead, patient at rest) ---------------------------
    # baseline wander as recorded: two sinusoids shaped like a published test wander; shown through the
    # electrocardiograph's zero-phase baseline filter (a first-order high-pass run forward and backward, a
    # structural choice of filter order), which passes a sinusoid at f with gain (f/fc)^2 / (1 + (f/fc)^2)
    "bw_mv": (0.40, "pottala1989", "respiratory baseline wander before filtering (test wander built to mimic "
              "typical wander: 400 uV at the breathing rate)"),
    "bw_hz": (0.235, "abdollahpur2021", "breathing rate at rest from the ECG (0.235 Hz = 14.1/min)"),
    "drift_hz": (0.45, "pottala1989", "second, faster wander component of the test wander"),
    "drift_ratio": (0.75, "pottala1989", "second wander component / respiratory wander (300 / 400 uV)"),
    "bw_hp_hz": (0.67, "kligfield2007", "electrocardiograph baseline filter: zero-phase high-pass, the highest "
                 "cutoff the AHA recommendation allows for zero-phase filters"),
    "emg_mv": (0.0044, "batchvarov2002", "SD of broadband noise of a supine resting ECG (white-noise equivalent "
               "of a 6.27 uV residuum RMSSD)"),
}

ORIGIN_NAMES = {cv.ORIGIN_SINUS: "sinus", cv.ORIGIN_AF: "af", cv.ORIGIN_ESCAPE: "junctional escape",
                cv.ORIGIN_VT: "ventricular tachycardia", cv.ORIGIN_VESC: "ventricular escape"}
WIDE_ORIGINS = (cv.ORIGIN_VT, cv.ORIGIN_VESC)


def ecg_params(**overrides: float) -> dict[str, float]:
    p = {k: v[0] for k, v in ECG_DEFAULTS.items()}
    for k, v in overrides.items():
        if k not in p:
            raise KeyError(f"unknown ECG parameter {k!r}")
        p[k] = float(v)
    return p


def heart_vector(mag: float, theta_deg: float, phi_deg: float) -> np.ndarray:
    """Frank-frame vector from a magnitude, a frontal-plane angle (0 = left, +90 = feet) and an angle out
    of the frontal plane (+ = posterior)."""
    th, ph = math.radians(theta_deg), math.radians(phi_deg)
    return mag * np.array([math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th), math.sin(ph)])


def project(v: np.ndarray) -> np.ndarray:
    """Heart vector time course (n, 3) -> twelve standard leads (n, 12), in LEADS order."""
    d = v @ DOWER.T                       # I, II, V1..V6
    i, ii = d[:, 0], d[:, 1]
    out = np.empty((v.shape[0], 12))
    out[:, 0] = i
    out[:, 1] = ii
    out[:, 2] = ii - i                    # III
    out[:, 3] = -(i + ii) / 2.0           # aVR
    out[:, 4] = i - ii / 2.0              # aVL
    out[:, 5] = ii - i / 2.0              # aVF
    out[:, 6:] = d[:, 2:]
    return out


def vcg_from_leads(x: np.ndarray, transform: np.ndarray | None = None) -> np.ndarray:
    """Twelve leads (n, 12) -> reconstructed Frank X, Y, Z (n, 3). `transform` is a 3 x 8 matrix over the
    leads I, II, V1..V6 (DOWER_ROWS order); default the inverse Dower transform."""
    idx = [LEAD_INDEX[n] for n in DOWER_ROWS]
    return x[:, idx] @ (INV_DOWER if transform is None else transform).T


def frontal_axis(a_i: float, a_avf: float) -> float:
    """Frontal axis (deg) from net areas (or amplitudes) in leads I and aVF, hexaxial convention."""
    return math.degrees(math.atan2(a_avf * 2.0 / math.sqrt(3.0), a_i))


# ------------------------------------------------------------------------------------------------
# potassium effects
# ------------------------------------------------------------------------------------------------
def k_effects(k: float, p: dict[str, float]) -> dict[str, float]:
    """Multipliers and offsets that serum K (mmol/L) applies to the ECG."""
    hi = max(0.0, k - p["k_ref"])
    hi_t = max(0.0, k - p["k_t_thr"])
    hi_q = max(0.0, k - p["k_qrs_thr"])
    lo = max(0.0, p["k_low_thr"] - k)
    p_gain = 1.0
    if k > p["k_p_thr"]:
        p_gain = max(0.0, 1.0 - (k - p["k_p_thr"]) / max(p["k_p_loss"] - p["k_p_thr"], 1e-6))
    # No verified source gives the QRS amplitude or the P duration in hyperkalaemia, so the widened QRS keeps its
    # component amplitudes and the fading P keeps its duration (no parameter for either).
    return {
        "t_gain": (1.0 + p["k_t_rise"] * hi + p["k_t_gain"] * hi_t) * max(0.0, 1.0 - p["k_t_flat"] * lo),
        "t_asc": 1.0 / (1.0 + p["k_t_narrow"] * hi_t),
        "qt_ms": p["k_qt_lo_ms"] * lo - p["k_qt_hi_ms"] * hi,
        "qrs": 1.0 + p["k_qrs_widen"] * hi_q,
        "p_gain": p_gain,
        "p_add_ms": p["k_p_dur_lo_ms"] * lo,
        "u_gain": 1.0 + p["k_u_grow"] * lo,
        "st_mv": -p["k_st_dep_mv"] * lo,
    }


# ------------------------------------------------------------------------------------------------
# recorder: beats -> per-beat electrical description, with QT adaptation
# ------------------------------------------------------------------------------------------------
BEAT_COLS = ("t_q", "rr", "origin", "pr", "qrs", "qt", "k")


@dataclass
class EcgRecorder:
    """Collects simulated beats and P waves and keeps the electrical state needed to draw and measure an
    ECG. Use `add(chunk_result, k_mmol)` after every CVSim.run, then `strip()`, `measure()` or `morphology()`."""
    params: dict[str, float] = field(default_factory=ecg_params)
    sex: str = "M"
    seed: int = 0
    keep_s: float = 60.0

    def __post_init__(self) -> None:
        self.beats = np.zeros((0, len(BEAT_COLS)))
        self.atrial = np.zeros(0)
        self.rr_eff = float("nan")
        self.rr_last = float("nan")
        self.t_last = float("nan")
        self.t_now = 0.0

    @property
    def female(self) -> bool:
        return self.sex.upper().startswith("F")

    # ---- state for Patient snapshots
    def state(self) -> dict:
        return {"beats": self.beats.copy(), "atrial": self.atrial.copy(), "rr_eff": self.rr_eff,
                "rr_last": self.rr_last, "t_last": self.t_last, "t_now": self.t_now}

    def set_state(self, s: dict) -> None:
        self.beats = s["beats"].copy()
        self.atrial = s["atrial"].copy()
        self.rr_eff = s["rr_eff"]
        self.rr_last = s.get("rr_last", float("nan"))
        self.t_last = s["t_last"]
        self.t_now = s["t_now"]

    def qt_steady_ms(self, rr_s: float, k: float | None = None) -> float:
        """Steady-state QT (ms) of a conducted beat at R-R `rr_s` (s) and serum K (mmol/L)."""
        p = self.params
        k = p["k_ref"] if k is None else k
        base = p["qt_ref_ms"] + (p["qt_female_ms"] if self.female else 0.0) + k_effects(k, p)["qt_ms"]
        return base * rr_s ** p["qt_rr_exp"]

    def add(self, res, k_mmol: float | None = None) -> None:
        """Append the beats and P waves of one ChunkResult."""
        self.add_arrays(res.beats, res.atrial, float(res.t1), k_mmol)

    def add_arrays(self, b: np.ndarray, atrial: np.ndarray | None, t1: float, k_mmol: float | None = None) -> None:
        """Append per-beat records (cv_core layout), P-wave times and the chunk end time."""
        p = self.params
        k_mmol = p["k_ref"] if k_mmol is None else float(k_mmol)
        ke = k_effects(k_mmol, p)
        tau = p["qt_tau_female_s"] if self.female else p["qt_tau_s"]
        rows = []
        qrs0 = p["qrs_ms"] + (p["qrs_female_ms"] if self.female else 0.0)
        for row in b:
            t_q = float(row[cv.B_T_ONSET])
            rr = float(row[cv.B_RR])        # this beat's own cycle: onset to the next beat's onset
            if not math.isnan(self.t_last) and t_q <= self.t_last + 1e-9:
                continue
            # R-R history that drives QT: an exponential filter in time over the cycle lengths that have
            # elapsed before this beat (causal: the previous beat's cycle fills the gap since it began). Time
            # weighting also bridges gaps (fast-forward mode, where the core runs only part of each slow step).
            if math.isnan(self.rr_eff):
                self.rr_eff = rr
            else:
                gap = t_q - self.t_last if not math.isnan(self.t_last) else rr
                level = self.rr_last if not math.isnan(self.rr_last) else rr
                a = 1.0 - math.exp(-max(gap, 0.0) / tau)
                self.rr_eff += a * (level - self.rr_eff)
            origin = int(round(row[cv.B_ORIGIN]))
            wide = origin in WIDE_ORIGINS
            qt = self.qt_steady_ms(self.rr_eff, k_mmol)
            if wide:
                qrs = (p["w_qrs_esc_ms"] if origin == cv.ORIGIN_VESC else p["w_qrs_ms"]) * ke["qrs"]
                qt += p["w_qt_add_ms"]
            else:
                qrs = qrs0 * ke["qrs"]
            qt += qrs - qrs0          # a wider QRS lengthens QT by the extra depolarisation time
            rows.append((t_q, rr, origin, float(row[cv.B_PR]), qrs, qt, k_mmol))
            self.t_last = t_q
            self.rr_last = rr
        if rows:
            self.beats = np.vstack([self.beats, np.array(rows)])
        if atrial is not None and len(atrial):
            self.atrial = np.concatenate([self.atrial, atrial])
        self.t_now = max(self.t_now, t1)
        cut = self.t_now - self.keep_s
        self.beats = self.beats[self.beats[:, 0] >= cut]
        self.atrial = self.atrial[self.atrial >= cut]

    # ---- drawing
    def strip(self, seconds: float = 10.0, fs: float = 500.0, t_end: float | None = None,
              noise: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Twelve-lead ECG over the last `seconds` (or ending at t_end): returns (t, leads[n, 12]) in mV."""
        t_end = self.t_now if t_end is None else t_end
        n = int(round(seconds * fs))
        t = t_end - seconds + np.arange(n) / fs
        v = self._vector(t)
        x = project(v)
        if noise:
            rng = np.random.default_rng([self.seed, int(round(t_end * 1000.0))])
            x += self._noise(t, fs, rng)
        return t, x

    def _beats_in(self, t0: float, t1: float) -> np.ndarray:
        b = self.beats
        return b[(b[:, 0] > t0 - 1.5) & (b[:, 0] < t1)]

    def _p_shape(self, k: float) -> tuple[float, float, float, np.ndarray, np.ndarray]:
        """P duration (s), right- and left-atrial SDs (s) and vectors at serum K."""
        p = self.params
        ke = k_effects(k, p)
        dur = (p["p_dur_ms"] + ke["p_add_ms"]) / 1000.0
        sd_ra = p["p_ra_sd_ms"] / 1000.0
        sd_la = p["p_la_sd_ms"] / 1000.0
        half = 0.5 * p["p_split_deg"]
        vra = heart_vector(p["p_mv"], p["p_theta"] + half, p["p_ra_phi"]) * ke["p_gain"]
        vla = heart_vector(p["p_mv"] * p["p_la_ratio"], p["p_theta"] - half, p["p_la_phi"]) * ke["p_gain"]
        return dur, sd_ra, sd_la, vra, vla

    def _vector(self, t: np.ndarray) -> np.ndarray:
        p = self.params
        v = np.zeros((t.size, 3))
        t0, t1 = t[0], t[-1]
        beats = self._beats_in(t0, t1)

        def bump(center, sd, vec, sd_right=None):
            sr = sd if sd_right is None else sd_right
            lo, hi = center - 5.0 * sd, center + 5.0 * sr
            m = (t >= lo) & (t <= hi)
            if not m.any():
                return
            z = t[m] - center
            g = np.where(z < 0.0, np.exp(-0.5 * (z / sd) ** 2), np.exp(-0.5 * (z / sr) ** 2))
            v[m] += g[:, None] * vec[None, :]

        def plateau(a, b, vec):
            """Smooth step up at a and down at b (ST segment deviation); the 4 and 20 ms edge time constants
            only round the corners (structural)."""
            m = (t >= a - 0.02) & (t <= b + 0.05)
            if not m.any() or b <= a:
                return
            tt = t[m]
            s = 1.0 / (1.0 + np.exp(-(tt - a) / 0.004)) * 1.0 / (1.0 + np.exp((tt - b) / 0.02))
            v[m] += s[:, None] * vec[None, :]

        hv = lambda pre: heart_vector(p[pre + "_mv"], p[pre + "_theta"], p[pre + "_phi"])  # noqa: E731
        normal = [(p["q1_at"], p["q1_sd"], hv("q1")), (p["q2_at"], p["q2_sd"], hv("q2")),
                  (p["q3_at"], p["q3_sd"], hv("q3"))]
        wide = [(p["w1_at"], p["w1_sd"], hv("w1")), (p["w2_at"], p["w2_sd"], hv("w2")),
                (p["w3_at"], p["w3_sd"], hv("w3"))]
        t_dir = hv("t")
        wt_dir = hv("wt")
        for row in beats:
            t_q, _rr, origin, _pr, qrs_ms, qt_ms, k = row
            ke = k_effects(k, p)
            is_wide = int(origin) in WIDE_ORIGINS
            qrs = qrs_ms / 1000.0
            for at, sd, vec in (wide if is_wide else normal):
                bump(t_q + at * qrs, sd * qrs, vec)
            qt = qt_ms / 1000.0
            sd_r = p["t_desc_frac"] * qt
            sd_l = p["t_asc_ratio"] * sd_r * ke["t_asc"]
            t_peak = t_q + qt - 2.0 * sd_r
            tv = (wt_dir if is_wide else t_dir) * ke["t_gain"]
            bump(t_peak, sd_l, tv, sd_right=sd_r)
            u_amp = p["u_ratio"] * ke["u_gain"]
            if u_amp > 0.0:
                bump(t_q + qt + p["u_delay_ms"] / 1000.0, p["u_sd_ms"] / 1000.0, t_dir * u_amp,
                     sd_right=p["u_decay_sd_ms"] / 1000.0)
            if ke["st_mv"] != 0.0:
                plateau(t_q + qrs, t_peak, t_dir / np.linalg.norm(t_dir) * ke["st_mv"])
        # P waves
        a_ev = self.atrial[(self.atrial > t0 - 0.3) & (self.atrial < t1)]
        if a_ev.size:
            k_now = float(beats[-1, 6]) if len(beats) else p["k_ref"]
            dur, sd_ra, sd_la, vra, vla = self._p_shape(k_now)
            if np.any(vra) or np.any(vla):
                for ta in a_ev:
                    bump(ta + 2.0 * sd_ra, sd_ra, vra)
                    bump(ta + dur - 2.0 * sd_la, sd_la, vla)
        # AF: fibrillatory waves wherever the ventricular beats are AF-conducted, drawn from 1 s before the first
        # to 2 s after the last such beat
        af = beats[beats[:, 2].astype(int) == cv.ORIGIN_AF]
        if len(af):
            on = (t >= af[0, 0] - 1.0) & (t <= af[-1, 0] + 2.0)
            v[on] += self.f_waves(t)[on]
        return v

    def f_waves(self, t: np.ndarray) -> np.ndarray:
        """Fibrillatory-wave heart vector (n, 3) over the times t (s). Two orthogonal components (main and second);
        each is a sum of three sinusoids with random phases whose frequencies scatter around f_hz with relative SD
        f_jitter, scaled by 1/sqrt(3) so that its RMS is *_mv / sqrt(2) (as for one sinusoid of amplitude *_mv); the
        beating of the three sinusoids makes the f-wave amplitude and frequency wax and wane (structural). The draw
        is fixed for a strip (seeded by the recorder seed and the strip start)."""
        p = self.params
        rng = np.random.default_rng([self.seed, 7, int(round(t[0] * 10.0))])
        out = np.zeros((t.size, 3))
        for pre in ("f", "f2"):
            f = np.zeros(t.size)
            for _ in range(3):
                fj = p["f_hz"] * (1.0 + p["f_jitter"] * rng.standard_normal())
                f += np.sin(2.0 * math.pi * fj * t + rng.uniform(0.0, 2.0 * math.pi))
            out += (f * p[pre + "_mv"] / 3.0 ** 0.5)[:, None] * heart_vector(1.0, p[pre + "_theta"], p[pre + "_phi"])
        return out

    def _noise(self, t: np.ndarray, fs: float, rng: np.random.Generator) -> np.ndarray:
        p = self.params
        # baseline wander, different per lead: a respiratory and a faster component as recorded, each passed through
        # the electrocardiograph's zero-phase baseline filter (first-order high-pass run forward and backward), whose
        # gain at f is (f/fc)^2 / (1 + (f/fc)^2)
        def gain(f_hz: float) -> float:
            r2 = (f_hz / p["bw_hp_hz"]) ** 2
            return r2 / (1.0 + r2)

        a1 = p["bw_mv"] * gain(p["bw_hz"])
        a2 = p["bw_mv"] * p["drift_ratio"] * gain(p["drift_hz"])
        x = np.zeros((t.size, 12))
        for j in range(12):
            x[:, j] += (a1 * np.sin(2 * math.pi * p["bw_hz"] * t + rng.uniform(0, 6.3))
                        + a2 * np.sin(2 * math.pi * p["drift_hz"] * t + rng.uniform(0, 6.3)))
        e = rng.standard_normal((t.size, 12)) * p["emg_mv"]
        return x + e

    # ---- measurement
    def measure(self, seconds: float = 10.0, t_end: float | None = None) -> dict[str, float]:
        """What an electrocardiograph reports for the last `seconds`: rate, rhythm, intervals, axis."""
        t_end = self.t_now if t_end is None else t_end
        b = self.beats[(self.beats[:, 0] >= t_end - seconds) & (self.beats[:, 0] < t_end)]
        out: dict[str, float] = {}
        if len(b) < 2:
            return out
        rr = np.diff(b[:, 0])
        rr_mean = float(rr.mean())
        out["hr_bpm"] = 60.0 / rr_mean
        cond = b[b[:, 3] > 0.0]
        out["pr_ms"] = float(np.median(cond[:, 3]) * 1000.0) if len(cond) else float("nan")
        out["qrs_ms"] = float(np.median(b[:, 4]))
        qt = float(np.median(b[:, 5]))
        out["qt_ms"] = qt
        rr_s = float(np.median(rr))
        out["qtc_bazett_ms"] = qt / rr_s ** 0.5
        out["qtc_fridericia_ms"] = qt / rr_s ** (1.0 / 3.0)
        out["qrs_axis_deg"] = self.qrs_axis(t_end=t_end, seconds=seconds)
        origins = b[:, 2].astype(int)
        vals, counts = np.unique(origins, return_counts=True)
        out["origin"] = float(vals[np.argmax(counts)])
        return out

    def _middle_beat(self, t_end: float | None, seconds: float) -> np.ndarray | None:
        t_end = self.t_now if t_end is None else t_end
        b = self.beats[(self.beats[:, 0] >= t_end - seconds) & (self.beats[:, 0] < t_end)]
        return b[len(b) // 2] if len(b) else None

    def qrs_axis(self, t_end: float | None = None, seconds: float = 10.0, fs: float = 1000.0) -> float:
        """Frontal QRS axis (deg) from the net QRS areas in leads I and aVF of a noise-free beat."""
        row = self._middle_beat(t_end, seconds)
        if row is None:
            return float("nan")
        t_q, qrs = row[0], row[4] / 1000.0
        t = np.arange(t_q - 0.01, t_q + qrs + 0.01, 1.0 / fs)
        x = project(self._vector(t))
        m = (t >= t_q) & (t <= t_q + qrs)
        return frontal_axis(np.trapezoid(x[m, LEAD_INDEX["I"]], t[m]), np.trapezoid(x[m, LEAD_INDEX["aVF"]], t[m]))

    def beat_signals(self, t_end: float | None = None, seconds: float = 10.0, fs: float = 2000.0,
                     transform: np.ndarray | None = None, after_ms: float = 10.0) -> dict | None:
        """Noise-free signals of the middle beat of the last `seconds`, as `morphology` measures them: times t (s),
        the twelve leads x (mV, against the PR-segment level 20 ms before QRS onset), the reconstructed VCG xyz
        (inverse Dower, or `transform`), the wave windows w_p, w_q, w_t (boolean masks: P from the atrial event to
        the end of P, QRS from onset to offset, ST-T from QRS offset to the end of T) and the beat's t_q, qrs, qt,
        ta and p_dur (s). The signals run to `after_ms` past the end of T."""
        row = self._middle_beat(t_end, seconds)
        if row is None:
            return None
        t_q, _rr, _origin, pr, qrs_ms, qt_ms, k = row
        qrs, qt = qrs_ms / 1000.0, qt_ms / 1000.0
        has_p = pr > 0.0
        ta = t_q - pr if has_p else t_q
        p_dur = self._p_shape(k)[0] if has_p else 0.0
        t0 = min(ta, t_q - 0.03) - 0.01
        t = np.arange(t0, t_q + qt + after_ms / 1000.0, 1.0 / fs)
        x = project(self._vector(t))
        x = x - x[np.argmin(np.abs(t - (t_q - 0.02)))]
        return {"t": t, "x": x, "xyz": vcg_from_leads(x, transform), "w_p": (t >= ta) & (t <= ta + p_dur),
                "w_q": (t >= t_q) & (t <= t_q + qrs), "w_t": (t > t_q + qrs) & (t <= t_q + qt),
                "t_q": t_q, "qrs": qrs, "qt": qt, "ta": ta, "p_dur": p_dur}

    def morphology(self, t_end: float | None = None, seconds: float = 10.0, fs: float = 2000.0,
                   transform: np.ndarray | None = None) -> dict[str, float]:
        """Morphology of the middle beat of the last `seconds`, noise-free, measured like an electrocardiograph
        (amplitudes against the PR-segment level 20 ms before QRS onset; absent waves count as 0):
        * per lead L: p_pos_L / p_neg_L (P wave), q_L, r_L, s_L (Q before and S after the tallest R), t_pos_L /
          t_neg_L (ST-T), in mV; notch_L, the QRS notching (half the QRS path length beyond the clean path
          onset -> Q -> R -> S -> offset; 0 for a complex without notches or extra waves), in mV;
        * ptf_v1: P-terminal force in V1, depth (mV) times duration (ms) of the negative phase that ends the P wave
          (from its last downward zero crossing to the end of P; 0 if V1 ends the P wave positive), mV*ms;
        * axis_p / axis_qrs / axis_t: frontal axes from net areas in leads I and aVF (deg);
        * VCG by the inverse Dower transform (or `transform`, a 3 x 8 matrix over I, II, V1..V6): vcg_p_max,
          vcg_qrs_max, vcg_j (at QRS offset), vcg_t_max (mV); vcg_p_x_max, vcg_p_y_max, vcg_p_z_min, vcg_p_z_max
          (extremes of the X, Y and Z leads during P, mV); vcg_qrs_area / vcg_t_area (magnitudes of the QRS and
          ST-T area vectors) and vcg_vg (ventricular gradient, their vector sum), mV*ms; vcg_p_axis / vcg_qrs_axis
          / vcg_t_axis (frontal, atan2(Y, X) of net areas, deg), the same with suffix _h (horizontal plane,
          atan2(-Z, X): + = anterior) and _s (sagittal plane, atan2(Y, -Z)); vcg_qrs_t_angle (spatial angle
          between the QRS and ST-T area vectors, deg)."""
        sig = self.beat_signals(t_end, seconds, fs, transform)
        if sig is None:
            return {}
        t, x, xyz, w_p, w_q, w_t = sig["t"], sig["x"], sig["xyz"], sig["w_p"], sig["w_q"], sig["w_t"]
        t_q, qrs, p_dur = sig["t_q"], sig["qrs"], sig["p_dur"]
        out: dict[str, float] = {}
        for j, name in enumerate(LEADS):
            y = x[:, j]
            yp = y[w_p] if w_p.any() else np.zeros(1)
            out[f"p_pos_{name}"] = max(0.0, float(yp.max()))
            out[f"p_neg_{name}"] = max(0.0, float(-yp.min()))
            yq = y[w_q]
            i_r = int(np.argmax(yq))
            r = max(0.0, float(yq[i_r]))
            if r > 0.0:
                q = max(0.0, float(-yq[:i_r + 1].min()))
                s = max(0.0, float(-yq[i_r:].min()))
            else:                           # QS complex: one negative wave
                q, s = max(0.0, float(-yq.min())), 0.0
            out[f"q_{name}"], out[f"r_{name}"], out[f"s_{name}"] = q, r, s
            lo1, lo2 = float(yq[:i_r + 1].min()), float(yq[i_r:].min())
            clean = (yq[0] - lo1) + (yq[i_r] - lo1) + (yq[i_r] - lo2) + (yq[-1] - lo2)
            out[f"notch_{name}"] = max(0.0, 0.5 * (float(np.abs(np.diff(yq)).sum()) - clean))
            yt = y[w_t]
            out[f"t_pos_{name}"] = max(0.0, float(yt.max()))
            out[f"t_neg_{name}"] = max(0.0, float(-yt.min()))

        def area(m: np.ndarray, j: int | None = None, vcg: bool = False) -> np.ndarray | float:
            if vcg:
                return np.trapezoid(xyz[m], t[m], axis=0) * 1000.0          # mV*ms
            return float(np.trapezoid(x[m, j], t[m])) * 1000.0

        def axes(name: str, a: np.ndarray) -> None:
            out[f"vcg_{name}_axis"] = math.degrees(math.atan2(a[1], a[0]))
            out[f"vcg_{name}_axis_h"] = math.degrees(math.atan2(-a[2], a[0]))
            out[f"vcg_{name}_axis_s"] = math.degrees(math.atan2(a[1], -a[2]))

        i_i, i_f = LEAD_INDEX["I"], LEAD_INDEX["aVF"]
        out["axis_qrs"] = frontal_axis(area(w_q, i_i), area(w_q, i_f))
        out["axis_t"] = frontal_axis(area(w_t, i_i), area(w_t, i_f))
        mag = np.linalg.norm(xyz, axis=1)
        a_q, a_t = area(w_q, vcg=True), area(w_t, vcg=True)
        out["vcg_qrs_max"] = float(mag[w_q].max())
        out["vcg_t_max"] = float(mag[w_t].max())
        out["vcg_j"] = float(mag[np.argmin(np.abs(t - (t_q + qrs)))])
        out["vcg_qrs_area"] = float(np.linalg.norm(a_q))
        out["vcg_t_area"] = float(np.linalg.norm(a_t))
        out["vcg_vg"] = float(np.linalg.norm(area(w_q | w_t, vcg=True)))
        axes("qrs", a_q)
        axes("t", a_t)
        cosang = float(a_q @ a_t / max(np.linalg.norm(a_q) * np.linalg.norm(a_t), 1e-12))
        out["vcg_qrs_t_angle"] = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
        if w_p.any() and p_dur > 0.0:
            a_p = area(w_p, vcg=True)
            out["axis_p"] = frontal_axis(area(w_p, i_i), area(w_p, i_f))
            out["vcg_p_max"] = float(mag[w_p].max())
            axes("p", a_p)
            pxyz = xyz[w_p]
            out["vcg_p_x_max"], out["vcg_p_y_max"] = float(pxyz[:, 0].max()), float(pxyz[:, 1].max())
            out["vcg_p_z_min"], out["vcg_p_z_max"] = float(pxyz[:, 2].min()), float(pxyz[:, 2].max())
            v1, tp = x[w_p, LEAD_INDEX["V1"]], t[w_p]
            down = np.nonzero((v1[:-1] >= 0.0) & (v1[1:] < 0.0))[0]
            if v1[-1] < 0.0:
                i0 = int(down[-1]) + 1 if down.size else 0
                out["ptf_v1"] = float(-v1[i0:].min()) * (tp[-1] - tp[i0]) * 1000.0
            else:
                out["ptf_v1"] = 0.0
        return out


# ------------------------------------------------------------------------------------------------
# slow-layer module for physio.patient.Patient
# ------------------------------------------------------------------------------------------------
from .patient import Module  # noqa: E402  (patient.py does not import this module)


class Electro(Module):
    """Feeds an EcgRecorder from the patient's beats, P waves and serum potassium (from the fluid layer
    when present, else the reference value), and exposes what an electrocardiograph would report."""
    name = "ecg"

    def __init__(self, overrides: dict[str, float] | None = None):
        super().__init__()
        self.p = ecg_params(**(overrides or {}))

    def recorder(self, pt) -> EcgRecorder:
        rec = EcgRecorder(params=self.p, sex=pt.spec.sex, seed=pt.seed)
        if "rec" in self.s:
            rec.set_state(self.s["rec"])
        return rec

    def _k(self, pt) -> float:
        for m in pt.modules:
            if m.name == "fluid_renal":
                return float(m.outputs(pt)["serum_k_mmol"])
        return self.p["k_ref"]

    def init(self, pt) -> None:
        self.s = {"rec": EcgRecorder(params=self.p, sex=pt.spec.sex, seed=pt.seed).state(), "k": self._k(pt)}

    def step(self, pt, dt: float, o: dict[str, float]) -> None:
        lo = pt.last_obs
        if "_beats" not in lo:
            return
        rec = self.recorder(pt)
        k = self._k(pt)
        rec.add_arrays(lo["_beats"], lo.get("_atrial"), float(lo.get("_t1", pt.t + dt)), k)
        self.s = {"rec": rec.state(), "k": k}

    def outputs(self, pt) -> dict[str, float]:
        m = self.recorder(pt).measure()
        return {"ecg_" + k: v for k, v in m.items()}
