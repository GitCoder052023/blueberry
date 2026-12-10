"""Laboratory results as the clinician receives them.

A reported laboratory result = true value x biological variation, plus in-vitro haemolysis bias (potassium),
plus analytical error, rounded to the reporting resolution and released after a turnaround time.

* True value: from the model layers (electrolytes and creatinine from the fluid/renal layer, haemoglobin,
  troponin, glucose...). The caller passes it in, read at the moment the blood is drawn.
* Biological within-subject variation (CVI): the part of real day-to-day variation that the model does not
  generate itself. One log-scale Ornstein-Uhlenbeck process per analyte whose stationary SD is the published
  CVI. Troponin adds a fast component, because its within-subject CV is far smaller within a day (4.3%) than
  over weeks (15.1%). The two correlation times are calibrated together so that the published sampling designs
  (hourly for 4 h, weekly for 10 weeks) reproduce both values; no study samples daily, so other pairs fit too.
  Known limits: the variation is applied to reported values only (the simulated physiology does not see it),
  and there is no circadian rhythm (serum potassium has one).
* Pre-analytical: every venous sample carries some free haemoglobin, drawn from a lognormal distribution per
  setting (ward: fitted to inpatient-unit haemolysis rates; ED: fitted to ED haemolysis-index exceedances).
  Free haemoglobin raises measured potassium. The laboratory comments on samples at or above 0.5 g/L,
  withholds potassium above the setting's limit, and withholds every result at 10 g/L or more.
* Analytical: Gaussian imprecision with each assay's routine (between-day) CV, which is larger than the
  manufacturer's claim. hs-troponin I follows a precision profile through two published points (constant SD
  near the detection limit, near-constant CV higher up). Troponin below the limit of detection is reported as
  "<LoD" (value None).
* Turnaround: lognormal time from order to release, per test group (chemistry, haematology, troponin) and
  setting. Each test group of an order is released on its own. This layer draws the sample at the order time;
  the wait for the draw is folded into the turnaround. Known limit: the ward uses multi-hospital emergency stat
  turnaround data (no ward-specific source yet); routine morning rounds belong to the order layer.

Bedside measurements (cuff blood pressure, thermometers, oximetry) live in physio/bedside.py.

Randomness: one seeded numpy Generator per LabService; its state is part of `state()` so snapshots replay
exactly.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

_CAL_TAU = ("calibrated: set together with {other} so that hourly samples over 4 h and weekly samples over 10 "
            "weeks reproduce the Diaz-Garzon 2021 within-day (4.3%) and long-term (15.1%) hs-cTnI CVIs "
            "(labs.tni_short_long gives 4.25% and 15.06%); no study samples daily, so pairs from 1.5-3 d with "
            "3-1.5 h fit as well")

# name: (value, provenance, note). "pending:<what>" marks values awaiting sourcing; none may remain when the
# layer is committed.
LAB_DEFAULTS: dict[str, tuple[float, str, str]] = {
    # within-subject biological variation, % (stationary SD of the log-scale process x 100)
    "cvi_na": (0.5, "jonker2022", "serum sodium (meta-analysis, Table 2)"),
    "cvi_k": (4.1, "jonker2022", "serum potassium"),
    "cvi_cr": (4.5, "jonker2022", "serum creatinine"),
    "cvi_glu": (5.0, "ricos2020", "fasting plasma glucose"),
    "cvi_hb": (2.71, "coskun2019", "blood haemoglobin"),
    "cvi_tni_short": (4.3, "diazgarzon2021", "hs-cTnI within a day (samples hours apart), healthy adults"),
    "cvi_tni_long": (15.1, "diazgarzon2021", "hs-cTnI over weeks to months, healthy adults"),
    "bv_tau_days": (2.0, _CAL_TAU.format(other="tni_fast_tau_h"),
                    "correlation time of the day-to-day process (every analyte, and troponin's slow part)"),
    "tni_fast_tau_h": (2.5, _CAL_TAU.format(other="bv_tau_days"), "correlation time of troponin's fast part"),
    # analytical imprecision, % CV: routine between-day performance (internal QC), not the manufacturer claim
    "cva_na": (1.6, "keles2022", "cobas c702, one quarter of QC, mean of the two levels (1.65, 1.55)"),
    "cva_k": (1.8, "keles2022", "mean of 1.73 and 1.86"),
    "cva_cr": (3.4, "keles2022", "mean of 3.87 and 2.86"),
    "cva_glu": (2.4, "keles2022", "mean of 2.41 and 2.37"),
    "cva_hb": (1.3, "cicak2022", "Advia 2120i, between-run over 20 days at the normal control (111 g/L)"),
    # hs-cTnI (Abbott ARCHITECT, outside-US claims): precision profile through two points, and detection limit
    "tni_p99": (26.2, "ifcc_ccb_2025", "99th-percentile upper reference limit, overall, ng/L"),
    "cva_tni_p99": (4.0, "ifcc_ccb_2025", "% CV at the 99th percentile"),
    "tni_c10": (4.7, "ifcc_ccb_2025", "concentration with a 10% CV, ng/L"),
    "lod_tni": (1.9, "ifcc_ccb_2025", "limit of detection, ng/L (upper end of the claimed 1.1-1.9)"),
    # pre-analytical: free haemoglobin of a venous sample (g/L), lognormal, per setting
    "fhb_ward_median_gl": (0.039, "natali2018",
                           "fitted to 3.55% of inpatient samples >= 0.5 g/L (mean of 4 rates) with 30.5% of "
                           "those > 1 g/L (own arithmetic)"),
    "fhb_ward_sd_ln": (1.41, "natali2018", "log-SD of the same fit"),
    "fhb_ed_median_gl": (0.143, "ditoro2022", "fitted to ED exceedances: 41% above 0.2 g/L, 2% above 3 g/L"),
    "fhb_ed_sd_ln": (1.48, "ditoro2022", "log-SD of the same fit"),
    "haem_k_per_gl": (0.46, "mansour2009", "potassium rise per g/L free haemoglobin, mmol/L (midpoint of 0.40, 0.51)"),
    "haem_comment_gl": (0.5, "natali2018", "free haemoglobin at which a sample is reported as haemolysed"),
    "haem_k_limit_ward_gl": (1.0, "ditoro2022", "potassium withheld above this (inpatients; H-index 100)"),
    "haem_k_limit_ed_gl": (3.0, "ditoro2022", "potassium withheld above this (ED; H-index 300)"),
    "haem_all_limit_gl": (10.0, "lippi2018", "every result withheld at or above this"),
    # turnaround, order to result, minutes
    "tat_tni_ed_median": (107.0, "hwang2010", "ED troponin"),
    "tat_tni_ed_q1": (73.0, "hwang2010", ""),
    "tat_tni_ed_q3": (148.0, "hwang2010", ""),
    "tat_tni_median": (57.8, "novis2004", "troponin, median institution"),
    "tat_tni_p90": (93.0, "novis2004", "troponin, 90th percentile at the median institution"),
    "tat_chem_p90": (69.0, "steindel2001", "stat potassium, 90th percentile at the median laboratory"),
    "tat_haem_p90": (55.0, "steindel2001", "stat haemoglobin, 90th percentile at the median laboratory"),
}

_Z90 = 1.2815516           # standard normal 90th percentile
_IQR_Z = 1.3489795         # width of the standard normal interquartile range


@dataclass(frozen=True)
class Analyte:
    key: str
    name: str
    units: str
    cvi_param: str
    cva_param: str
    resolution: float
    group: str                        # turnaround group: "chem", "haem" or "tni"
    lod_param: str | None = None
    k_sensitive: bool = False         # raised by in-vitro haemolysis


ANALYTES = {
    a.key: a for a in (
        Analyte("na", "Sodium", "mmol/L", "cvi_na", "cva_na", 1.0, "chem"),
        Analyte("k", "Potassium", "mmol/L", "cvi_k", "cva_k", 0.1, "chem", k_sensitive=True),
        Analyte("creatinine", "Creatinine", "mg/dL", "cvi_cr", "cva_cr", 0.01, "chem"),
        Analyte("glucose", "Glucose", "mg/dL", "cvi_glu", "cva_glu", 1.0, "chem"),
        Analyte("hb", "Haemoglobin", "g/dL", "cvi_hb", "cva_hb", 0.1, "haem"),
        Analyte("hs_tni", "hs-Troponin I", "ng/L", "cvi_tni_long", "cva_tni_p99", 1.0, "tni", lod_param="lod_tni"),
    )
}
GROUPS = ("chem", "haem", "tni")


def lab_params(**overrides: float) -> dict[str, float]:
    p = {k: v[0] for k, v in LAB_DEFAULTS.items()}
    for k, v in overrides.items():
        if k not in p:
            raise KeyError(f"unknown lab parameter {k!r}")
        p[k] = float(v)
    return p


def tni_profile(p: dict[str, float]) -> tuple[float, float]:
    """hs-cTnI precision profile SD(c)^2 = (a c)^2 + s0^2 through (99th percentile, its CV) and (the 10%-CV
    concentration, 10%). Returns (a^2, s0^2)."""
    c1, cv1 = p["tni_p99"], p["cva_tni_p99"] / 100.0
    c2, cv2 = p["tni_c10"], 0.10
    a2 = ((cv1 * c1) ** 2 - (cv2 * c2) ** 2) / (c1 ** 2 - c2 ** 2)
    return a2, max((cv2 * c2) ** 2 - a2 * c2 ** 2, 0.0)


def _ou_step(x: float, dt: float, tau: float, sd: float, z: float) -> float:
    """Exact update of a zero-mean Ornstein-Uhlenbeck process with stationary SD `sd`."""
    a = math.exp(-dt / tau)
    return a * x + sd * math.sqrt(1.0 - a * a) * z


def _round_to(v: float, res: float) -> float:
    return round(round(v / res) * res, max(0, -math.floor(math.log10(res))))


class LabService:
    """Samples, analyses and releases laboratory results. Times are in seconds of world time."""

    def __init__(self, seed: int = 0, params: dict[str, float] | None = None, setting: str = "ward"):
        if setting not in ("ward", "ed"):
            raise ValueError(f"unknown setting {setting!r}")
        self.p = params or lab_params()
        self.setting = setting
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 31]))
        self.t = 0.0
        self.bv = {k: 0.0 for k in ANALYTES}       # log-scale biological deviation per analyte
        self.bv_fast_tni = 0.0
        self.pending: list[dict] = []
        self.n_orders = 0
        self._init_stationary()

    def _init_stationary(self) -> None:
        for k, a in ANALYTES.items():
            self.bv[k] = self._slow_sd(a) * float(self.rng.standard_normal())
        self.bv_fast_tni = self._tni_fast_sd() * float(self.rng.standard_normal())

    # -- variance split for troponin: the within-day CVI is the fast component; the long-term CVI is fast and
    #    slow together
    def _tni_fast_sd(self) -> float:
        return self.p["cvi_tni_short"] / 100.0

    def _slow_sd(self, a: Analyte) -> float:
        cvi = self.p[a.cvi_param] / 100.0
        if a.key == "hs_tni":
            return math.sqrt(max(cvi ** 2 - self._tni_fast_sd() ** 2, 0.0))
        return cvi

    def analytical_sd(self, a: Analyte, value: float) -> float:
        """SD of the analytical error at this concentration (same units as the result)."""
        if a.key == "hs_tni":
            a2, s02 = tni_profile(self.p)
            return math.sqrt(a2 * value * value + s02)
        return self.p[a.cva_param] / 100.0 * abs(value)

    # -- state for snapshots
    def state(self) -> dict:
        return {"t": self.t, "bv": dict(self.bv), "bv_fast_tni": self.bv_fast_tni,
                "pending": copy.deepcopy(self.pending), "n_orders": self.n_orders,
                "rng": copy.deepcopy(self.rng.bit_generator.state)}

    def set_state(self, s: dict) -> None:
        self.t = s["t"]
        self.bv = dict(s["bv"])
        self.bv_fast_tni = s["bv_fast_tni"]
        self.pending = copy.deepcopy(s["pending"])
        self.n_orders = s["n_orders"]
        self.rng.bit_generator.state = copy.deepcopy(s["rng"])

    # -- time
    def advance_to(self, t: float) -> None:
        dt = t - self.t
        if dt <= 0.0:
            return
        tau = self.p["bv_tau_days"] * 86400.0
        for k, a in ANALYTES.items():
            self.bv[k] = _ou_step(self.bv[k], dt, tau, self._slow_sd(a), float(self.rng.standard_normal()))
        self.bv_fast_tni = _ou_step(self.bv_fast_tni, dt, self.p["tni_fast_tau_h"] * 3600.0, self._tni_fast_sd(),
                                    float(self.rng.standard_normal()))
        self.t = t

    def biological_value(self, key: str, true_value: float) -> float:
        """True value with the patient's current biological deviation (before any sampling error)."""
        dev = self.bv[key] + (self.bv_fast_tni if key == "hs_tni" else 0.0)
        return true_value * math.exp(dev)

    # -- orders
    def turnaround_median_sigma(self, group: str) -> tuple[float, float]:
        """(median in minutes, log-SD) of the order-to-result time of a test group in this setting. Only the 90th
        percentile is published for stat chemistry and haematology; they take the troponin spread (same CAP
        Q-Probes programme)."""
        p = self.p
        if group == "tni" and self.setting == "ed":
            return p["tat_tni_ed_median"], (math.log(p["tat_tni_ed_q3"]) - math.log(p["tat_tni_ed_q1"])) / _IQR_Z
        sigma = math.log(p["tat_tni_p90"] / p["tat_tni_median"]) / _Z90
        if group == "tni":
            return p["tat_tni_median"], sigma
        return p[f"tat_{group}_p90"] / math.exp(_Z90 * sigma), sigma

    def order(self, t: float, true_values: dict[str, float]) -> int:
        """Draw one venous sample now for the analytes in `true_values` ({key: true value}); returns the order id.
        Each test group's results appear in `collect` once its turnaround has elapsed."""
        self.advance_to(t)
        p = self.p
        ed = self.setting == "ed"
        med, sd_ln = (p["fhb_ed_median_gl"], p["fhb_ed_sd_ln"]) if ed else (p["fhb_ward_median_gl"], p["fhb_ward_sd_ln"])
        free_hb = med * math.exp(sd_ln * float(self.rng.standard_normal()))
        haemolysed = free_hb >= p["haem_comment_gl"]
        k_limit = p["haem_k_limit_ed_gl"] if ed else p["haem_k_limit_ward_gl"]
        self.n_orders += 1
        oid = self.n_orders
        by_group: dict[str, tuple[dict, dict]] = {}
        for key, true_v in true_values.items():
            a = ANALYTES[key]
            v = self.biological_value(key, true_v)
            if a.k_sensitive:
                v += p["haem_k_per_gl"] * free_hb
            v += self.analytical_sd(a, v) * float(self.rng.standard_normal())
            res, com = by_group.setdefault(a.group, ({}, {}))
            if free_hb >= p["haem_all_limit_gl"]:
                res[key], com[key] = None, "grossly haemolysed sample: not reported, please repeat"
            elif a.k_sensitive and free_hb >= k_limit:
                res[key], com[key] = None, "haemolysed sample: potassium not reported, please repeat"
            elif a.lod_param and v < p[a.lod_param]:
                res[key], com[key] = None, f"<{p[a.lod_param]:g}"
            else:
                res[key] = _round_to(v, a.resolution)
                if a.k_sensitive and haemolysed:
                    com[key] = "haemolysed sample: potassium may be falsely raised"
        for group in GROUPS:
            if group not in by_group:
                continue
            res, com = by_group[group]
            tmed, sigma = self.turnaround_median_sigma(group)
            release = t + 60.0 * tmed * math.exp(sigma * float(self.rng.standard_normal()))
            self.pending.append({"id": oid, "group": group, "t_sample": t, "t_release": release, "results": res,
                                 "comments": com, "haemolysed": haemolysed, "free_hb_gl": free_hb})
        return oid

    def collect(self, t: float) -> list[dict]:
        """Results released by time t (removed from the queue), in release order."""
        ready = sorted((r for r in self.pending if r["t_release"] <= t), key=lambda r: r["t_release"])
        self.pending = [r for r in self.pending if r["t_release"] > t]
        return ready
