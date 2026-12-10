"""Laboratory measurement protocols (labs_measurement.* targets). These exercise the laboratory layer
(physio/labs.py) the way the cited studies measured real laboratories."""
from __future__ import annotations

import numpy as np

from physio.labs import ANALYTES, LabService, lab_params

from ..registry import experiment

DAY = 86400.0
FENN_CUTOFF_GL = 1.25          # Fenn 2026 counted a sample as haemolysed from an Alinity H-index of 1.25 g/L


@experiment("labs.bv_cvi")
def biological_variation(ctx, n_subjects: int = 400, n_samples: int = 10, interval_days: float = 7.0) -> dict:
    """Biological-variation study design (weekly samples over ten weeks per subject): within-subject CV of the
    biological values, before analytical error, pooled as the root mean square over subjects (%)."""
    true = {"na": 140.0, "k": 4.2, "creatinine": 1.0, "glucose": 90.0, "hb": 14.5, "hs_tni": 5.0}
    out = {}
    for key in ANALYTES:
        var = []
        for i in range(n_subjects):
            lab = LabService(seed=1000 * ctx.seed + i)
            vals = []
            for j in range(n_samples):
                lab.advance_to(j * interval_days * DAY)
                vals.append(np.log(lab.biological_value(key, true[key])))
            var.append(np.var(vals, ddof=1))
        out[key] = 100.0 * float(np.sqrt(np.mean(var)))
    return out


@experiment("labs.tni_short_long")
def troponin_short_vs_long(ctx, n_subjects: int = 400) -> dict:
    """hs-cTnI within-subject CV over hours (hourly samples for 4 h) and over weeks (weekly for 10 weeks)."""
    res = {}
    for name, n, step in (("short", 5, 3600.0), ("long", 10, 7 * DAY)):
        var = []
        for i in range(n_subjects):
            lab = LabService(seed=2000 * ctx.seed + i)
            vals = []
            for j in range(n):
                lab.advance_to(j * step)
                vals.append(np.log(lab.biological_value("hs_tni", 5.0)))
            var.append(np.var(vals, ddof=1))
        res[name] = 100.0 * float(np.sqrt(np.mean(var)))
    return res


@experiment("labs.tni_imprecision_at_url")
def troponin_imprecision(ctx, n: int = 400) -> dict:
    """Replicate measurements of one sample at the 99th-percentile upper reference limit: analytical CV (%)."""
    lab = LabService(seed=ctx.seed)
    url = lab_params()["tni_p99"]
    rng = np.random.default_rng(ctx.seed + 5)
    vals = url + lab.analytical_sd(ANALYTES["hs_tni"], url) * rng.standard_normal(n)
    return {"cv_pct": 100.0 * float(vals.std(ddof=1) / vals.mean()), "url_ng_l": url}


@experiment("labs.ed_orders")
def ed_orders(ctx, n: int = 4000) -> dict:
    """Many emergency-department troponin orders: share of haemolysed samples (at Fenn's cut-off and at the
    0.5 g/L comment threshold) and order-to-result turnaround."""
    lab = LabService(seed=ctx.seed, setting="ed")
    for i in range(n):
        lab.order(i * 600.0, {"hs_tni": 5.0})
    done = lab.collect(float("inf"))
    tat = np.array([(r["t_release"] - r["t_sample"]) / 60.0 for r in done])
    fhb = np.array([r["free_hb_gl"] for r in done])
    return {"haemolysed_fenn_pct": 100.0 * float(np.mean(fhb >= FENN_CUTOFF_GL)),
            "flagged_pct": 100.0 * float(np.mean([r["haemolysed"] for r in done])),
            "tat_median_min": float(np.median(tat)), "tat_q1_min": float(np.percentile(tat, 25)),
            "tat_q3_min": float(np.percentile(tat, 75))}


@experiment("labs.ward_orders")
def ward_orders(ctx, n: int = 4000) -> dict:
    """Many ward potassium orders: haemolysis comments and withheld potassium (%), and turnaround (min)."""
    lab = LabService(seed=ctx.seed, setting="ward")
    for i in range(n):
        lab.order(i * 600.0, {"k": 4.2, "hb": 13.0})
    done = lab.collect(float("inf"))
    chem = [r for r in done if r["group"] == "chem"]
    return {"flagged_pct": 100.0 * float(np.mean([r["haemolysed"] for r in chem])),
            "k_withheld_pct": 100.0 * float(np.mean([r["results"]["k"] is None for r in chem])),
            "chem_tat_median_min": float(np.median([(r["t_release"] - r["t_sample"]) / 60.0 for r in chem])),
            "haem_tat_median_min": float(np.median([(r["t_release"] - r["t_sample"]) / 60.0
                                                    for r in done if r["group"] == "haem"]))}
