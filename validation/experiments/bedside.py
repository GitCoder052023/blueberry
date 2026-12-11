"""Bedside-measurement protocols (labs_measurement.nibp.*, .temperature.* targets). They exercise physio/bedside.py
the way the cited studies validated real devices."""
from __future__ import annotations

import numpy as np

from physio.bedside import auscultatory_systolic, bedside_params, cuff_offset, cuff_systolic, peripheral_temperature

from ..registry import experiment


@experiment("labs.nibp_validation")
def nibp_validation(ctx, n_subjects: int = 85, n_pairs: int = 3) -> dict:
    """ISO 81060-2-style validation: reference systolic spread over the required ranges (at least 5% at or
    below 100 mmHg, 5% at or above 160, 20% at or above 140), each subject with their own cuff offset.
    mean_error / sd_error: device minus a simultaneous auscultatory reference (as in device validation)."""
    rng = np.random.default_rng(ctx.seed + 11)
    p = bedside_params()
    sbp = np.concatenate([rng.uniform(85, 100, int(0.08 * n_subjects)), rng.uniform(160, 185, int(0.08 * n_subjects)),
                          rng.uniform(140, 160, int(0.16 * n_subjects))])
    sbp = np.concatenate([sbp, rng.uniform(100, 140, n_subjects - sbp.size)])
    vs_ref = []
    for s in sbp:
        off = cuff_offset(rng, p)
        for _ in range(n_pairs):
            vs_ref.append(cuff_systolic(s, rng, p, off) - auscultatory_systolic(s, rng, p, off))
    vs_ref = np.array(vs_ref)
    return {"mean_error": float(vs_ref.mean()), "sd_error": float(vs_ref.std(ddof=1))}


@experiment("labs.nibp_vs_line")
def nibp_vs_line(ctx, n_patients: int = 5000) -> dict:
    """Cuff vs arterial line in a large perioperative/ICU-like cohort (as in wax2011 and lehman2013): one reading
    per patient, invasive systolic spread over 60-200 mmHg. Errors are device minus intra-arterial systolic."""
    rng = np.random.default_rng(ctx.seed + 12)
    p = bedside_params()
    line = rng.uniform(60.0, 200.0, n_patients)
    err = np.array([cuff_systolic(s, rng, p, cuff_offset(rng, p)) - s for s in line])
    return {"err_below_111": float(err[line < 111].mean()), "err_above_111": float(err[line > 111].mean()),
            "sd": float(err.std(ddof=1)), "slope": float(np.polyfit(line, err, 1)[0])}


@experiment("labs.temperature_agreement")
def temperature_agreement(ctx, n: int = 4000) -> dict:
    rng = np.random.default_rng(ctx.seed + 13)
    core = rng.normal(37.2, 0.6, n)
    d = np.array([peripheral_temperature(c, rng) - c for c in core])
    return {"loa_low": float(d.mean() - 1.96 * d.std(ddof=1)), "loa_high": float(d.mean() + 1.96 * d.std(ddof=1)),
            "diffs": d}
