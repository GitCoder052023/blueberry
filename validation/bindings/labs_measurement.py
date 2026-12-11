"""Bindings for laboratory measurement targets (labs_measurement.*). Bedside-measurement targets (cuff blood
pressure, temperature) are bound in bedside.py."""
from __future__ import annotations

from ..registry import bind, bind_values

bind_values({
    "labs_measurement.biological_variation.sodium_cvi": ("labs.bv_cvi", "na"),
    "labs_measurement.biological_variation.potassium_cvi": ("labs.bv_cvi", "k"),
    "labs_measurement.biological_variation.creatinine_cvi": ("labs.bv_cvi", "creatinine"),
    "labs_measurement.biological_variation.glucose_cvi": ("labs.bv_cvi", "glucose"),
    "labs_measurement.biological_variation.haemoglobin_cvi": ("labs.bv_cvi", "hb"),
    "labs_measurement.analytical.hs_ctni_cv_at_url": ("labs.tni_imprecision_at_url", "cv_pct"),
    "labs_measurement.turnaround.troponin_ed": ("labs.ed_orders", "tat_median_min"),
}, note="measurement layer, study-design protocol", same_source=True)

bind_values({
    "labs_measurement.preanalytical.haemolysis_rate_ed": ("labs.ed_orders", "haemolysed_fenn_pct"),
}, note="share of ED samples with free haemoglobin at or above Fenn's 1.25 g/L cut-off; the free-haemoglobin "
        "distribution is fitted to DiToro 2022, not to Fenn")


@bind("labs_measurement.biological_variation.hs_troponin_cvi",
      note="hourly samples over 4 h vs weekly samples over 10 weeks, within-subject CV", same_source=True)
def _(ctx, t):
    r = ctx.get("labs.tni_short_long")
    ok = r["short"] < r["long"] and r["long"] >= 2.0 * r["short"]
    return ok, f"short-term CV {r['short']:.1f}%, long-term CV {r['long']:.1f}% (cited 4.3% and 15.1%)"
