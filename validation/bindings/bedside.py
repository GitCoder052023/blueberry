"""Bindings for bedside-measurement targets (labs_measurement.nibp.*, .temperature.*)."""
from __future__ import annotations

from ..registry import bind, bind_values

bind_values({
    "labs_measurement.nibp.validation_mean_error": ("labs.nibp_validation", "mean_error"),
    "labs_measurement.nibp.validation_sd": ("labs.nibp_validation", "sd_error"),
}, note="ISO 81060-2-style validation protocol: device minus a simultaneous auscultatory reference")


@bind("labs_measurement.nibp.hypotension_overreads_systolic",
      note="mean cuff minus intra-arterial systolic below vs above 111 mmHg")
def _(ctx, t):
    r = ctx.get("labs.nibp_vs_line")
    ok = r["err_below_111"] > 0.0 > r["err_above_111"]
    return ok, f"cuff - arterial systolic: {r['err_below_111']:+.1f} mmHg below 111, {r['err_above_111']:+.1f} above"


@bind("labs_measurement.temperature.peripheral_vs_core",
      note="the band is a pair of 95% limits of agreement: 93-97% of simulated single readings must fall inside it",
      same_source=True)
def _(ctx, t):
    r = ctx.get("labs.temperature_agreement")
    lo, hi = t.band
    inside = float(((r["diffs"] >= lo) & (r["diffs"] <= hi)).mean())
    return 0.93 <= inside <= 0.97, (f"{100 * inside:.1f}% of readings within [{lo}, {hi}] C; "
                                     f"simulated limits {r['loa_low']:+.2f} to {r['loa_high']:+.2f} C")
