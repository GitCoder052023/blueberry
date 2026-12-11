"""Bindings for validation/targets/cv_la_phasic.yaml: left-atrial phasic volumes, pulmonary-vein systolic fraction,
biatrial systolic filling and atrial mechanical timing against the ECG.

All values come from the cv.la_pv record of the resting reference circulation (20 s after 90 s settling):
  - volumes from `atrial_volume_features`: maximum = end of ventricular systole, minimum = end of atrial
    contraction, pre-A = volume when atrial contraction starts, the way CMR volume-time curves are read;
  - timing from `atrial_timing_features`, against the P-wave and QRS-onset times the ECG layer draws from.

The reference patient is a man, so the women's volume targets stay unbound until a female preset exists. Left
unbound for now: tilt (needs a tilt protocol with atrial volumes), the high-PCWP and older-adult vein fractions
(need the matching presets), the AV-plane displacement and longitudinal-pumping targets (the model has no long-axis
geometry), chronic MR atrial size (no chronic remodelling of LA volume), and the qualitative timing, preload and
flow-origin statements."""
from __future__ import annotations

from validation.registry import bind, bind_values

LA_PV = "cv.la_pv"

_REST = "resting reference circulation, cv.la_pv record (20 s after 90 s settling)"

# fit round 6 uses the pooled men's maximum as its LA-size goal (tools/calibrate_cv.py), so the max and min from
# those cohorts are same-source checks
bind_values({
    "cv.la_phasic.max_volume_male": (LA_PV, "la_max_ml"),
    "cv.la_phasic.min_volume_male": (LA_PV, "la_min_ml"),
}, note=_REST + "; LA volume-time curve maximum and minimum", same_source=True)
bind_values({
    "cv.la_phasic.pre_a_volume": (LA_PV, "la_prea_ml"),
    "cv.la_phasic.reservoir_volume": (LA_PV, "la_total_ml"),
    "cv.la_phasic.passive_emptying_volume": (LA_PV, "la_passive_ml"),
    "cv.la_phasic.active_emptying_volume": (LA_PV, "la_active_ml"),
    "cv.la_phasic.total_emptying_fraction": (LA_PV, "la_ef_pct"),
}, note=_REST + "; LA volume-time curve: max, min, pre-A and the emptying volumes between them")


@bind("cv.la_phasic.conduit_volume", note=_REST + "; conduit = LV stroke volume minus LA reservoir volume (max - min)")
def _(ctx, t):
    o = ctx.get(LA_PV)
    return o["sv_ml"] - o["la_total_ml"]


@bind("cv.la_phasic.passive_emptying_fraction", note=_REST + "; (max - pre-A) / max")
def _(ctx, t):
    o = ctx.get(LA_PV)
    return 100.0 * o["la_passive_ml"] / o["la_max_ml"]


@bind("cv.la_phasic.active_emptying_fraction", note=_REST + "; (pre-A - min) / pre-A")
def _(ctx, t):
    o = ctx.get(LA_PV)
    return 100.0 * o["la_active_ml"] / o["la_prea_ml"]


@bind("cv.la_phasic.reservoir_fraction_of_lv_sv", note=_REST + "; LA reservoir volume (max - min) / LV stroke volume")
def _(ctx, t):
    o = ctx.get(LA_PV)
    return o["la_total_ml"] / o["sv_ml"]


@bind("cv.avplane.biatrial_systolic_filling_fraction",
      note=_REST + "; atrial filling in ventricular systole = LA plus RA reservoir volumes (max - min; the minimum "
                   "falls at the end of atrial contraction, as ventricular systole begins), over LV plus RV stroke volume")
def _(ctx, t):
    o = ctx.get(LA_PV)
    rv_sv = o["rvedv_ml"] - o["rvesv_ml"]
    return 100.0 * (o["la_total_ml"] + o["ra_total_ml"]) / (o["sv_ml"] + rv_sv)


bind("cv.pv_flow.systolic_fraction_under_50",
     note=_REST + "; vein-to-atrium forward volume in ventricular systole over systole plus diastolic filling "
                  "(the VTI ratio, one area for both)")(lambda ctx, t: ctx.get(LA_PV)["pv_systolic_fraction_pct"])


@bind("cv.pv_flow.ar_minus_a_duration_normal",
      note=_REST + "; pulmonary-vein reversal duration in atrial systole minus mitral A-wave duration")
def _(ctx, t):
    o = ctx.get(LA_PV)
    return o["pv_ar_duration_ms"] - o["mv_a_duration_ms"]


@bind("cv.pv_flow.systolic_fraction_falls_with_lap",
      note="blood volume -10%, 0 and +15% in every compartment; pass = the vein systolic fraction falls at each "
           "step up in mean LA pressure")
def _(ctx, t):
    runs = [ctx.get(LA_PV, volume_frac=f) if f else ctx.get(LA_PV) for f in (-0.10, 0.0, 0.15)]
    lap = [r["lap_mean_mmhg"] for r in runs]
    frac = [r["pv_systolic_fraction_pct"] for r in runs]
    ok = lap[0] < lap[1] < lap[2] and frac[0] > frac[1] > frac[2]
    return ok, ("mean LAP " + " -> ".join(f"{x:.1f}" for x in lap) + " mmHg; systolic fraction "
                + " -> ".join(f"{x:.0f}" for x in frac) + " %")


_HI_PCWP_STEPS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)


@bind("cv.pv_flow.systolic_fraction_high_pcwp",
      note="blood volume raised in every compartment in 5% steps from +15% until mean LA pressure (the model's "
           "wedge pressure) first reaches 15 mmHg; vein systolic fraction read as in "
           "cv.pv_flow.systolic_fraction_under_50")
def _(ctx, t):
    for f in _HI_PCWP_STEPS:
        o = ctx.get(LA_PV, volume_frac=f)
        if o["lap_mean_mmhg"] >= 15.0:
            return o["pv_systolic_fraction_pct"]
    raise RuntimeError(f"mean LA pressure stayed below 15 mmHg up to +{_HI_PCWP_STEPS[-1]:.0%} blood volume")


@bind("cv.pv_flow.preload_change_direction",
      note="preload lowered and raised by removing or adding 10% of blood volume in every compartment (a stand-in "
           "for nitroglycerin venodilation and a fluid load); pass = mitral E falls and DT lengthens with less "
           "preload and the reverse with more, vein D moves with E, and vein S moves with cardiac output")
def _(ctx, t):
    lo, mid, hi = (ctx.get(LA_PV, volume_frac=-0.10), ctx.get(LA_PV), ctx.get(LA_PV, volume_frac=0.10))
    e = [r["e_ms"] for r in (lo, mid, hi)]
    dt = [r["dt_ms"] for r in (lo, mid, hi)]
    d = [r["pv_d_peak_mls"] for r in (lo, hi)]
    s_ = [r["pv_s_peak_mls"] for r in (lo, hi)]
    co = [r["co_lpm"] for r in (lo, hi)]
    ok = (e[0] < e[1] < e[2] and dt[0] > dt[1] > dt[2] and (d[1] - d[0]) * (e[2] - e[0]) > 0
          and (s_[1] - s_[0]) * (co[1] - co[0]) > 0)
    return ok, ("E " + " -> ".join(f"{x:.2f}" for x in e) + " m/s; DT " + " -> ".join(f"{x:.0f}" for x in dt)
                + f" ms; vein D {d[0]:.0f} -> {d[1]:.0f} mL/s; vein S {s_[0]:.0f} -> {s_[1]:.0f} mL/s; "
                  f"CO {co[0]:.2f} -> {co[1]:.2f} L/min (volume -10% -> 0 -> +10%)")


# ------------------------------------------------------------------ atrial mechanical timing against the ECG
# fit round 6 sets the delay with a goal drawn from the same three control groups (p_to_mitral_a_onset_inferred in
# validation/params/la_avplane.yaml), so these are same-source checks. The lateral and septal mitral annulus follow
# the left atrium's activation, the tricuspid annulus the right atrium's.
for _tid, _key, _ch in (("cv.la_phasic.timing_p_to_lateral_a_prime_onset", "p_to_a_onset_ms", "left"),
                        ("cv.la_phasic.timing_p_to_septal_a_prime_onset", "p_to_a_onset_ms", "left"),
                        ("cv.la_phasic.timing_p_to_tricuspid_a_prime_onset", "p_to_ra_onset_ms", "right")):
    bind(_tid, note=_REST + f"; P onset to the start of {_ch}-atrial contraction (the model has no regional delay "
                            "within an atrium)", same_source=True)(lambda ctx, t, _k=_key: ctx.get(LA_PV)[_k])


bind("cv.la_phasic.timing_interatrial_emd",
     note=_REST + "; left- minus right-atrial contraction onset, set by a_ia (0 at defaults: both atria start "
                  "together)")(lambda ctx, t: ctx.get(LA_PV)["interatrial_ms"])


bind("cv.la_phasic.timing_p_to_peak_lateral_a_prime",
     note=_REST + "; P onset to the peak forward mitral flow of atrial systole (the A' peak falls with the A-wave "
                  "peak)")(lambda ctx, t: ctx.get(LA_PV)["p_to_a_peak_ms"])
bind("cv.la_phasic.timing_mitral_a_duration",
     note=_REST + "; start of atrial contraction to the end of forward mitral flow")(
    lambda ctx, t: ctx.get(LA_PV)["mv_a_duration_ms"])
bind("cv.la_phasic.timing_q_to_mitral_closure",
     note=_REST + "; QRS onset to the end of forward mitral flow (negative = inflow stops before Q)")(
    lambda ctx, t: ctx.get(LA_PV)["q_to_mv_close_ms"])


# Total heart volume variation: CMR outlines the whole heart (myocardium included) and the model has blood volumes
# only, so the swing of the four chamber volumes is taken over the measured men's mean total heart volume, 861 mL
# (Steding-Ehrenborg 2013 Table 1, recorded in validation/params/la_avplane.yaml,
# total_heart_volume_variation_carlsson2004 notes); the myocardium itself does not change volume.
THV_MEN_ML = 861.0


@bind("cv.avplane.total_heart_volume_variation",
      note=_REST + "; swing of the summed chamber blood volumes over each cycle / 861 mL male total heart volume")
def _(ctx, t):
    return 100.0 * ctx.get(LA_PV)["heart_blood_swing_ml"] / THV_MEN_ML
