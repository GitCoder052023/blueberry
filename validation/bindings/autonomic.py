"""Bindings for autonomic targets (validation/targets/autonomic.yaml)."""
from __future__ import annotations

import numpy as np

from ..experiments.fluid import MALE
from ..registry import bind

REF_AGE = MALE.age


def not_modelled(why: str):
    def fn(ctx, t):
        raise NotImplementedError(why)
    return fn


def sequence_brs(rr, sbp, lag: int = 0, min_len: int = 3, d_sbp: float = 1.0, d_rr: float = 4.0) -> float:
    """Spontaneous baroreflex sensitivity by the sequence method: runs of >= `min_len` beats in which SBP and
    R-R (shifted by `lag` beats) rise together or fall together, each step >= 1 mmHg and >= 4 ms; mean of the
    per-sequence regression slopes (ms/mmHg) for sequences with r >= 0.85. nan if none."""
    rr = np.asarray(rr)[lag:]
    sbp = np.asarray(sbp)[: len(rr)]
    ds, dr = np.diff(sbp), np.diff(rr)
    slopes, i = [], 0
    n = len(ds)
    while i < n:
        sign = np.sign(ds[i])
        j = i
        while j < n and np.sign(ds[j]) == sign and np.sign(dr[j]) == sign and abs(ds[j]) >= d_sbp and abs(dr[j]) >= d_rr:
            j += 1
        if j - i + 1 >= min_len:
            x, y = sbp[i:j + 1], rr[i:j + 1]
            if np.std(x) > 0 and np.corrcoef(x, y)[0, 1] >= 0.85:
                slopes.append(np.polyfit(x, y, 1)[0])
        i = max(j, i + 1)
    return float(np.mean(slopes)) if slopes else float("nan")


def spontaneous_brs(ctx) -> float:
    return spontaneous_brs_from(ctx.get("cv.beats_rest", seconds=300.0))


def spontaneous_brs_from(r: dict) -> float:
    """Sequence-method BRS of a beat record, mean of lag 0 and lag 1 (those that found sequences)."""
    vals = [sequence_brs(r["rr_ms"], r["sbp"], lag) for lag in (0, 1)]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


# ------------------------------------------------------------------ baroreflex gain
@bind("auto.baro.young_men_cardiac_gain",
      note="pressor ramp (arteriolar resistance x1.6 over 30 s); slope of R-R on SBP over the rising limb, lag 0 or 1 "
           "beat (best r). Reference patient is 40 y; the circulation has no age effect on the reflex")
def _(ctx, t):
    return ramp_brs(ctx.get("cv.pressor_ramp", mult=1.6, ramp_s=30.0))


def ramp_brs(r: dict) -> float:
    """Slope of R-R on SBP over the rising limb of a pressor ramp (lag 0 or 1 beat, the better-correlated);
    nan if fewer than 4 beats qualify. Also used by tools/calibrate_reflex.py."""
    tt, rr, sbp = r["t"], r["rr_ms"], r["sbp"]
    base = sbp[tt < r["ramp_t0"]].mean()
    best = (0.0, float("nan"))
    for lag in (0, 1):
        x, y = sbp[: len(sbp) - lag], rr[lag:]
        tx = tt[: len(sbp) - lag]
        peak = int(np.argmax(x))
        sel = (tx >= r["ramp_t0"]) & (x > base + 3.0) & (np.arange(len(x)) <= peak)
        if sel.sum() >= 4:
            c = np.corrcoef(x[sel], y[sel])[0, 1]
            if np.isfinite(c) and c > best[0]:
                best = (c, float(np.polyfit(x[sel], y[sel], 1)[0]))
    return best[1]


@bind("auto.baro.control_spontaneous_gain", note="sequence method, 5 min at rest, mean of lag 0 and lag 1")
def _(ctx, t):
    return spontaneous_brs(ctx)


@bind("auto.baro.age_relationship_sequence", note="sequence-method BRS of the 40-year reference patient vs the trend")
def _(ctx, t):
    return spontaneous_brs(ctx)


_AGE = "the circulation has no age dependence of the baroreflex yet (reference patient is 40 y)"
bind("auto.baro.older_women_cardiac_gain")(not_modelled(_AGE))
bind("auto.baro.elderly_spontaneous_range")(not_modelled(_AGE))
bind("auto.tilt.age_pattern")(not_modelled(_AGE))
bind("auto.baro.heart_failure_gain")(not_modelled("heart-failure disease module not built"))

# ------------------------------------------------------------------ intrinsic heart rate
for _tid in ("auto.hrv.intrinsic_hr_age_regression", "auto.hrv.intrinsic_hr_jose"):
    bind(_tid, note="complete autonomic blockade: chronotropic effector states held at zero")(
        lambda ctx, t: ctx.get("cv.blockade")["hr_bpm"])


# ------------------------------------------------------------------ Valsalva
def valsalva_metrics(r) -> dict:
    tt, rr, sbp, dbp = r["t"], r["rr_ms"], r["sbp"], r["dbp"]
    ts, tr = r["t_strain"], r["t_release"]
    pre = tt < ts
    strain = (tt >= ts) & (tt < tr)
    post = (tt >= tr) & (tt < tr + 30.0)
    hr = 60000.0 / rr
    b_sbp, b_hr = sbp[pre].mean(), hr[pre].mean()
    early = strain & (tt < ts + 3.0)
    e2 = strain & (tt >= ts + 3.0) & (tt < ts + 8.0)
    late = strain & (tt >= tr - 3.0)
    rel = (tt >= tr) & (tt < tr + 4.0)
    p4 = (tt >= tr + 4.0) & (tt < tr + 25.0)
    return dict(
        ratio=hr[strain].max() / hr[post].min(),
        phase1_rise=sbp[early].max() - b_sbp,
        phase2e_fall=b_sbp - sbp[e2].min(),
        phase2l_recovery=sbp[late].mean() - sbp[e2].min(),
        late2_dbp_rise=dbp[late].mean() - dbp[e2].min(),
        phase3_drop=sbp[late].mean() - sbp[rel].min(),
        phase4_overshoot=sbp[p4].max() - b_sbp,
        strain_tachy=hr[strain].max() - b_hr,
        phase4_brady=b_hr - hr[p4].min(),
    )


@bind("auto.valsalva.phases", note="40 mmHg intrathoracic strain for 15 s; each phase checked against the pre-strain mean")
def _(ctx, t):
    m = valsalva_metrics(ctx.get("cv.valsalva", strain_mmhg=40.0, strain_s=15.0))
    ok = (m["phase1_rise"] > 5 and m["phase2e_fall"] > 5 and m["strain_tachy"] > 5 and m["phase2l_recovery"] > 3
          and m["phase3_drop"] > 3 and m["phase4_overshoot"] > 5 and m["phase4_brady"] > 3)
    return ok, ", ".join(f"{k} {v:.1f}" for k, v in m.items())


@bind("auto.valsalva.ratio_young_men", note="40 mmHg for 15 s; max HR in strain / min HR in 30 s after release")
def _(ctx, t):
    return valsalva_metrics(ctx.get("cv.valsalva", strain_mmhg=40.0, strain_s=15.0))["ratio"]


bind("auto.valsalva.ratio_old_men")(not_modelled(_AGE))


@bind("auto.valsalva.ratio_cutoff", note="normal reference patient must have a ratio >= 1.21")
def _(ctx, t):
    v = valsalva_metrics(ctx.get("cv.valsalva", strain_mmhg=40.0, strain_s=15.0))["ratio"]
    return v >= 1.21, f"Valsalva ratio {v:.2f}"


@bind("auto.valsalva.strain_duration_response", note="40 mmHg strain for 10 s and 15 s")
def _(ctx, t):
    out = {}
    for d in (10.0, 15.0):
        out[d] = valsalva_metrics(ctx.get("cv.valsalva", strain_mmhg=40.0, strain_s=d))
    return [out[10.0]["ratio"], out[15.0]["ratio"], out[10.0]["late2_dbp_rise"], out[15.0]["late2_dbp_rise"]]


# ------------------------------------------------------------------ blood donation (full patient with fluid shifts)
@bind("auto.donation.bp_hr", note="450 mL removed over 10 min, values 10 min later (full patient)")
def _(ctx, t):
    smp = ctx.get("fluid.hemorrhage", aliquots=(450.0,), aliquot_s=600.0, stage_min=10.0)
    o = smp[-1]
    return [o["sbp_mmhg"], o["dbp_mmhg"], o["hr_bpm"]]


@bind("auto.donation.fluid_shift",
      note="400 mL over 10 min; plasma gained from the interstitium by the end of collection "
           "(plasma volume change + plasma withdrawn); women not modelled separately")
def _(ctx, t):
    smp = ctx.get("fluid.hemorrhage", aliquots=(400.0,), aliquot_s=600.0, stage_min=0.5)
    hct = 0.43
    shift = (smp[-1]["plasma_volume_ml"] - smp[0]["plasma_volume_ml"]) + 400.0 * (1.0 - hct)
    return [shift, float("nan")]


@bind("auto.donation.central_volume_preserved",
      note="450 mL and 2 x 450 mL over 10 min each (supine): ANP within 15% of baseline after 450 mL; "
           "SV fall after 900 mL between 0 and 24 mL (reported 12 +/- 12)")
def _(ctx, t):
    a = ctx.get("fluid.hemorrhage", aliquots=(450.0,), aliquot_s=600.0, stage_min=10.0)
    b = ctx.get("fluid.hemorrhage", aliquots=(450.0, 450.0), aliquot_s=600.0, stage_min=10.0)
    anp = a[-1]["anp_pgml"] / a[0]["anp_pgml"] - 1.0
    dsv = b[0]["sv_ml"] - b[-1]["sv_ml"]
    ok = abs(anp) <= 0.15 and 0.0 <= dsv <= 24.0
    return ok, f"ANP {100 * anp:+.0f}% after 450 mL; SV -{dsv:.1f} mL after 900 mL"


bind("auto.donation.hb_mass_recovery")(not_modelled("erythropoiesis (red-cell production) not modelled"))

# ------------------------------------------------------------------ not yet modelled
_GRAV = "gravity / posture (tilt, standing) not modelled"
for _tid in ("auto.tilt.immediate_time_course", "auto.tilt.hut_ramp", "auto.tilt.steady.hr_change_pct",
             "auto.tilt.steady.dbp_change_pct", "auto.tilt.steady.svr_change_pct", "auto.tilt.steady.co_change_pct",
             "auto.tilt.blood_shift_fraction", "auto.tilt.hut60.sv_co", "auto.tilt.hut60.graded_responses",
             "auto.tilt.hut70.taneja", "auto.tilt.hut70.regional_volumes", "auto.tilt.plasma_volume_fall_standing",
             "auto.stand.initial_fall", "auto.stand.ioh_definition", "auto.stand.hr_30_15_pattern",
             "auto.stand.ratio_30_15_normal"):
    bind(_tid)(not_modelled(_GRAV))
_LBNP = "lower-body negative pressure input and the cardiopulmonary (low-pressure) reflex not modelled"
for _tid in ("auto.lbnp.graded_cvp_forearm", "auto.lbnp.low_level_cardiopulmonary_rule", "auto.lbnp.fu_low_level",
             "auto.lbnp.minus60_halliwill"):
    bind(_tid)(not_modelled(_LBNP))
@bind("auto.hrv.sdnn_5min", note="SD of R-R intervals over 5 min at rest, supine, spontaneous breathing")
def _(ctx, t):
    return float(np.std(ctx.get("cv.beats_rest", seconds=300.0)["rr_ms"]))


@bind("auto.hrv.rmssd_5min", note="root mean square of successive R-R differences over 5 min at rest")
def _(ctx, t):
    return float(np.sqrt(np.mean(np.diff(ctx.get("cv.beats_rest", seconds=300.0)["rr_ms"]) ** 2)))


def deep_breathing_metrics(r: dict) -> dict:
    """Per complete breath (end-expiration to end-expiration): max-min heart rate, and longest / shortest R-R;
    the HR difference is the mean over breaths, the E/I ratio is mean longest over mean shortest R-R."""
    cyc, rr = r["cycle"], r["rr_ms"]
    d_hr, rmax, rmin = [], [], []
    for c in np.unique(cyc)[1:-1]:                     # drop the partial first and last breaths
        x = rr[cyc == c]
        if len(x) >= 3:
            d_hr.append(60000.0 / x.min() - 60000.0 / x.max())
            rmax.append(x.max())
            rmin.append(x.min())
    if not d_hr:
        return dict(hr_diff=float("nan"), ei=float("nan"))
    return dict(hr_diff=float(np.mean(d_hr)), ei=float(np.mean(rmax) / np.mean(rmin)))


@bind("auto.hrv.rsa_deep_breathing_hr_difference", note="6 breaths/min, tidal volume about 1.2 L, 1 min")
def _(ctx, t):
    return deep_breathing_metrics(ctx.get("cv.deep_breathing"))["hr_diff"]


@bind("auto.hrv.rsa_ei_ratio", note="6 breaths/min, tidal volume about 1.2 L, 1 min")
def _(ctx, t):
    return deep_breathing_metrics(ctx.get("cv.deep_breathing"))["ei"]
_CENT = "central command / sympathetic activation inputs (cold, exercise) not modelled"
bind("auto.cpt.map_rise")(not_modelled(_CENT))
bind("auto.handgrip.50pct_onset")(not_modelled(_CENT))
bind("auto.stand.ne_spillover")(not_modelled("noradrenaline kinetics not modelled; " + _GRAV))
