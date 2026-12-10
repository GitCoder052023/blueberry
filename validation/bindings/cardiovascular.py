"""Bindings for cardiovascular targets (validation/targets/cardiovascular.yaml).

Resting values are read from the full patient (circulation + body-fluid/kidney layer) after an hour
of settling and 60 s at beat-level fidelity, i.e. the state an agent would actually see.
"""
from __future__ import annotations

import numpy as np

from ..experiments.fluid import MALE
from ..registry import bind, bind_values

REST = "fluid.rest"


def rest(ctx):
    return ctx.get(REST, full_s=60.0)


def not_modelled(why: str):
    def fn(ctx, t):
        raise NotImplementedError(why)
    return fn


# ------------------------------------------------------------------ resting haemodynamics
for _tid, _key in {
    "cv.rest.hr": "hr_bpm", "cv.rest.sbp": "sbp_mmhg", "cv.rest.dbp": "dbp_mmhg", "cv.rest.map": "map_mmhg",
    "cv.rest.sv": "sv_ml", "cv.rest.svr": "svr_dyn_s_cm5", "cv.rest.rap": "rap_mean_mmhg",
    "cv.rest.pasp": "pasp_mmhg", "cv.rest.mpap": "mpap_mmhg", "cv.rest.pcwp": "pcwp_mmhg",
    "cv.rest.lvedp": "lvedp_mmhg", "cv.rest.pvr": "pvr_wood",
    "cv.cmr.lvedv_male": "lvedv_ml", "cv.cmr.lvef_male": "lvef_pct",
    "cv.flow.cerebral": "cerebral_flow_mlmin", "cv.flow.renal": "renal_blood_flow_mlmin",
    "cv.flow.splanchnic": "splanchnic_flow_mlmin", "cv.shock.cpo_normal": "cpo_w",
}.items():
    bind(_tid, note=f"settled full patient: {_key}")(lambda ctx, t, _k=_key: rest(ctx)[_k])


@bind("cv.rest.ci", note="CO / BSA (Mosteller, 70 kg 175 cm)")
def _(ctx, t):
    return rest(ctx)["co_lpm"] / MALE.bsa_m2


@bind("cv.volume.bv_per_kg_male")
def _(ctx, t):
    return rest(ctx)["blood_volume_ml"] / MALE.weight_kg


_SIZE = "circulation (heart and vessel volumes) does not yet scale with sex and body size"
bind("cv.cmr.lvedv_female")(not_modelled(_SIZE))
bind("cv.cmr.lvef_female")(not_modelled(_SIZE))
bind("cv.volume.bv_per_kg_female")(not_modelled(_SIZE))

bind_values({"cv.volume.stressed_fraction": ("cv.volumes", "stressed_fraction"),
             "cv.volume.msfp": ("cv.volumes", "msfp_mmhg"),
             "cv.pv.ees": ("cv.elastance", "ees"),
             "cv.pv.ea_ees_ratio": ("cv.elastance", "ea_ees")},
            note="circulation-only reference; MSFP = systemic stressed volume / compliance; ESP = 0.9 x SBP")


# ------------------------------------------------------------------ cardiac function curve
@bind("cv.pv.cardiac_function_curve",
      note="heart's own curve (baroreflex effectors frozen at rest): blood volume -10..+10%; slope over the "
           "three lowest-RAP points >= 0.3 L/min/mmHg (a 3 mmHg rise lifts CO ~15%); ventricular elastance "
           "x1.3 / x0.7 must shift CO up / down at matched RAP")
def _(ctx, t):
    def curve(**p):
        pts = [ctx.get("cv.volume_step", frac=f, open_loop=True, **p) for f in (-0.10, -0.05, 0.0, 0.05, 0.10)]
        return np.array([o["rap_mean_mmhg"] for o in pts]), np.array([o["co_lpm"] for o in pts])
    rap, co = curve()
    rap_up, co_up = curve(m_elv=1.3, m_erv=1.3)
    rap_dn, co_dn = curve(m_elv=0.7, m_erv=0.7)
    order = np.argsort(rap)
    slope = float(np.polyfit(rap[order][:3], co[order][:3], 1)[0])          # L/min per mmHg at the low end
    co_at = lambda r, c, x: float(np.interp(x, np.sort(r), c[np.argsort(r)]))
    x = float(np.median(rap))
    up, mid, dn = co_at(rap_up, co_up, x), co_at(rap, co, x), co_at(rap_dn, co_dn, x)
    base = ctx.get("cv.volume_step", frac=0.0, open_loop=True)
    ok = (4.0 <= base["co_lpm"] <= 7.0 and slope >= 0.3 and up > mid > dn)
    return ok, (f"CO {base['co_lpm']:.2f} at RAP {base['rap_mean_mmhg']:.1f}; slope {slope:.2f} L/min/mmHg; "
                f"at RAP {x:.1f}: up {up:.2f} / base {mid:.2f} / down {dn:.2f}")


bind("cv.pv.edpvr_shift")(not_modelled("heart-failure remodelling (disease module) not built"))
bind("cv.pv.fluid_responder_fraction")(not_modelled("needs a population of ICU patients (variability module)"))
bind("cv.posture.standing_rap")(not_modelled("gravity / posture not modelled"))


# ------------------------------------------------------------------ haemorrhage
@bind("cv.hemorrhage.blood_loss_1l",
      note="1000 mL in 3 aliquots from a ~7 L blood volume, scaled to the same fraction of ours; "
           "last 2 min of the final 5-min stage vs baseline; fluid shifts included")
def _(ctx, t):
    smp = ctx.get("fluid.hemorrhage", aliquots=(333.0, 333.0, 334.0), aliquot_s=161.0, stage_min=5.0,
                  scale_to_bv=7000.0)
    b = smp[0]
    last = [s for s in smp if s["t_min"] >= smp[-1]["t_min"] - 2.0 + 1e-9]
    m = {k: float(np.mean([s[k] for s in last])) for k in ("cvp_mmhg", "hr_bpm", "map_mmhg", "sv_ml", "co_lpm")}
    return [m["cvp_mmhg"] - b["cvp_mmhg"], m["hr_bpm"] - b["hr_bpm"], m["map_mmhg"] - b["map_mmhg"],
            100 * (m["sv_ml"] / b["sv_ml"] - 1), 100 * (m["co_lpm"] / b["co_lpm"] - 1)]


@bind("cv.hemorrhage.atls_compensation",
      note="whole blood removed in 5% steps (each over 5 min, then 5 min); SBP/HR at 15, 25, 35, 45% loss")
def _(ctx, t):
    bv = rest(ctx)["blood_volume_ml"]
    smp = ctx.get("fluid.hemorrhage", aliquots=tuple([0.05 * bv] * 9), aliquot_s=300.0, stage_min=5.0)
    def at_loss(f):
        rows = [s for s in smp if abs(s["removed_ml"] / bv - f) < 0.01]
        r = rows[-1]
        return r["sbp_mmhg"], r["hr_bpm"]
    pts = {f: at_loss(f) for f in (0.15, 0.25, 0.35, 0.45)}
    ok = (pts[0.15][0] >= 100 and pts[0.25][0] >= 100 and pts[0.35][0] < 100 and pts[0.45][0] < 90
          and pts[0.45][1] > pts[0.25][1] > pts[0.15][1])
    return ok, "; ".join(f"{int(f*100)}%: SBP {s:.0f} HR {h:.0f}" for f, (s, h) in pts.items())


# ------------------------------------------------------------------ rate and rhythm
@bind("cv.rate.atrial_pacing", note="pacing +31 then +51 bpm in 3-min steps; values at 5.5 min vs baseline")
def _(ctx, t):
    smp = ctx.get("cv.pacing", steps=(31.0, 51.0), step_min=3.0)
    b = smp[0]
    o = min(smp, key=lambda s: abs(s["t_min"] - 5.5))
    return [100 * (o["co_lpm"] / b["co_lpm"] - 1), 100 * (o["sv_ml"] / b["sv_ml"] - 1), o["map_mmhg"] - b["map_mmhg"]]


@bind("cv.rhythm.af_atrial_kick",
      note="AF with the ventricular rate matched to sinus (AV-nodal times scaled) vs sinus at rest: the loss of "
           "atrial contraction alone, as the target describes; untreated AF rate is scored by rhythm_ecg")
def _(ctx, t):
    af = ctx.get("cv.af_rate_matched")
    sr = ctx.get("cv.rest")
    return [100 * (af["sv_ml"] / sr["sv_ml"] - 1)]


# ------------------------------------------------------------------ valves
@bind("cv.sti.lvet_index_male", note="LV ejection time (forward aortic flow) over 20 s at rest + 1.7 x HR")
def _(ctx, t):
    r = ctx.get("cv.systolic_intervals")
    return r["lvet_ms"] + 1.7 * r["hr_sti_bpm"]


@bind("cv.valve.severe_as_grading",
      note="aortic valve area 0.8 / 1.25 / 1.75 cm2 at normal flow: mean gradient and peak jet velocity classes")
def _(ctx, t):
    rows, ok = [], True
    for area, (g_lo, g_hi), (v_lo, v_hi) in ((0.8, (40, 1e9), (4.0, 1e9)), (1.25, (20, 40), (3.0, 4.0)),
                                             (1.75, (10, 20), (2.5, 2.9))):
        o = ctx.get("cv.valve", param="av_eoa", value=area)
        g, v = o["av_mean_gradient_mmhg"], o["av_vmax_ms"]
        ok &= (g_lo <= g <= g_hi) and (v_lo <= v <= v_hi)
        rows.append(f"AVA {area}: mean {g:.0f} mmHg, Vmax {v:.2f} m/s")
    return ok, "; ".join(rows)


@bind("cv.valve.severe_mr_rf", note="acute regurgitant orifice 0.5 cm2 (severe: >=0.4)")
def _(ctx, t):
    return ctx.get("cv.valve", param="mv_reg", value=0.5)["mr_regurgitant_fraction"]


@bind("cv.valve.acute_mr_v_wave",
      note="regurgitant orifice 0.5 cm2 with a normal LA (acute) vs a 3x more compliant LA (chronic)")
def _(ctx, t):
    ac = ctx.get("cv.valve", param="mv_reg", value=0.5)
    ch = ctx.get("cv.valve", param="mv_reg", value=0.5, la_p0=ctx_param("la_p0") / 3.0, la_ees=ctx_param("la_ees") / 3.0)
    nm = ctx.get("cv.rest")
    v_ac, v_ch = ac["la_vwave_mmhg"], ch["la_vwave_mmhg"]
    ok = (ac["lap_mean_mmhg"] > nm["lap_mean_mmhg"] + 5 and v_ac > ac["lap_mean_mmhg"] + 10 and v_ac > v_ch)
    return ok, (f"LA mean {nm['lap_mean_mmhg']:.0f} -> acute {ac['lap_mean_mmhg']:.0f} (v {v_ac:.0f}); "
                f"chronic-compliant LA {ch['lap_mean_mmhg']:.0f} (v {v_ch:.0f})")


def ctx_param(name: str) -> float:
    from physio.params import DEFAULTS
    return DEFAULTS[name][0]


# ------------------------------------------------------------------ pericardium
@bind("cv.pericardium.pulsus_paradoxus",
      note="quiet breathing at rest <=10 mmHg; severe tamponade (effusion lowering CO by 35%) >10 mmHg")
def _(ctx, t):
    h = ctx.get("cv.rest")["pulsus_paradoxus_mmhg"]
    tp = ctx.get("cv.tamponade", co_fall=0.35)
    ok = h <= 10.0 and tp["pulsus_paradoxus_mmhg"] > 10.0
    return ok, f"rest {h:.1f} mmHg; tamponade ({tp['effusion_ml']:.0f} mL) {tp['pulsus_paradoxus_mmhg']:.1f} mmHg"


@bind("cv.pericardium.tamponade_equalization",
      note="severe tamponade: RA, RV end-diastolic, PA diastolic and wedge within 5 mmHg, all 10-30 mmHg "
           "(waveform x/y descents not checked)")
def _(ctx, t):
    tp = ctx.get("cv.tamponade", co_fall=0.35)
    vals = {"RA": tp["rap_mean_mmhg"], "PAD": tp["padp_mmhg"], "PCWP": tp["pcwp_mmhg"],
            "RVEDP": tp.get("rvedp_mmhg", tp["rap_mean_mmhg"])}
    spread = max(vals.values()) - min(vals.values())
    ok = spread <= 5.0 and all(10.0 <= v <= 30.0 for v in vals.values())
    return ok, ", ".join(f"{k} {v:.1f}" for k, v in vals.items()) + f" (spread {spread:.1f})"


# ------------------------------------------------------------------ heart failure / shock / hypertension
bind("cv.hf.hfref_ef")(not_modelled("heart-failure disease module not built"))


@bind("cv.hf.pcwp_edema", note="LV elastance x0.35 for 6 h: wedge >20 -> alveolar oedema; reference: none")
def _(ctx, t):
    hf = ctx.get("fluid.lv_failure", m_elv=0.35, hours=6.0)
    ref = ctx.get(REST)
    pcwp = float(np.mean([s["pcwp_mmhg"] for s in hf[1:]]))
    flood = hf[-1]["alveolar_flood_ml"]
    ok = pcwp > 20.0 and flood > 0.0 and ref["alveolar_flood_ml"] == 0.0
    return ok, f"wedge {pcwp:.1f} mmHg -> alveolar fluid {flood:.0f} mL at 6 h (rest wedge {ref['pcwp_mmhg']:.1f})"


bind("cv.shock.scai_stage_c")(not_modelled("perfusion markers (lactate, skin) and shock module not built"))
bind("cv.shock.cpo_prognostic")(not_modelled("outcome (mortality) model not built"))
bind("cv.htn.emergency_vs_urgency")(not_modelled("acute target-organ damage not modelled"))
