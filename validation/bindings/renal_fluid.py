"""Bindings for kidney / body-fluid targets (validation/targets/renal_fluid.yaml)."""
from __future__ import annotations

import numpy as np

from ..experiments.fluid import at, collection_osm, first_void_min, window_rate
from ..registry import bind

R = "fluid.rest"


def rest(ctx, **kw):
    return ctx.get(R, **kw)


def iv2l(ctx, fluid: str) -> list[dict]:
    """2 L over 60 min, fasting, 6 h (Lobo 2001, Reid 2003, Chowdhury 2012 protocols)."""
    return ctx.get("fluid.ivfluid", fluid=fluid, ml=2000.0, minutes=60.0, hours=6.0, fasting=True)


def d0(smp, t_min, key):
    return at(smp, t_min, key) - smp[0][key]


def not_modelled(why: str):
    def fn(ctx, t):
        raise NotImplementedError(why)
    return fn


# ------------------------------------------------------------------ body water and volumes
@bind("renal.bodywater.tbw_male", note="TBW/weight, reference man")
def _(ctx, t):
    return rest(ctx)["tbw_ml_kg"]


@bind("renal.bodywater.tbw_female", note="TBW/weight, reference woman (60 kg)")
def _(ctx, t):
    return rest(ctx, sex="F")["tbw_ml_kg"]


@bind("renal.bodywater.ecf_fraction")
def _(ctx, t):
    return rest(ctx)["ecf_fraction_tbw"]


@bind("renal.bodywater.plasma_fraction_of_ecf")
def _(ctx, t):
    return rest(ctx)["plasma_fraction_ecf"]


@bind("renal.bodywater.plasma_osm", note="calculated 2Na + glucose + urea")
def _(ctx, t):
    return rest(ctx)["plasma_osm_mosm"]


@bind("renal.bodywater.blood_volume_male")
def _(ctx, t):
    return rest(ctx)["blood_volume_ml_kg"]


@bind("renal.bodywater.blood_volume_female", note="CV core does not yet scale with body size")
def _(ctx, t):
    return rest(ctx, sex="F")["blood_volume_ml_kg"]


@bind("renal.bodywater.evlw")
def _(ctx, t):
    return rest(ctx)["evlw_ml_kg"]


@bind("renal.bodywater.lymph_flow", note="model lymph = total return of filtered fluid from the interstitium")
def _(ctx, t):
    return rest(ctx)["lymph_flow_mlh"]


# ------------------------------------------------------------------ kidney at rest
@bind("renal.gfr.young_adult", note="25-year-old reference man, per 1.73 m2")
def _(ctx, t):
    return rest(ctx, age=25.0)["gfr_ml_min_173"]


@bind("renal.gfr.age_slope", note="(GFR at 70 y - GFR at 30 y) / 40")
def _(ctx, t):
    return (rest(ctx, age=70.0)["gfr_mlmin"] - rest(ctx, age=30.0)["gfr_mlmin"]) / 40.0


@bind("renal.rbf.fraction_co")
def _(ctx, t):
    return rest(ctx)["rbf_fraction_co_pct"]


@bind("renal.rbf.filtration_fraction")
def _(ctx, t):
    return rest(ctx)["filtration_fraction"]


AUTOREG_MULTS = (0.3, 0.45, 0.6, 0.8, 1.0, 1.4, 2.0, 2.8, 3.6, 5.0, 7.0)


@bind("renal.rbf.autoregulation_range",
      note="systemic arteriolar tone swept with the baroreflex open-loop; plateau = RBF and GFR within 10% of "
           "baseline for RPP 80-180; below 75 both fall")
def _(ctx, t):
    pts = [ctx.get("fluid.autoreg", mult=m) for m in AUTOREG_MULTS]
    base = ctx.get("fluid.autoreg", mult=1.0)
    rb, gb = base["renal_blood_flow_mlmin"], base["gfr_mlmin"]
    plateau, low, rows = True, [], []
    for o in pts:
        rr, gr = o["renal_blood_flow_mlmin"] / rb, o["gfr_mlmin"] / gb
        rows.append(f"RPP {o['rpp']:.0f}: RBF x{rr:.2f} GFR x{gr:.2f}")
        if 80.0 <= o["rpp"] <= 180.0 and (abs(rr - 1) > 0.10 or abs(gr - 1) > 0.10):
            plateau = False
        if o["rpp"] < 75.0:
            low.append(rr < 0.95 and gr < 0.95)
    span = (min(o["rpp"] for o in pts), max(o["rpp"] for o in pts))
    covered = span[0] < 80.0 and span[1] > 150.0
    ok = plateau and bool(low) and all(low) and covered
    return ok, f"RPP range {span[0]:.0f}-{span[1]:.0f}; " + "; ".join(rows)


@bind("renal.urine.daily_volume")
def _(ctx, t):
    return rest(ctx)["urine_output_mlh"]


@bind("renal.urine.osm_max", note="highest 1-h collection osmolality during 24 h of no food or fluid")
def _(ctx, t):
    smp = ctx.get("fluid.deprivation", hours=23.0, collect_h=1.0)
    return max(collection_osm(smp, t0, t0 + 60.0) for t0 in np.arange(0.0, 1380.0 + 1, 60.0))


# ------------------------------------------------------------------ potassium
@bind("renal.k.distal_delivery", note="filtered K reaching the distal nephron (before secretion)")
def _(ctx, t):
    return rest(ctx)["k_distal_delivery_pct"]


@bind("renal.k.extracellular_share")
def _(ctx, t):
    return rest(ctx)["k_ecf_share_pct"]


def _k_free(ctx):
    smp = ctx.get("fluid.k_free", days=7.0)
    deficit = ctx.get("fluid.k_total0") - smp[-1]["_k_total"]
    fall = smp[0]["serum_k_mmol"] - smp[-1]["serum_k_mmol"]
    return deficit, fall


@bind("renal.k.deficit_slope_aafp", note="7-day K-free diet: serum K fall per 100 mmol total-body deficit")
def _(ctx, t):
    deficit, fall = _k_free(ctx)
    return fall / (deficit / 100.0)


@bind("renal.k.deficit_slope_msd", note="7-day K-free diet: deficit per 1 mmol/L fall")
def _(ctx, t):
    deficit, fall = _k_free(ctx)
    return deficit / fall if fall > 0 else float("nan")


# ------------------------------------------------------------------ creatinine
@bind("renal.creat.generation_male")
def _(ctx, t):
    return rest(ctx)["cr_gen_mg_kg_day"]


@bind("renal.creat.generation_female")
def _(ctx, t):
    return rest(ctx, sex="F")["cr_gen_mg_kg_day"]


@bind("renal.creat.serum_male")
def _(ctx, t):
    return rest(ctx)["serum_creatinine_mgdl"]


@bind("renal.creat.serum_female")
def _(ctx, t):
    return rest(ctx, sex="F")["serum_creatinine_mgdl"]


@bind("renal.creat.rise_after_gfr_fall",
      note="filtration held at 10% from t=0; creatinine at 24 h; patient matched to waikar2009 (G 1056 mg/day, SCr 0.8) "
           "and kept in water and electrolyte balance (the paper's constant distribution volume)")
def _(ctx, t):
    smp = ctx.get("fluid.gfr_drop", remaining=0.1, hours=24.0, waikar=True)
    c0, c24 = smp[0]["serum_creatinine_mgdl"], at(smp, 1440.0, "serum_creatinine_mgdl")
    return [100.0 * (c24 / c0 - 1.0), c24 - c0]


@bind("renal.creat.time_to_steady_state",
      note="filtration held at 50%; new steady state = value after 7 days; first time within 0.1 mg/dL of it; "
           "patient matched to waikar2009 and kept in water and electrolyte balance")
def _(ctx, t):
    smp = ctx.get("fluid.gfr_drop", remaining=0.5, hours=168.0, waikar=True)
    css = smp[-1]["serum_creatinine_mgdl"]
    for s in smp:
        if abs(s["serum_creatinine_mgdl"] - css) <= 0.1:
            return s["t_min"] / 60.0
    return float("nan")


# ------------------------------------------------------------------ saline and balanced crystalloid
@bind("renal.saline.lobo_response", note="2 L 0.9% saline over 1 h, fasting; totals over 6 h")
def _(ctx, t):
    smp = iv2l(ctx, "ns")
    uo, una = d0(smp, 360, "urine_output_ml_cumulative"), d0(smp, 360, "urine_na_mmol_cumulative")
    frac = 0.5 * (una / 308.0 + uo / 2000.0)
    return [frac, uo, una, collection_osm(smp, 0.0, 360.0)]


@bind("renal.saline.hb_dilution", note="largest Hb fall over 6 h after 2 L saline in 1 h")
def _(ctx, t):
    smp = iv2l(ctx, "ns")
    h0 = smp[0]["hb_gdl"]
    return 100.0 * (h0 - min(s["hb_gdl"] for s in smp)) / h0


def _reid(ctx, fluid):
    smp = iv2l(ctx, fluid)
    retained = d0(smp, 360, "body_weight_kg") / 2.0
    return [retained, d0(smp, 360, "urine_output_ml_cumulative"), d0(smp, 360, "urine_na_mmol_cumulative"),
            first_void_min(smp)]


@bind("renal.saline.reid_saline", note="2 L 0.9% saline over 1 h, fasting; first void at 300 mL bladder volume")
def _(ctx, t):
    return _reid(ctx, "ns")


@bind("renal.saline.reid_hartmann", note="2 L Hartmann's over 1 h, fasting; first void at 300 mL bladder volume")
def _(ctx, t):
    return _reid(ctx, "hartmann")


@bind("renal.saline.chowdhury_rbf",
      note="renal blood flow 60-90 min after start of 2 L over 1 h: saline >=3% below baseline, Plasma-Lyte not")
def _(ctx, t):
    def rel(fluid):
        smp = iv2l(ctx, fluid)
        r0 = smp[0]["renal_blood_flow_mlmin"]
        return float(np.mean([s["renal_blood_flow_mlmin"] for s in smp if 60 <= s["t_min"] <= 90])) / r0
    ns, pl = rel("ns"), rel("plasmalyte")
    return (ns <= 0.97 and pl > 0.97), f"RBF saline x{ns:.3f}, Plasma-Lyte x{pl:.3f} of baseline"


@bind("renal.saline.drummer_weight_halflife", note="2 L saline over 25 min on the usual diet; half-life of weight excess")
def _(ctx, t):
    smp = ctx.get("fluid.ivfluid", fluid="ns", ml=2000.0, minutes=25.0, hours=36.0, fasting=False)
    w0 = smp[0]["body_weight_kg"]
    peak = at(smp, 25.0, "body_weight_kg") - w0
    for s in smp:
        if s["t_min"] > 25.0 and s["body_weight_kg"] - w0 <= 0.5 * peak:
            return (s["t_min"] - 25.0) / 60.0
    return float("nan")


# ------------------------------------------------------------------ water
@bind("renal.water.pedersen_response", note="20 mL/kg water in 15 min after fasting; hourly collections",
      same_source=True)   # the renal vasopressin lags and floor were calibrated to this study (physio/fluid_renal.py)
def _(ctx, t):
    smp = ctx.get("fluid.water_load", ml_per_kg=20.0, minutes=15.0, hours=5.0)
    rates = [window_rate(smp, a, a + 60.0, "urine_output_ml_cumulative") for a in (0, 60, 120, 180, 240)]
    posm = float(np.mean([s["plasma_osm_mosm"] for s in smp if s["t_min"] <= 60]))
    return rates + [d0(smp, 240, "urine_output_ml_cumulative"), collection_osm(smp, 60.0, 120.0), posm]


@bind("renal.water.pedersen_adh", same_source=True)   # adh_floor and adh_renal_tau_on calibrated to it
def _(ctx, t):
    smp = ctx.get("fluid.water_load", ml_per_kg=20.0, minutes=15.0, hours=5.0)
    return [at(smp, x, "adh_pgml") for x in (0.0, 90.0, 270.0)]


@bind("renal.water.deprivation_12h", note="nothing by mouth 12 h, then 1 h collection",
      same_source=True)   # adh_hill calibrated to it
def _(ctx, t):
    return collection_osm(ctx.get("fluid.deprivation", hours=12.0, collect_h=1.0), 720.0, 780.0)


@bind("renal.adh.osmoregulation", note="3% saline 0.1 mL/kg/min for 2 h; least-squares slope of ADH on plasma osm")
def _(ctx, t):
    smp = ctx.get("fluid.hypertonic", fluid="hypertonic3", ml_kg_min=0.1, minutes=120.0)
    x = np.array([s["plasma_osm_mosm"] for s in smp])
    y = np.array([s["adh_pgml"] for s in smp])
    return float(np.polyfit(x, y, 1)[0])


# ------------------------------------------------------------------ RAAS
bind("renal.raas.pra_salt_replete_upright")(not_modelled("posture (upright) not modelled"))
bind("renal.raas.pra_salt_depleted_upright")(not_modelled("posture (upright) not modelled"))
bind("renal.raas.aldosterone_posture")(not_modelled("posture (upright) not modelled"))


@bind("renal.raas.aldosterone_normal", note="supine")
def _(ctx, t):
    return rest(ctx)["aldosterone_ngdl"]


def _salt(ctx, na):
    return ctx.get("fluid.salt_steady", na=na, days=10.0)


@bind("renal.raas.renin_salt_restriction", note="steady state after 10 days at 65 vs 203 mmol/day")
def _(ctx, t):
    return [_salt(ctx, 65.0)["renin_activity"] - _salt(ctx, 203.0)["renin_activity"]]


@bind("renal.raas.aldosterone_salt_restriction", note="steady state after 10 days at 65 vs 203 mmol/day")
def _(ctx, t):
    return [_salt(ctx, 65.0)["aldosterone_ngdl"] - _salt(ctx, 203.0)["aldosterone_ngdl"]]


# ------------------------------------------------------------------ natriuretic peptides
@bind("renal.np.bnp_normal")
def _(ctx, t):
    return rest(ctx)["bnp_pgml"]


@bind("renal.np.ntprobnp_normal")
def _(ctx, t):
    return rest(ctx)["ntprobnp_pgml"]


def _half_life(ctx, which, key):
    smp = ctx.get("fluid.np_decay", which=which, hours=8.0)
    base = smp[0]["_base"]
    ex0 = smp[0][key] - base
    for s in smp[1:]:
        if s[key] - base <= 0.5 * ex0:
            return s["t_min"]
    return float("nan")


@bind("renal.np.bnp_halflife", note="excess over baseline after doubling plasma BNP")
def _(ctx, t):
    return _half_life(ctx, "bnp", "bnp_pgml")


@bind("renal.np.ntprobnp_halflife", note="excess over baseline after doubling plasma NT-proBNP")
def _(ctx, t):
    return _half_life(ctx, "ntbnp", "ntprobnp_pgml")


@bind("renal.np.kidney_function", note="nephron mass 40% vs 100%, same heart, after 48 h: both peptides higher")
def _(ctx, t):
    n = rest(ctx, settle_h=48.0)
    c = rest(ctx, nephron_frac=0.4, settle_h=48.0)
    ok = c["bnp_pgml"] > 1.05 * n["bnp_pgml"] and c["ntprobnp_pgml"] > 1.05 * n["ntprobnp_pgml"]
    return ok, (f"BNP {n['bnp_pgml']:.1f}->{c['bnp_pgml']:.1f}, NT-proBNP {n['ntprobnp_pgml']:.1f}->"
                f"{c['ntprobnp_pgml']:.1f} pg/mL (GFR {n['gfr_mlmin']:.0f}->{c['gfr_mlmin']:.0f})")


# ------------------------------------------------------------------ sodium balance
def _step(ctx):
    smp = ctx.get("fluid.salt_step", na_from=100.0, na_to=200.0, days=7.0)
    ts = np.array([s["t_min"] for s in smp])
    cum = np.array([s["urine_na_mmol_cumulative"] for s in smp])
    return smp, ts, cum


def _rate0(ts, cum):
    """Urinary Na rate (mmol/day) over the first 2 h, before the new intake has any effect."""
    i = int(np.searchsorted(ts, 120.0))
    return (cum[i] - cum[0]) / ((ts[i] - ts[0]) / 1440.0)


@bind("renal.na.halftime",
      note="intake 100->200 mmol/day; time for the 2-h urinary Na rate to cover half the step "
           "(final rate = 2 x initial rate, as absorbed intake doubles)")
def _(ctx, t):
    smp, ts, cum = _step(ctx)
    r0 = _rate0(ts, cum)
    r1 = 2.0 * r0
    for i in range(4, len(ts)):
        rate = (cum[i] - cum[i - 4]) / ((ts[i] - ts[i - 4]) / 1440.0)
        if rate >= r0 + 0.5 * (r1 - r0):
            return (ts[i] - 60.0) / 60.0      # centre of the 2-h window
    return float("nan")


@bind("renal.na.days_to_balance", note="intake 100->200 mmol/day; first time trailing 24-h urinary Na covers 90% of the step")
def _(ctx, t):
    smp, ts, cum = _step(ctx)
    r0 = _rate0(ts, cum)
    r1 = 2.0 * r0
    for i, tt in enumerate(ts):
        if tt < 1440.0:
            continue
        day = cum[i] - float(np.interp(tt - 1440.0, ts, cum))
        if day >= r0 + 0.9 * (r1 - r0):
            return tt / 1440.0
    return float("nan")


@bind("renal.na.heer2000_plasma_volume", note="plasma volume at 550 vs 50 mmol/day steady state (reference level assumed)")
def _(ctx, t):
    return [_salt(ctx, 550.0)["plasma_volume_ml"] - _salt(ctx, 50.0)["plasma_volume_ml"]]


# ------------------------------------------------------------------ heart failure (disease module not built)
for _tid in ("renal.hf.cvp_wrf_admission", "renal.hf.cvp_threshold", "renal.hf.urine_na_threshold"):
    bind(_tid)(not_modelled("heart-failure disease module not built"))
