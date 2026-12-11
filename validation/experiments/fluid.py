"""Experiments on the multi-rate patient (CV core + body-fluid/kidney layer).

Each experiment follows the protocol of the cited study as closely as the model allows; the
docstring says where it departs. Experiments return either a dict of observables or a list of
samples (dicts with ``t_min``); bindings derive the target quantities.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from physio.fluid_renal import FluidRenal
from physio.patient import Patient, PatientSpec

from ..registry import experiment

MALE = PatientSpec()                                                   # 40 y, 70 kg, 175 cm
FEMALE = PatientSpec(sex="F", weight_kg=60.0, height_cm=163.0, hct=0.40)
SPECS = {"M": MALE, "F": FEMALE}
VOID_ML = 300.0  # calibrated: typical voided volume 250-400 mL (textbook); a void happens when the bladder reaches it
FASTING = dict(po_water_ml_min=0.0, po_na_mmol_min=0.0, po_k_mmol_min=0.0, po_cl_mmol_min=0.0,
               po_mg_mmol_min=0.0)
_SNAPS: dict = {}


def make_patient(ctx, sex: str = "M", age: float | None = None, nephron_frac: float = 1.0,
                 overrides: tuple = (), drugs: bool = False) -> Patient:
    """A settled reference patient (cached snapshot per seed/spec). `overrides` = ((param, value), ...)
    for FluidRenal parameters, to match a published protocol's patient. drugs=True adds the drug layer
    (physio/drugs, formulary in physio/drugs/formulary.py)."""
    spec = SPECS[sex] if age is None else dataclasses.replace(SPECS[sex], age=age)
    key = (ctx.seed, repr(spec), nephron_frac, overrides, drugs)

    def build() -> Patient:
        pt = Patient(spec=spec, seed=ctx.seed).add(FluidRenal(nephron_frac=nephron_frac, overrides=dict(overrides)))
        if drugs:
            from physio.drugs import Drugs
            from physio.drugs.formulary import FORMULARY, TARGETS
            pt.add(Drugs(FORMULARY, TARGETS))
        return pt

    if key not in _SNAPS:
        pt = build().initialise()
        pt.advance(1800, mode="fast")
        _SNAPS[key] = pt.snapshot()
    pt = build()
    pt.restore(_SNAPS[key])
    return pt


# Waikar & Bonventre's modelled patient without CKD (waikar2009, Methods): creatinine generation
# 1056 mg/day and serum creatinine 0.8 mg/dL, i.e. creatinine clearance 91.7 mL/min. Our reference
# man makes more creatinine (22 mg/kg/day, target renal.creat.generation_male) and clears ~132 mL/min,
# so their creatinine-kinetics results are checked on a patient matched to their assumptions.
WAIKAR = dict(overrides=(("cr_gen_mg_kg_day_male", 1056.0 / MALE.weight_kg),),
              clearance_ml_min=1056.0 / 0.8 / 14.4)


def setsig(**kw):
    return lambda pt: pt.signals.update(kw)


def clearsig(*keys):
    def fn(pt):
        for k in keys:
            pt.signals.pop(k, None)
    return fn


def run(pt: Patient, minutes: float, events=(), every: float = 10.0, coarse: bool = False) -> list[dict]:
    """Advance `minutes`, applying events [(t_min, fn(pt))]; sample observe() every `every` min.
    coarse=True uses 60 s slow steps (multi-day protocols)."""
    if coarse:
        pt.dt_slow = 60.0
    evs = sorted(events, key=lambda e: e[0])
    i, t = 0, 0.0
    out = [dict(pt.observe(), t_min=0.0)]
    while True:
        while i < len(evs) and evs[i][0] <= t + 1e-9:
            evs[i][1](pt)
            i += 1
        if t >= minutes - 1e-9:
            break
        nxt = min((math.floor(t / every + 1e-9) + 1) * every, minutes, evs[i][0] if i < len(evs) else math.inf)
        pt.advance((nxt - t) * 60.0, mode="fast")
        t = nxt
        if abs(t / every - round(t / every)) < 1e-6 or t >= minutes - 1e-9:
            out.append(dict(pt.observe(), t_min=t))
    pt.dt_slow = 10.0
    return out


def at(samples: list[dict], t_min: float, key: str) -> float:
    ts = [s["t_min"] for s in samples]
    return float(np.interp(t_min, ts, [s[key] for s in samples]))


def window_rate(samples, t0: float, t1: float, key: str) -> float:
    """Change in a cumulative quantity per hour over [t0, t1] min (a timed collection)."""
    return (at(samples, t1, key) - at(samples, t0, key)) / ((t1 - t0) / 60.0)


def collection_osm(samples, t0: float, t1: float) -> float:
    """Osmolality of urine collected over [t0, t1] min (mOsm per litre of urine)."""
    dv = at(samples, t1, "urine_output_ml_cumulative") - at(samples, t0, "urine_output_ml_cumulative")
    dosm = at(samples, t1, "urine_osmoles_cumulative") - at(samples, t0, "urine_osmoles_cumulative")
    return dosm / (dv / 1000.0) if dv > 0 else float("nan")


def first_void_min(samples) -> float:
    u0 = samples[0]["urine_output_ml_cumulative"]
    for s in samples:
        if s["urine_output_ml_cumulative"] - u0 >= VOID_ML:
            return s["t_min"]
    return float("nan")


def diet(na_mmol_day: float) -> dict:
    """Oral NaCl intake at `na_mmol_day` (chloride moves with sodium; other intake unchanged)."""
    p = FluidRenal().P
    return dict(po_na_mmol_min=na_mmol_day / 1440.0,
                po_cl_mmol_min=(p["diet_cl_mmol_day"] + na_mmol_day - p["diet_na_mmol_day"]) / 1440.0)


# ---------------------------------------------------------------------------------- experiments
@experiment("fluid.rest")
def rest(ctx, sex: str = "M", age: float | None = None, nephron_frac: float = 1.0, settle_h: float = 1.0,
         full_s: float = 0.0) -> dict:
    """Reference patient at rest on the default hospital diet (`settle_h` h after settling), then
    `full_s` seconds at beat-level fidelity (for haemodynamic means)."""
    pt = make_patient(ctx, sex, age, nephron_frac)
    pt.advance(settle_h * 3600.0, mode="fast")
    if full_s > 0:
        pt.advance(full_s, mode="full")
    o = pt.observe()
    fr = pt.module("fluid_renal")
    s, L, sp = fr.s, fr.s["L"], pt.spec
    w = sp.weight_kg
    o.update(
        tbw_ml_kg=fr.tbw() / w,
        ecf_fraction_tbw=fr.ecf() / fr.tbw(),
        plasma_fraction_ecf=s["v_plasma"] / fr.ecf(),
        blood_volume_ml_kg=pt.blood_volume() / w,
        gfr_ml_min_173=L["gfr"] * 1.73 / sp.bsa_m2,
        rbf_fraction_co_pct=100.0 * o["renal_blood_flow_mlmin"] / (o["co_lpm"] * 1000.0),
        k_distal_delivery_pct=100.0 * L["dk"] / L["f_k"],
        k_ecf_share_pct=100.0 * s["k_ecf"] / (s["k_ecf"] + s["k_icf"]),
        cr_gen_mg_kg_day=s["cr_gen"] * 1440.0 / w,
    )
    return o


@experiment("fluid.ivfluid")
def ivfluid(ctx, fluid: str = "ns", ml: float = 2000.0, minutes: float = 60.0, hours: float = 6.0,
            fasting: bool = True) -> list[dict]:
    """IV infusion of `ml` of a named fluid over `minutes` (healthy volunteer, nil by mouth if fasting)."""
    pt = make_patient(ctx)
    start = dict(FASTING) if fasting else {}
    start[f"iv_{fluid}_ml_min"] = ml / minutes
    ev = [(0.0, setsig(**start)), (minutes, clearsig(f"iv_{fluid}_ml_min"))]
    return run(pt, hours * 60.0, ev, every=5.0)


@experiment("fluid.water_load")
def water_load(ctx, ml_per_kg: float = 20.0, minutes: float = 15.0, hours: float = 5.0) -> list[dict]:
    """Oral water load drunk over `minutes` after fasting from food and drink (Pedersen protocol)."""
    pt = make_patient(ctx)
    ml = ml_per_kg * pt.spec.weight_kg
    ev = [(0.0, setsig(**FASTING)), (0.0, setsig(po_water_ml_min=ml / minutes)),
          (minutes, setsig(po_water_ml_min=0.0))]
    return run(pt, hours * 60.0, ev, every=5.0)


@experiment("fluid.deprivation")
def deprivation(ctx, hours: float = 12.0, collect_h: float = 1.0) -> list[dict]:
    """Nothing by mouth (food or fluid) for `hours`, then a timed urine collection."""
    pt = make_patient(ctx)
    return run(pt, (hours + collect_h) * 60.0, [(0.0, setsig(**FASTING))], every=30.0)


@experiment("fluid.hypertonic")
def hypertonic(ctx, fluid: str = "hypertonic3", ml_kg_min: float = 0.1, minutes: float = 120.0) -> list[dict]:
    """Hypertonic saline infusion (osmotic stimulation of vasopressin)."""
    pt = make_patient(ctx)
    ev = [(0.0, setsig(**FASTING, **{f"iv_{fluid}_ml_min": ml_kg_min * pt.spec.weight_kg}))]
    return run(pt, minutes, ev, every=10.0)


@experiment("fluid.salt_steady")
def salt_steady(ctx, na: float = 100.0, days: float = 10.0) -> dict:
    """Steady state after `days` on an oral sodium intake of `na` mmol/day (from the 100 mmol/day baseline)."""
    pt = make_patient(ctx)
    smp = run(pt, days * 1440.0, [(0.0, setsig(**diet(na)))], every=360.0, coarse=True)
    o = dict(smp[-1])
    o["start"] = smp[0]
    return o


@experiment("fluid.salt_step")
def salt_step(ctx, na_from: float = 100.0, na_to: float = 200.0, days: float = 7.0) -> list[dict]:
    """Step change in oral sodium intake, then held constant."""
    if na_from != FluidRenal().P["diet_na_mmol_day"]:
        raise NotImplementedError("step must start from the calibrated diet")
    pt = make_patient(ctx)
    return run(pt, days * 1440.0, [(0.0, setsig(**diet(na_to)))], every=30.0, coarse=True)


BALANCE_KEYS = (("po_water_ml_min", "urine_output_ml_cumulative", "diet_water_ml_day", None),
                ("po_na_mmol_min", "urine_na_mmol_cumulative", "diet_na_mmol_day", "gut_na_loss_frac"),
                ("po_cl_mmol_min", "urine_cl_mmol_cumulative", "diet_cl_mmol_day", "gut_na_loss_frac"),
                ("po_k_mmol_min", "urine_k_mmol_cumulative", "diet_k_mmol_day", "stool_k_frac"))


def balance_events(pt: Patient, minutes: float, every: float = 60.0) -> list:
    """Events that keep the patient in water and electrolyte balance (a 'keep even' fluid plan): each `every` min
    the oral intake of water, Na, Cl and K is set to the diet plus the change in urinary loss rate over the last
    interval against the first interval, so body water and electrolyte content stay near baseline. The absorbed
    fraction of each intake is accounted for; intake never goes below zero."""
    P = pt.module("fluid_renal").P
    last, base = {"o": pt.observe()}, {}

    def fn(pt):
        o = pt.observe()
        sig = {}
        for sig_key, cum_key, diet_key, loss_key in BALANCE_KEYS:
            rate = (o[cum_key] - last["o"][cum_key]) / every
            base.setdefault(cum_key, rate)
            absorbed = 1.0 - (P[loss_key] if loss_key else 0.0)
            sig[sig_key] = max(P[diet_key] / 1440.0 + (rate - base[cum_key]) / absorbed, 0.0)
        pt.signals.update(sig)
        last["o"] = o
    return [(t, fn) for t in np.arange(every, minutes, every)]


def clearance_clamp(start: float, minutes: float, remaining: float, every: float = 5.0) -> list:
    """Hold filtration at `remaining` x its value just before `start`: the targets define a fixed fall in
    creatinine clearance (secretion scales with filtration here). A cut in filtration capacity alone (gfr_mult) is
    partly undone within the hour by tubuloglomerular feedback (10% -> about 14%), so the multiplier is re-scaled
    every `every` min."""
    st = {}

    def fn(pt):
        g = pt.observe()["gfr_mlmin"]
        if "g0" not in st:
            st["g0"], st["m"] = g, remaining
        else:
            st["m"] *= remaining * st["g0"] / max(g, 1e-6)
        pt.signals["gfr_mult"] = st["m"]
    return [(t, fn) for t in np.arange(start, minutes, every)]


@experiment("fluid.gfr_drop")
def gfr_drop(ctx, remaining: float = 0.1, hours: float = 72.0, waikar: bool = False) -> list[dict]:
    """Sudden sustained fall of filtration to `remaining` x baseline (creatinine kinetics).
    waikar=True: patient matched to waikar2009's no-CKD assumptions (see WAIKAR), including its fixed clearance
    fall (clearance_clamp) and constant distribution volume: a baseline hour first, then intake matched hourly to
    urinary losses (balance_events), because with less filtration the model's kidney retains salt and water and
    the growing ECF dilutes creatinine (known-limits register)."""
    if not waikar:
        pt = make_patient(ctx)
        return run(pt, hours * 60.0, [(0.0, setsig(gfr_mult=remaining))], every=30.0, coarse=True)
    probe = make_patient(ctx, overrides=WAIKAR["overrides"])
    cl0 = probe.observe()["gfr_mlmin"] * (1.0 + probe.module("fluid_renal").P["cr_secretion"])
    nf = WAIKAR["clearance_ml_min"] / cl0
    pt = make_patient(ctx, nephron_frac=nf, overrides=WAIKAR["overrides"])   # starts at creatinine steady state
    minutes = hours * 60.0 + 60.0
    smp = run(pt, minutes, clearance_clamp(60.0, minutes, remaining) + balance_events(pt, minutes), every=30.0,
              coarse=True)
    out = [dict(s, t_min=s["t_min"] - 60.0) for s in smp if s["t_min"] >= 60.0 - 1e-9]
    return out


@experiment("fluid.k_free")
def k_free(ctx, days: float = 7.0) -> list[dict]:
    """Potassium-free diet: total-body K deficit vs serum K."""
    pt = make_patient(ctx)
    fr = pt.module("fluid_renal")
    smp = run(pt, days * 1440.0, [(0.0, setsig(po_k_mmol_min=0.0))], every=720.0, coarse=True)
    smp[-1]["_k_total"] = fr.s["k_ecf"] + fr.s["k_icf"]
    return smp


@experiment("fluid.k_total0")
def k_total0(ctx) -> float:
    fr = make_patient(ctx).module("fluid_renal")
    return fr.s["k_ecf"] + fr.s["k_icf"]


@experiment("fluid.np_decay")
def np_decay(ctx, which: str = "bnp", hours: float = 6.0) -> list[dict]:
    """Double a natriuretic peptide's plasma level at t=0 and follow its return (clearance kinetics)."""
    pt = make_patient(ctx)
    fr = pt.module("fluid_renal")
    base = fr.s[which]
    fr.s[which] = 2.0 * base
    smp = run(pt, hours * 60.0, (), every=2.0)
    for s in smp:
        s["_base"] = base
    return smp


@experiment("fluid.autoreg")
def autoreg(ctx, mult: float) -> dict:
    """Change systemic arteriolar tone (splanchnic + other beds) by `mult` to move renal perfusion
    pressure; renal flow and GFR after 20 min. Baroreflex effectors held at their resting values (open loop):
    the target describes the kidney's own (myogenic and tubuloglomerular) autoregulation, which perfusion-clamp
    studies measure with renal pressure set mechanically, and with the reflex closed the sweep cannot raise renal
    perfusion pressure past about 115 mmHg."""
    pt = make_patient(ctx)
    pt.set_abs("br_on", 0.0, "experiment")
    pt.set_effect("spl_ra", "experiment", mult)
    pt.set_effect("oth_ra", "experiment", mult)
    pt.advance(1200, mode="fast")
    o = pt.observe()
    o["rpp"] = pt.module("fluid_renal").s["L"]["rpp"]
    return o


@experiment("fluid.hemorrhage")
def hemorrhage(ctx, aliquots: tuple = (333.0,), aliquot_s: float = 161.0, stage_min: float = 5.0,
               scale_to_bv: float | None = None) -> list[dict]:
    """Staged whole-blood removal on the full patient (circulation + fluid shifts), beat-level mode.
    Each aliquot is removed at a constant rate over `aliquot_s`, then a `stage_min` stage follows.
    scale_to_bv: protocol subject's blood volume (mL); aliquots are scaled to the same fraction of ours.
    Samples every 30 s with t_min."""
    pt = make_patient(ctx)
    fr = pt.module("fluid_renal")
    k = pt.blood_volume() / scale_to_bv if scale_to_bv else 1.0
    pt.advance(60.0, mode="full")
    out = [dict(pt.observe(), t_min=0.0, removed_ml=0.0)]
    t, removed = 0.0, 0.0
    for a in aliquots:
        ml = a * k
        n = max(int(aliquot_s / 10.0), 1)
        for _ in range(n):
            fr.bleed(pt, ml / n)
            removed += ml / n
            pt.advance(aliquot_s / n, mode="full")
            t += aliquot_s / n / 60.0
        for _ in range(int(stage_min * 2)):
            pt.advance(30.0, mode="full")
            t += 0.5
            out.append(dict(pt.observe(), t_min=t, removed_ml=removed))
    return out


@experiment("fluid.lv_failure")
def lv_failure(ctx, m_elv: float = 0.35, hours: float = 6.0) -> list[dict]:
    """Acute loss of LV contractility (multiplier on LV elastance) on the full patient; hourly samples."""
    pt = make_patient(ctx)
    pt.set_effect("m_elv", "experiment", m_elv)
    return run(pt, hours * 60.0, every=60.0)


# ---------------------------------------------------------------------------------------------- drugs
@experiment("drug.furosemide")
def furosemide(ctx, dose_mg: float = 40.0, route: str = "iv", infusion_mg_h: float = 0.0, load_mg: float = 0.0,
               hours: float = 8.0, replace: str = "", fasting: bool = False, every: float = 10.0) -> list[dict]:
    """Furosemide on the full patient. Either a bolus (`dose_mg` by `route`) or a loading bolus `load_mg` IV
    followed by a constant infusion `infusion_mg_h` for the whole run. replace="ns" replaces urine losses
    volume-for-volume with IV 0.9% saline (servo, updated each minute; the cited protocols replaced losses
    with 'an equal volume of fluid' without giving its composition), replace="water" with oral water.
    Samples every `every` min include the urinary furosemide excretion rate (ug/min) and the sodium
    excretion rate (mmol/min) over the preceding interval."""
    pt = make_patient(ctx, drugs=True)
    dr = pt.module("drugs")
    if fasting:
        pt.signals.update(FASTING)
    if infusion_mg_h > 0:
        if load_mg > 0:
            dr.give(pt, "furosemide", load_mg, "iv")
        dr.infuse(pt, "furosemide", infusion_mg_h)
    elif dose_mg > 0:
        dr.give(pt, "furosemide", dose_mg, route)
    out = []
    prev = None
    t = 0.0
    while True:
        o = pt.observe()
        cum_f = o.get("drug_furosemide_urine_cum", 0.0)
        smp = dict(o, t_min=t)
        if prev is not None:
            dt = t - prev["t_min"]
            smp["furosemide_er_ugmin"] = 1000.0 * (cum_f - prev["_cum_f"]) / dt
            smp["una_mmol_min"] = (o["urine_na_mmol_cumulative"] - prev["urine_na_mmol_cumulative"]) / dt
            smp["uflow_ml_min"] = (o["urine_output_ml_cumulative"] - prev["urine_output_ml_cumulative"]) / dt
        smp["_cum_f"] = cum_f
        if abs(t / every - round(t / every)) < 1e-6 or t == 0.0:
            out.append(smp)
            prev = smp
        if t >= hours * 60.0 - 1e-9:
            break
        if replace:
            rate = max(o.get("urine_output_mlh", 0.0), 0.0) / 60.0
            key = "iv_ns_ml_min" if replace == "ns" else "po_water_ml_min"
            pt.signals[key] = rate
        pt.advance(60.0, mode="fast")
        t += 1.0
    return out
