"""Bindings for drug targets (pharmacology_*.yaml and drug-response targets in other files)."""
from __future__ import annotations

import numpy as np

from physio.drugs.formulary import FORMULARY
from physio.drugs.pk import PK

from ..experiments.fluid import at
from ..registry import bind


def _pk_profile(name: str, dose: float, route: str = "iv", hours: float = 24.0, dt_h: float = 1.0 / 60.0):
    """Plasma concentration time course of one dose in the 70 kg reference adult with normal kidneys."""
    from physio.drugs.pk import DrugState
    pk = PK(FORMULARY[name].pk, 70.0)
    st = DrugState()
    pk.bolus(st, dose, route)
    ts, cs = [0.0], [pk.cp(st)]
    for i in range(int(hours / dt_h)):
        pk.step(st, dt_h)
        ts.append((i + 1) * dt_h)
        cs.append(pk.cp(st))
    return np.array(ts), np.array(cs), st


def terminal_half_life(name: str, dose: float = 40.0) -> float:
    """Half-life from the log-linear fit of the last decade of concentration (sampling 4-12 h)."""
    t, c, _ = _pk_profile(name, dose, hours=12.0)
    sel = (t >= 4.0) & (c > 0)
    return float(np.log(2.0) / -np.polyfit(t[sel], np.log(c[sel]), 1)[0])


@bind("pharm.furosemide.half_life", note="terminal phase 4-12 h after 40 mg IV (PK model only)")
def _(ctx, t):
    return terminal_half_life("furosemide")


@bind("pharm.furosemide.oral_bioavailability", note="AUC oral / AUC IV over 24 h, 40 mg")
def _(ctx, t):
    ti, ci, _ = _pk_profile("furosemide", 40.0, "iv")
    to, co, _ = _pk_profile("furosemide", 40.0, "oral")
    return 100.0 * float(np.trapezoid(co, to) / np.trapezoid(ci, ti))


@bind("pharm.furosemide_iv.onset",
      note="first minute after a 40 mg IV bolus at which urine flow exceeds twice the pre-dose rate")
def _(ctx, t):
    smp = ctx.get("drug.furosemide", dose_mg=40.0, route="iv", hours=1.0, every=1.0)
    base = smp[1].get("uflow_ml_min") if len(smp) > 1 else None
    pre = ctx.get("drug.furosemide", dose_mg=0.0, hours=1.0, every=1.0)
    u0 = np.mean([s["uflow_ml_min"] for s in pre[1:]])
    for s in smp[1:]:
        if s["uflow_ml_min"] > 2.0 * u0:
            return float(s["t_min"])
    return float("nan")


@bind("pharm.furosemide_iv.healthy_40mg_8h",
      note="40 mg IV bolus; urine replaced volume-for-volume with IV 0.9% saline (composition not given in the "
           "source; saline keeps the subject sodium-replete as the target notes assume)")
def _(ctx, t):
    smp = ctx.get("drug.furosemide", dose_mg=40.0, route="iv", hours=8.0, replace="ns")
    return [at(smp, 480.0, "urine_output_ml_cumulative") - smp[0]["urine_output_ml_cumulative"],
            at(smp, 480.0, "urine_na_mmol_cumulative") - smp[0]["urine_na_mmol_cumulative"]]


@bind("fluidk.diuretic.furosemide40_oral_4h",
      note="40 mg oral at t=0, usual diet and drinking continue (the source does not state intake)")
def _(ctx, t):
    smp = ctx.get("drug.furosemide", dose_mg=40.0, route="oral", hours=4.0)
    return [at(smp, 240.0, "hb_gdl"), at(smp, 240.0, "hct_pct"),
            at(smp, 240.0, "urine_output_ml_cumulative") - smp[0]["urine_output_ml_cumulative"]]
