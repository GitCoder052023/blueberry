"""Bindings for rhythm and ECG targets (validation/targets/ecg_coronary_labs.yaml, rhythm_ecg.*)."""
from __future__ import annotations

import numpy as np

from ..registry import bind


@bind("rhythm_ecg.interval.pr_normal", note="resting 12-lead, median PR over 10 s")
def _(ctx, t):
    return ctx.get("ecg.rest")["pr_ms"]


@bind("rhythm_ecg.interval.qrs_normal_men", note="resting 12-lead, median QRS over 10 s")
def _(ctx, t):
    return ctx.get("ecg.rest")["qrs_ms"]


@bind("rhythm_ecg.interval.qtc_normal_men",
      note="resting 12-lead, Bazett QTc (source states no formula; Bazett is the electrocardiograph default)")
def _(ctx, t):
    return ctx.get("ecg.rest")["qtc_bazett_ms"]


@bind("rhythm_ecg.interval.qtc_normal_women",
      note="resting 12-lead with the female QT offset (circulation is not sex-specific, bible L9), Bazett QTc")
def _(ctx, t):
    return ctx.get("ecg.rest", sex="F")["qtc_bazett_ms"]


@bind("rhythm_ecg.axis.qrs_frontal_normal", note="net QRS areas of leads I and aVF")
def _(ctx, t):
    return ctx.get("ecg.rest")["qrs_axis_deg"]


@bind("rhythm_ecg.qtc.bazett_vs_fridericia",
      note="atrial pacing 60-120 bpm, QT adapted: Bazett QTc must rise with rate and Fridericia QTc fall slightly")
def _(ctx, t):
    r = ctx.get("ecg.qt_rate_sweep")
    hr = r["hr"]
    sb = np.polyfit(hr, r["qtc_b"], 1)[0]
    sf = np.polyfit(hr, r["qtc_f"], 1)[0]
    ok = sb > 0.0 and sf < 0.0 and abs(sf) < sb
    return ok, (f"QTc slope vs HR: Bazett {sb:+.2f} ms/bpm, Fridericia {sf:+.2f} ms/bpm "
                f"(Bazett {r['qtc_b'][0]:.0f}->{r['qtc_b'][-1]:.0f}, Fridericia {r['qtc_f'][0]:.0f}->{r['qtc_f'][-1]:.0f} ms "
                f"from {hr[0]:.0f} to {hr[-1]:.0f} bpm)")


@bind("rhythm_ecg.av_block.complete_junctional_escape_rate", note="complete AV block, junctional escape, 60 s",
      same_source=True)
def _(ctx, t):
    return ctx.get("ecg.chb", site=0)["hr_bpm"]


@bind("rhythm_ecg.av_block.complete_ventricular_escape_rate", note="complete AV block, ventricular escape, 60 s",
      same_source=True)
def _(ctx, t):
    return ctx.get("ecg.chb", site=1)["hr_bpm"]


def _cycles(f: dict) -> list[np.ndarray]:
    """PR sequences (ms) of the conducted runs between two blocked P waves (complete runs only)."""
    out, cur, started = [], [], False
    for ok, pr in zip(f["conducted"], f["pr_ms"]):
        if not ok:
            if started and cur:
                out.append(np.array(cur))
            cur, started = [], True
        elif started:
            cur.append(pr)
    return out


@bind("rhythm_ecg.av_block.mobitz_i", note="AV-nodal disease at the resting sinus rate; PR of each conducted "
      "run between dropped P waves")
def _(ctx, t):
    f = ctx.get("ecg.second_degree_block", site="node")
    cyc = [c for c in _cycles(f) if c.size >= 2]
    n_drop = int((~f["conducted"]).sum())
    prog = [bool(np.all(np.diff(c) > 0.5)) for c in cyc]
    narrow = bool(np.nanmax(f["qrs_ms"]) <= 120.0) if f["conducted"].any() else False
    ok = n_drop >= 2 and len(cyc) >= 1 and all(prog) and narrow
    ex = ", ".join(f"{v:.0f}" for v in cyc[0]) if cyc else "none"
    return ok, (f"{n_drop} dropped P waves, {sum(prog)}/{len(cyc)} runs with PR rising beat by beat "
                f"(first run, ms: {ex} then a dropped P); QRS max {np.nanmax(f['qrs_ms']):.0f} ms; "
                f"setting {f['setting']}")


@bind("rhythm_ecg.av_block.mobitz_ii", note="His-Purkinje refractoriness near the sinus cycle; PR before and "
      "after each dropped P wave")
def _(ctx, t):
    f = ctx.get("ecg.second_degree_block", site="infranodal")
    c, pr = f["conducted"], f["pr_ms"]
    jumps = [abs(pr[i + 1] - pr[i - 1]) for i in range(1, len(c) - 1) if not c[i] and c[i - 1] and c[i + 1]]
    n_drop = int((~c).sum())
    spread = float(np.nanmax(pr) - np.nanmin(pr)) if c.any() else float("nan")
    ok = n_drop >= 2 and len(jumps) >= 1 and max(jumps) <= 5.0 and spread <= 10.0
    return ok, (f"{n_drop} dropped P waves; PR after minus before a drop up to "
                f"{max(jumps) if jumps else float('nan'):.1f} ms; PR range {spread:.1f} ms over conducted beats; "
                f"setting {f['setting']}")


@bind("rhythm_ecg.af.rapid_ventricular_rate", note="untreated AF onset in the resting reference patient, "
      "mean ventricular rate over minute 5")
def _(ctx, t):
    return ctx.get("ecg.af_onset")["hr_bpm"]


@bind("rhythm_ecg.electrolyte.hypokalaemia_u_wave", same_source=True,
      note="one resting record drawn noise-free at K 4.2, 3.5, 3.0 and 2.6 mmol/L; U/T = the larger of the U-to-T "
           "peak ratios in V2 and V3. Pass = U/T rises and the V3 T wave shrinks at each step down, U stays below T "
           "at 3.0 and exceeds it at 2.6. Same-source: the U growth was calibrated to this rule (physio/ecg.py)")
def _(ctx, t):
    o = ctx.get("ecg.potassium_low")
    ks = sorted(o, reverse=True)
    r = [o[k]["u_over_t"] for k in ks]
    tv3 = [o[k]["t_V3_mv"] for k in ks]
    ok = (all(a < b for a, b in zip(r, r[1:])) and all(a > b for a, b in zip(tv3, tv3[1:]))
          and o[3.0]["u_over_t"] < 1.0 < o[2.6]["u_over_t"])
    return ok, ("K " + ", ".join(f"{k:g}" for k in ks) + " mmol/L: U/T " + ", ".join(f"{x:.2f}" for x in r)
                + "; T(V3) " + ", ".join(f"{x:.2f}" for x in tv3) + " mV; QT "
                + ", ".join(f"{o[k]['qt_ms']:.0f}" for k in ks) + " ms")

