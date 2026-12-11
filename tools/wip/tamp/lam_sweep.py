"""Acute tamponade vs pericardial stiffness: effusion volume at a 35% fall in cardiac output, and at sac pressures
of 15 and 30 mmHg (acute anchors: 100-200 mL reaches 30 mmHg, Shabetai 2004; ~250 mL of acute bleeding causes
tamponade, ASE 2013)."""
import numpy as np
from physio import cv_core as cv
from validation.experiments.cv import reference_sim, measure

F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}


def state(lam, ml):
    s = reference_sim(1)
    s.set_param("peri_lam", lam)
    s.set_param("peri_veff", ml)
    s.settle(60.0)
    o = measure(s, 30.0)
    r = s.run(10.0, wave_every=20)
    o["tp"] = float(r.wave[:, F["p_peri"]].mean())
    return o


print("lambda  | rest TP  CO   | mL@TP15 mL@TP30 | mL@CO-35%: TP   RAP  PAD  PCWP  SBP  HR")
for lam in (0.01827, 0.025, 0.03, 0.04, 0.05):
    base = state(lam, 0.0)
    ml, v15, v30, hit = 0.0, None, None, None
    while ml < 1500.0 and (hit is None or v30 is None):
        ml += 25.0
        o = state(lam, ml)
        if v15 is None and o["tp"] >= 15.0:
            v15 = ml
        if v30 is None and o["tp"] >= 30.0:
            v30 = ml
        if hit is None and o["co_lpm"] <= 0.65 * base["co_lpm"]:
            hit = (ml, o)
        if o["co_lpm"] < 0.25 * base["co_lpm"]:
            break
    h = hit[1] if hit else {}
    print(f"{lam:.5f} | {base['tp']:5.1f} {base['co_lpm']:5.2f} | {v15!s:>6} {v30!s:>6} | {hit[0] if hit else None!s:>5}: "
          f"{h.get('tp', np.nan):5.1f} {h.get('rap_mean_mmhg', np.nan):5.1f} {h.get('padp_mmhg', np.nan):5.1f} "
          f"{h.get('pcwp_mmhg', np.nan):5.1f} {h.get('sbp_mmhg', np.nan):5.0f} {h.get('hr_bpm', np.nan):4.0f}", flush=True)
