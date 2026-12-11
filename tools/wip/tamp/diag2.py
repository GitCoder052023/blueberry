"""Diagnose the pulsus mechanism: per-beat LV/RV end-diastolic volume and systolic pressure against pleural pressure."""
import numpy as np
from physio import cv_core as cv
from validation.experiments.cv import reference_sim, resp_pulsus

def run(eff, **over):
    s = reference_sim(1)
    for k, v in over.items():
        s.set_param(k, v)
    s.set_param("peri_veff", eff)
    s.settle(60.0)
    r = s.run(60.0, wave_every=10)
    b = r.beats
    pit = b[:, cv.B_PIT_MEAN]
    w = r.wave
    names = cv.WAVE_FIELDS
    pp = w[:, names.index("p_peri")]
    pi = w[:, names.index("p_it")]
    ins = pit < np.median(pit)
    def sw(col):  # mean per-breath swing (max-min) of a beat quantity
        period = 60.0 / s.get_param("resp_rate")
        idx = np.floor(b[:, cv.B_T_ONSET] / period).astype(int)
        v = [b[idx == k, col].max() - b[idx == k, col].min() for k in np.unique(idx)[1:-1] if (idx == k).sum() >= 2]
        return float(np.mean(v))
    # transmission of pleural pressure to the pericardial space (absolute): regression slope of (p_peri + p_it) on p_it
    slope = np.polyfit(pi, pp + pi, 1)[0]
    o = dict(eff=eff, hr=60.0 / b[:, cv.B_RR].mean(), sbp=b[:, cv.B_SBP].mean(), pulsus=resp_pulsus(r, s.get_param("resp_rate")),
             lvedv_swing=sw(cv.B_EDV_LV), rvedv_swing=sw(cv.B_EDV_RV),
             lvedv_ins_minus_exp=b[ins, cv.B_EDV_LV].mean() - b[~ins, cv.B_EDV_LV].mean(),
             rvedv_ins_minus_exp=b[ins, cv.B_EDV_RV].mean() - b[~ins, cv.B_EDV_RV].mean(),
             sv_ins_minus_exp=b[ins, cv.B_SV_FWD].mean() - b[~ins, cv.B_SV_FWD].mean(),
             peri_mean=pp.mean(), peri_transmission=slope,
             rap=r.acc[cv.A_P_RA] / (r.t1 - r.t0) if hasattr(r, "t1") else float("nan"))
    return o, over

import sys
cfgs = [{}, {"vc_c": 5.0}, {"vc_c": 2.0}, {"vc_c": 5.0, "pit_amp": 5.5}, {"vc_c": 5.0, "k_abd": 1.0}, {"iap0": 0.0}, {"iap0": 0.0, "vc_c": 5.0}]
for eff in (0.0, 375.0):
    for over in cfgs:
        o, ov = run(eff, **over)
        print(f"eff {eff:4.0f} {str(ov):34s} HR {o['hr']:5.1f} SBP {o['sbp']:5.1f} pulsus {o['pulsus']:5.1f} "
              f"| dEDV ins-exp LV {o['lvedv_ins_minus_exp']:+5.1f} RV {o['rvedv_ins_minus_exp']:+5.1f} SV {o['sv_ins_minus_exp']:+5.1f} "
              f"| peri {o['peri_mean']:4.1f} transm {o['peri_transmission']:.2f} RAP {o['rap']:4.1f}", flush=True)
