"""RV diastolic stiffness and great-vein compliance vs breathing effects at rest (no effusion)."""
import sys
import numpy as np
from physio import cv_core as cv
from validation.experiments.cv import reference_sim, resp_pulsus

F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}


def e_peaks(w, b, col):
    """Per-beat peak of a flow column, with the pleural pressure at the peak."""
    t = w[:, 0]
    on = b[:, cv.B_T_ONSET]
    out = []
    for t0, t1 in zip(on[:-1], on[1:]):
        m = (t >= t0) & (t < t1)
        if m.sum() < 3:
            continue
        i = np.argmax(w[m, F[col]])
        out.append((w[m, F[col]][i], w[m, F["p_it"]][i]))
    return np.array(out)


def run(amp, **over):
    s = reference_sim(1)
    for k, v in over.items():
        s.set_param(k, v)
    s.set_param("pit_amp", amp)
    s.settle(90.0)
    r = s.run(120.0, wave_every=10)
    w, b = r.wave, r.beats
    pit = w[:, F["p_it"]]
    mid = 0.5 * (pit.max() + pit.min())
    ins = pit < mid
    rise = lambda c: 100.0 * (w[ins, F[c]].mean() / w[~ins, F[c]].mean() - 1.0)
    qin = w[:, F["q_svc"]] + w[:, F["q_ivc"]]
    out = {}
    for col in ("q_mv", "q_tv"):
        pk = e_peaks(w, b, col)
        pi = pk[:, 1] < mid
        out[col] = 100.0 * (pk[~pi, 0].mean() - pk[pi, 0].mean()) / pk[~pi, 0].mean()   # (exp - insp)/exp
    return dict(rvedv=b[:, cv.B_EDV_RV].mean(), lvedv=b[:, cv.B_EDV_LV].mean(), rap=w[:, F["p_ra"]].mean(),
                co=w[:, F["q_av"]].mean() * 0.06, cav=100 * (qin[ins].mean() / qin[~ins].mean() - 1), pa=rise("q_pv"),
                mvE=out["q_mv"], tvE=out["q_tv"], pulsus=resp_pulsus(r, s.get_param("resp_rate")))


cfgs = [{"iap0": 0.0}, {"k_abd": 1.0}, {"iap0": 0.0, "k_abd": 1.0}, {"iap0": 0.0, "vc_c": 5.0}, {"iap0": 0.0, "vc_c": 5.0, "rv_v0": 70.0}, {"iap0": 0.0, "vc_c": 5.0, "rv_v0": 70.0, "k_abd": 1.0}]
print("config                         pit | RVEDV LVEDV  RAP   CO  | caval%  PAflow%  TV-E(exp-insp)%  MV-E(exp-insp)% | pulsus")
for over in cfgs:
    for amp in (4.5,):
        o = run(amp, **over)
        print(f"{str(over):30s} {amp:4.1f} | {o['rvedv']:5.0f} {o['lvedv']:5.0f} {o['rap']:5.1f} {o['co']:4.2f} | {o['cav']:+6.1f} {o['pa']:+7.1f}"
              f"  {o['tvE']:+8.1f}         {o['mvE']:+8.1f}       | {o['pulsus']:4.1f}", flush=True)
