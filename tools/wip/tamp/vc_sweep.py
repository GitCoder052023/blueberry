"""Great-vein compliance sweep: phase of right-heart filling and the inspiratory rise of flows."""
import numpy as np
from physio import cv_core as cv
from validation.experiments.cv import reference_sim, resp_pulsus

F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}


def run(eff, **over):
    s = reference_sim(1)
    for k, v in over.items():
        s.set_param(k, v)
    s.set_param("peri_veff", eff)
    s.settle(90.0)
    r = s.run(120.0, wave_every=10)
    w = r.wave
    pit = w[:, F["p_it"]]
    ins = pit < 0.5 * (pit.max() + pit.min())
    rise = lambda c: 100.0 * (w[ins, F[c]].mean() / w[~ins, F[c]].mean() - 1.0)
    qin = w[:, F["q_svc"]] + w[:, F["q_ivc"]]
    per = 60.0 / s.get_param("resp_rate")
    t = w[:, 0]
    tmax = t[np.argmax(pit[: int(per / (t[1] - t[0]))])]
    ph = ((t - tmax) / per) % 1.0
    # phase of the first harmonic of tricuspid flow (0.5 = end-inspiration)
    z = np.sum(w[:, F["q_tv"]] * np.exp(-2j * np.pi * ph))
    tv_phase = (-np.angle(z) / (2 * np.pi)) % 1.0
    tp = w[:, F["p_peri"]]
    return dict(co=w[:, F["q_av"]].mean() * 0.06, rap=w[:, F["p_ra"]].mean(), cav=100 * (qin[ins].mean() / qin[~ins].mean() - 1),
                tv=rise("q_tv"), tv_ph=tv_phase, pulsus=resp_pulsus(r, s.get_param("resp_rate")),
                d_tp=tp[ins].mean() - tp[~ins].mean(), tp=tp.mean())


print("eff  vc_c  pit_amp |  CO   RAP | caval%  TV%  TVpeak_phase | TP  dTP_insp | pulsus")
for eff in (0.0, 350.0):
    for vcc in (15.0, 5.0, 2.0):
        for amp in (4.5,):
            o = run(eff, vc_c=vcc, pit_amp=amp)
            print(f"{eff:4.0f} {vcc:5.1f} {amp:5.1f}  | {o['co']:4.2f} {o['rap']:5.1f} | {o['cav']:+6.1f} {o['tv']:+6.1f}  {o['tv_ph']:5.2f}"
                  f"        | {o['tp']:5.1f} {o['d_tp']:+5.2f} | {o['pulsus']:5.1f}", flush=True)
