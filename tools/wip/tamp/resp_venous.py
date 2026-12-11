"""Respiratory variation of venous return, tricuspid inflow and pericardial pressure in the circulation model,
for comparison with Shabetai 1965 (dogs, spontaneous breathing; validation/params/pericardium.yaml):
caval inflow +50-60% in inspiration (control and tamponade); transpericardial (pericardial minus pleural)
pressure +1.1 mmHg in inspiration in control, +4.5 in tamponade; aortic systolic fall 5.6 control, 13.6 tamponade.

    uv run python tools/wip/tamp/resp_venous.py
"""
import numpy as np

from physio import cv_core as cv
from validation.experiments.cv import reference_sim, resp_pulsus

F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}


def run(eff=0.0, settle=60.0, secs=60.0, **over):
    s = reference_sim(1)
    for k, v in over.items():
        s.set_param(k, v)
    s.set_param("peri_veff", eff)
    s.settle(settle)
    r = s.run(secs, wave_every=10)
    w = r.wave
    pit = w[:, F["p_it"]]
    ins = pit < 0.5 * (pit.max() + pit.min())

    def rise(col):
        q = w[:, F[col]]
        return 100.0 * (q[ins].mean() / q[~ins].mean() - 1.0)

    def d(x):
        return x[ins].mean() - x[~ins].mean()

    tp = w[:, F["p_peri"]]          # transmural sac pressure = pericardial minus pleural
    return dict(pulsus=resp_pulsus(r, s.get_param("resp_rate")), svc=rise("q_svc"), ivc=rise("q_ivc"),
                vcra=rise("q_vc_ra"), tv=rise("q_tv"), swing=pit.max() - pit.min(), d_tp=d(tp),
                d_peri_abs=d(tp + pit), d_pit=d(pit), tp_mean=tp.mean(), peri_abs=(tp + pit).mean(),
                rap=w[:, F["p_ra"]].mean(), co=w[:, F["q_av"]].mean() * 0.06)


if __name__ == "__main__":
    cfgs = [(0.0, {}), (0.0, {"pit_amp": 4.5}), (0.0, {"pit_amp": 5.4}),
            (250.0, {"pit_amp": 5.4}), (350.0, {"pit_amp": 5.4}), (450.0, {"pit_amp": 5.4}),
            (350.0, {}), (350.0, {"pit_amp": 11.0})]
    print("eff_mL  config              swing  CO    RAP   peri(abs) TP   | caval rise %: SVC  IVC  vc->RA  TV "
          "| insp change: TP  peri(abs) | pulsus")
    for eff, over in cfgs:
        o = run(eff, **over)
        print(f"{eff:6.0f}  {str(over):18s} {o['swing']:5.1f} {o['co']:5.2f} {o['rap']:5.1f} {o['peri_abs']:6.1f} "
              f"{o['tp_mean']:6.1f} | {o['svc']:+6.1f} {o['ivc']:+6.1f} {o['vcra']:+6.1f} {o['tv']:+6.1f} "
              f"| {o['d_tp']:+5.2f} {o['d_peri_abs']:+6.2f} | {o['pulsus']:5.1f}", flush=True)
