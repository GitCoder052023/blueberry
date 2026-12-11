"""Breath-phase profile of pleural pressure, caval and valve flows and RV volume (10 phase bins), to see where
the right heart's inspiratory filling is lost. Each case as in sweep.py.

    taskpolicy -b uv run python tools/wip/breath/profile.py [case ...]
"""
from __future__ import annotations

import sys

import numpy as np

from physio import cv_core as cv
from physio.cvsim import CVSim, calibrate_reflex_reference
from physio.params import default_params
from sweep import CASES  # same directory

F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}
COLS = ("p_it", "p_ra", "p_peri", "q_svc", "q_ivc", "q_hv", "q_ivc_infra", "q_vc_ra", "q_tv", "q_pv", "v_rv",
        "q_pvein", "q_mv", "v_lv")


def profile(name: str, ov: dict, nbins: int = 10) -> None:
    s = CVSim(params=default_params(**ov), seed=0)
    calibrate_reflex_reference(s)
    s.settle(60.0)
    rate = s.get_param("resp_rate")
    t0, ph0 = s.time, float(s.y[cv.S_RESP_PHASE])
    r = s.run(120.0, wave_every=5)
    w = r.wave
    ph = (ph0 + (w[:, F["t"]] - t0) * rate / 60.0) % 1.0
    b = np.minimum((ph * nbins).astype(int), nbins - 1)
    print(f"\n== {name}  {ov}  (ti {s.get_param('resp_ti')}, rows = phase bins of {1.0 / nbins:.2f})")
    print("bin  " + " ".join(f"{c:>9s}" for c in COLS))
    means = np.array([[w[b == k, F[c]].mean() for c in COLS] for k in range(nbins)])
    for k in range(nbins):
        print(f"{k / nbins:4.2f} " + " ".join(f"{x:9.2f}" for x in means[k]))
    mu = means.mean(axis=0)
    print("swing% " + " ".join(f"{100 * (m.max() - m.min()) / abs(u) if abs(u) > 1e-9 else 0:9.1f}"
                                for m, u in zip(means.T, mu)))


if __name__ == "__main__":
    for n in sys.argv[1:] or ["default"]:
        profile(n, CASES[n])
