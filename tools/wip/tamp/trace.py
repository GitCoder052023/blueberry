"""Trace one breath at tamponade: pleural & pericardial pressure, chamber and great-vein volumes, venous inflow."""
import sys
import numpy as np
from physio import cv_core as cv
from validation.experiments.cv import reference_sim

eff = float(sys.argv[1]); over = dict(a.split("=") for a in sys.argv[2:])
s = reference_sim(1)
for k, v in over.items():
    s.set_param(k, float(v))
s.set_param("peri_veff", eff)
s.settle(60.0)
period = 60.0 / s.get_param("resp_rate")
dt = 0.02
rows = []
for i in range(int(3 * period / dt)):
    y0 = s.y.copy()
    r = s.run(dt)
    q_vc_ra = r.acc[cv.A_Q_VC_RA] / dt
    vin = (s.y[10] - y0[10]) / dt + q_vc_ra
    rows.append((s.time, r.acc[cv.A_P_IT] / dt, r.acc[cv.A_P_PERI] / dt, r.acc[cv.A_P_RA] / dt, r.acc[cv.A_P_VC] / dt,
                 s.y[0], s.y[1], s.y[2], s.y[3], s.y[10], vin, q_vc_ra))
a = np.array(rows)
# fold onto respiratory phase (10 bins) and average
ph = ((a[:, 0] % period) / period * 10).astype(int)
names = ["pit", "p_peri", "p_ra", "p_vc", "V_la", "V_lv", "V_ra", "V_rv", "V_vc", "Qin_vc", "Q_vc_ra"]
print("phase " + " ".join(f"{n:>7s}" for n in names))
for k in range(10):
    m = a[ph == k, 1:].mean(axis=0)
    print(f"{k/10:4.1f}  " + " ".join(f"{x:7.1f}" for x in m))
sw = [a[:, j].max() - a[:, j].min() for j in range(1, a.shape[1])]
print("swing " + " ".join(f"{x:7.1f}" for x in sw))
