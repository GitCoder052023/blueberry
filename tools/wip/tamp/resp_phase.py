"""Breathing-phase-binned flows and pressures (8 bins; phase 0 = end-expiration, 0.5 = end-inspiration)."""
import sys
import numpy as np
from physio import cv_core as cv
from validation.experiments.cv import reference_sim

F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}
amp = float(sys.argv[1]) if len(sys.argv) > 1 else 5.4
eff = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
over = dict(a.split("=") for a in sys.argv[3:])
s = reference_sim(1)
for k, v in over.items():
    s.set_param(k, float(v))
s.set_param("pit_amp", amp)
s.set_param("peri_veff", eff)
s.settle(60.0)
r = s.run(120.0, wave_every=10)
w = r.wave
per = 60.0 / s.get_param("resp_rate")
# phase from the pleural waveform itself: pit = pit0 - amp*0.5*(1-cos(2*pi*ph)); recover ph via time of maxima
t = w[:, 0]
pit = w[:, F["p_it"]]
# breathing phase relative to pit maxima (end-expiration)
tmax = t[np.argmax(pit[: int(per / (t[1] - t[0]))])]
ph = ((t - tmax) / per) % 1.0
qin = w[:, F["q_svc"]] + w[:, F["q_ivc"]]
cols = {"pit": pit, "q_in": qin, "q_vc_ra": w[:, F["q_vc_ra"]], "q_tv": w[:, F["q_tv"]], "q_pv": w[:, F["q_pv"]], "q_mv": w[:, F["q_mv"]],
        "p_ra": w[:, F["p_ra"]], "p_ra_tm": w[:, F["p_ra"]] - pit - w[:, F["p_peri"]], "p_peri_tm": w[:, F["p_peri"]],
        "v_rv": w[:, F["v_rv"]], "v_lv": w[:, F["v_lv"]]}
print(f"pit_amp {amp}, effusion {eff} mL, {over}; mean q_in {qin.mean():.1f} mean q_vc_ra {w[:, F['q_vc_ra']].mean():.1f} mL/s")
print("phase   " + " ".join(f"{k:>9s}" for k in cols))
for b in range(8):
    m = (ph >= b / 8) & (ph < (b + 1) / 8)
    print(f"{(b + 0.5) / 8:5.3f}  " + " ".join(f"{v[m].mean():9.2f}" for v in cols.values()))
