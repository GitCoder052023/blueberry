import time, numpy as np
from physio import cv_core as cv
from validation.experiments.cv import reference_sim
t0 = time.time()
s = reference_sim(1)
r = s.run(60.0)
b = r.beats
sin = b[b[:, cv.B_ORIGIN] == cv.ORIGIN_SINUS]
print(f"rest: HR {60/b[:,cv.B_RR].mean():.1f} PR {1000*sin[:,cv.B_PR].mean():.0f} ms (sd {1000*sin[:,cv.B_PR].std():.1f}) "
      f"origins {np.unique(b[:,cv.B_ORIGIN], return_counts=True)} SBP {b[:,cv.B_SBP].mean():.0f}  [{time.time()-t0:.0f}s]")
# atrial pacing ladder: PR prolongation and Wenckebach
for rate in (100, 130, 150, 170, 190, 210):
    s = reference_sim(1); s.set_param("pace_rate", float(rate)); s.settle(20.0); r = s.run(30.0)
    b = r.beats; na = len(r.atrial); sinb = b[b[:, cv.B_ORIGIN] == cv.ORIGIN_SINUS]
    print(f"pace {rate}: atrial {na/30*60:.0f}/min ventricular {len(b)/30*60:.0f}/min PR {1000*sinb[:,cv.B_PR].mean():.0f} "
          f"(range {1000*sinb[:,cv.B_PR].min():.0f}-{1000*sinb[:,cv.B_PR].max():.0f}) conducted {len(sinb)}/{na}")
# AF
for m in (1.0, 0.85, 0.7):
    s = reference_sim(1); s.set_param("rhythm", 1.0); s.set_param("m_avn", m); s.settle(60.0); r = s.run(60.0)
    rr = r.beats[:, cv.B_RR]
    print(f"AF m_avn {m}: HR {60/rr.mean():.0f} RR CV {rr.std()/rr.mean():.2f} MAP {r.beats[:,cv.B_MAP_BEAT].mean():.0f}")
# CHB and arrest
for code, name in ((2, "CHB"), (4, "arrest")):
    s = reference_sim(1); s.set_param("rhythm", float(code)); s.settle(30.0); r = s.run(30.0)
    print(f"{name}: beats {len(r.beats)} in 30 s; origins {np.unique(r.beats[:,cv.B_ORIGIN]) if len(r.beats) else []}")
