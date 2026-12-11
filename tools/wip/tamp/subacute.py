"""Prototype: tamponade developing over hours on the full patient (circulation + reflexes + kidney/fluid).
The effusion is drawn from plasma as an isotonic, protein-free ultrafiltrate. Stops when CO <= (1-fall)*baseline."""
import sys, time
import numpy as np
from physio.fluid_renal import FluidRenal
from physio.patient import Patient, PatientSpec
from physio import cv_core as cv

rate_ml_h = float(sys.argv[1]) if len(sys.argv) > 1 else 25.0
fall = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
draw = (sys.argv[3] if len(sys.argv) > 3 else "yes") == "yes"
t0 = time.time()
pt = Patient(spec=PatientSpec(), seed=1).add(FluidRenal())
pt.initialise(); pt.advance(1800, mode="fast")
fr = pt.module("fluid_renal")

def third_space(ml):
    s = fr.s
    frac = ml / fr.ecf()
    for key, led in (("na_ecf", "na_out"), ("cl_ecf", "cl_out"), ("k_ecf", "k_out")):
        a = s[key] * frac; s[key] -= a; s[led] += a
    s["mg_ecf"] -= s["mg_ecf"] * frac
    s["v_plasma"] -= ml
    s["w_out"] += ml
    pt.add_blood_volume(s["v_plasma"] + s["v_rbc"] - pt.blood_volume())

def full_measure(seconds=60.0):
    beats = []
    for _ in range(int(seconds / 10)):
        pt.advance(10.0, mode="full"); beats.append(pt.last_obs["_beats"])
    o = pt.observe(); b = np.vstack(beats)
    period = 60.0 / pt.cv.get_param("resp_rate")
    idx = np.floor(b[:, cv.B_T_ONSET] / period).astype(int)
    v = [b[idx == k, cv.B_SBP].max() - b[idx == k, cv.B_SBP].min() for k in np.unique(idx)[1:-1] if (idx == k).sum() >= 2]
    o["pulsus"] = float(np.mean(v)); return o

base = full_measure()
co0 = base["co_lpm"]
keys = ["co_lpm", "map_mmhg", "hr_bpm", "rap_mean_mmhg", "pcwp_mmhg", "padp_mmhg"]
print("base", {k: round(base[k], 2) for k in keys}, "pulsus", round(base["pulsus"], 1), "BV", round(pt.blood_volume()))
pt.dt_slow = 60.0
eff, h = 0.0, 0
while h < 400:
    for _ in range(60):
        d = rate_ml_h / 60.0
        eff += d
        if draw:
            third_space(d)
        pt.set_abs("peri_veff", eff, "experiment")
        pt.advance(60.0, mode="fast")
    h += 1
    o = pt.observe()
    if h % 12 == 0:
        print(f"h{h:3d} eff {eff:5.0f} CO {o["co_lpm"]:.2f} MSFPish {o.get("msfp_mmhg", float("nan")):.1f} ECF {fr.ecf():.0f} MAP {o['map_mmhg']:.0f} HR {o['hr_bpm']:.0f} "
              f"RAP {o['rap_mean_mmhg']:.1f} PCWP {o['pcwp_mmhg']:.1f} BV {pt.blood_volume():.0f} "
              f"UO {o.get('urine_output_mlh', float('nan')):.0f} mL/h", flush=True)
    if o["co_lpm"] <= (1 - fall) * co0:
        break
pt.dt_slow = 10.0
m = full_measure()
print("END eff", round(eff), {k: round(m[k], 2) for k in keys}, "RVEDP", round(m.get("rvedp_mmhg", float("nan")), 1),
      "pulsus", round(m["pulsus"], 1), "BV", round(pt.blood_volume()), f"wall {time.time()-t0:.0f}s")
