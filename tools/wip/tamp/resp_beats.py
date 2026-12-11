"""Beat-by-beat respiratory variation: fit value_i = a + b cos(2 pi phi_i) + c sin(2 pi phi_i) over beats, where
phi is the breathing phase (pleural pressure lowest at phi = 0.5). Reports mean, peak-to-peak % of mean and the
phase of the maximum, for RV and LV stroke volume, EDVs, systolic pressure, tricuspid and mitral E peaks and caval
inflow per beat. Usage: resp_beats.py "<label>:k=v,k=v" ... (special keys: amp = pit_amp, eff = effusion mL)."""
import sys
import numpy as np
from physio import cv_core as cv
from validation.experiments.cv import reference_sim, resp_pulsus

F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}


def harm(phi, y):
    X = np.column_stack([np.ones_like(phi), np.cos(2 * np.pi * phi), np.sin(2 * np.pi * phi)])
    a, b, c = np.linalg.lstsq(X, y, rcond=None)[0]
    amp = np.hypot(b, c)
    pmax = (np.arctan2(c, b) / (2 * np.pi)) % 1.0
    resid = y - X @ np.array([a, b, c])
    return a, 200.0 * amp / a, pmax, 100.0 * resid.std() / a


def run(cfg):
    cfg = dict(cfg)
    amp = cfg.pop("amp", 4.5)
    eff = cfg.pop("eff", 0.0)
    s = reference_sim(1)
    for k, v in cfg.items():
        s.set_param(k, v)
    s.set_param("pit_amp", amp)
    if eff:
        s.set_param("peri_veff", eff)
    s.settle(90.0)
    rate = s.get_param("resp_rate")
    t0, ph0 = s.time, float(s.y[cv.S_RESP_PHASE])
    r = s.run(150.0, wave_every=5)
    w, b = r.wave, r.beats
    phase = lambda t: (ph0 + (t - t0) * rate / 60.0) % 1.0
    on = b[:, cv.B_T_ONSET]
    tw = w[:, F["t"]]
    rows = {k: [] for k in ("phi", "rvsv", "lvsv", "rvedv", "lvedv", "sbp", "qin", "phiE", "tvE", "mvE", "tp")}
    qin = w[:, F["q_svc"]] + w[:, F["q_ivc"]]
    for i in range(1, len(on) - 1):
        m = (tw >= on[i]) & (tw < on[i + 1])
        if m.sum() < 10:
            continue
        rows["phi"].append(phase(on[i]))
        rows["rvsv"].append(b[i, cv.B_EDV_RV] - b[i, cv.B_ESV_RV])
        rows["lvsv"].append(b[i, cv.B_EDV_LV] - b[i, cv.B_ESV_LV])
        rows["rvedv"].append(b[i, cv.B_EDV_RV])
        rows["lvedv"].append(b[i, cv.B_EDV_LV])
        rows["sbp"].append(b[i, cv.B_SBP])
        rows["qin"].append(qin[m].mean())
        rows["tp"].append(w[m, F["p_peri"]].mean())
        j = np.argmax(w[m, F["q_tv"]])
        rows["phiE"].append(phase(tw[m][j]))
        rows["tvE"].append(w[m, F["q_tv"]][j])
        rows["mvE"].append(w[m, F["q_mv"]].max())
    R = {k: np.asarray(v) for k, v in rows.items()}
    out = {}
    for k in ("rvsv", "lvsv", "rvedv", "lvedv", "sbp", "qin", "tp"):
        out[k] = harm(R["phi"], R[k])
    for k in ("tvE", "mvE"):
        out[k] = harm(R["phiE"], R[k])
    # transpericardial swing: sac pressure is transmural; absolute = p_peri + pit, so its rise vs pleural is the
    # inspiratory rise of p_peri itself
    out["pulsus"] = resp_pulsus(r, rate)
    out["rap"] = float(w[:, F["p_ra"]].mean())
    out["co"] = float(w[:, F["q_av"]].mean() * 0.06)
    return out


def fmt(x):
    a, pp, ph, sd = x
    return f"{a:6.1f} {pp:5.1f}% @{ph:4.2f}"


cfgs = []
for arg in sys.argv[1:]:
    lab, _, kv = arg.partition(":")
    cfgs.append((lab, {k: float(v) for k, v in (p.split("=") for p in kv.split(",") if p)}))
print("phase of max: pleural pressure lowest at 0.50 (inspiration 0-0.5). value: mean, peak-to-peak % of mean @ phase")
print(f"{'config':18s} {'RAP':>5s} {'CO':>5s} {'pulsus':>6s} | {'RV SV':>20s} | {'LV SV':>20s} | {'TV E':>20s} | {'MV E':>20s} | {'caval in':>20s} | {'sac TP':>20s}")
for lab, c in cfgs:
    o = run(c)
    print(f"{lab:18s} {o['rap']:5.1f} {o['co']:5.2f} {o['pulsus']:6.1f} | {fmt(o['rvsv'])} | {fmt(o['lvsv'])} | {fmt(o['tvE'])} | "
          f"{fmt(o['mvE'])} | {fmt(o['qin'])} | {o['tp'][0]:6.1f} pp {o['tp'][1] * abs(o['tp'][0]) / 100:4.2f} @{o['tp'][2]:4.2f}", flush=True)
