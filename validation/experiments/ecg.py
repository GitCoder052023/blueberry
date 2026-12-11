"""Electrocardiogram experiment protocols (rhythm_ecg.* targets)."""
from __future__ import annotations

import numpy as np

import physio.cv_core as cv
from physio.ecg import LEAD_INDEX, EcgRecorder

from ..registry import experiment
from .cv import reference_sim


def record(s, seconds: float, sex: str = "M", seed: int = 0, chunk: float = 10.0,
           rec: EcgRecorder | None = None) -> EcgRecorder:
    """Run the circulation for `seconds`, feeding an ECG recorder chunk by chunk."""
    rec = rec or EcgRecorder(sex=sex, seed=seed)
    t = 0.0
    while t < seconds - 1e-9:
        dt = min(chunk, seconds - t)
        rec.add(s.run(dt))
        t += dt
    return rec


@experiment("ecg.rest")
def ecg_rest(ctx, sex: str = "M") -> dict:
    """Resting 12-lead: what the electrocardiograph reports over 10 s after 60 s of recording."""
    s = reference_sim(ctx.seed)
    rec = record(s, 60.0, sex=sex, seed=ctx.seed)
    return rec.measure(seconds=10.0)


@experiment("ecg.qt_rate_sweep")
def qt_rate_sweep(ctx, rates: tuple = (60.0, 75.0, 90.0, 105.0, 120.0), hold_s: float = 300.0) -> dict:
    """Atrial pacing at fixed rates, each held long enough for QT to adapt (>= 6 adaptation time
    constants); Bazett and Fridericia QTc read at the end of each step."""
    out = {"hr": [], "qt": [], "qtc_b": [], "qtc_f": []}
    for r in rates:
        s = reference_sim(ctx.seed)
        s.set_param("pace_rate", float(r))
        rec = record(s, hold_s, seed=ctx.seed)
        m = rec.measure(seconds=10.0)
        out["hr"].append(m["hr_bpm"])
        out["qt"].append(m["qt_ms"])
        out["qtc_b"].append(m["qtc_bazett_ms"])
        out["qtc_f"].append(m["qtc_fridericia_ms"])
    return {k: np.array(v) for k, v in out.items()}


@experiment("ecg.chb")
def complete_heart_block(ctx, site: int = 0, settle_s: float = 60.0) -> dict:
    """Complete AV block with a junctional (site 0) or ventricular (site 1) escape pacemaker."""
    s = reference_sim(ctx.seed)
    s.set_param("esc_site", float(site))
    s.set_param("rhythm", float(cv.RHYTHM_CHB))
    s.settle(settle_s)
    rec = record(s, 60.0, seed=ctx.seed)
    m = rec.measure(seconds=60.0)
    m["n_p_waves"] = float(len(rec.atrial[rec.atrial >= rec.t_now - 60.0]))
    return m


def _p_wave_fate(rec: EcgRecorder, t_from: float) -> dict:
    """Atrial events (P waves) after t_from and whether each conducted: a conducted beat has its P wave
    at t_q - PR. Returns the P times, a conducted flag, the PR (ms, nan if blocked) and the QRS width of
    the conducted beat (ms)."""
    b = rec.beats[rec.beats[:, 0] >= t_from]
    # a P wave can only be judged if the QRS it would have conducted to is inside the record: drop P waves
    # within the longest plausible PR (0.6 s) of the last recorded QRS onset
    t_end = float(b[:, 0].max()) - 0.6 if b.size else t_from
    p_times = rec.atrial[(rec.atrial >= t_from) & (rec.atrial <= t_end)]
    pr = np.full(p_times.size, np.nan)
    qrs = np.full(p_times.size, np.nan)
    for row in b:
        if row[3] > 0:                                  # PR in s; -1 when not conducted from a P wave
            t_p = row[0] - row[3]
            i = int(np.argmin(np.abs(p_times - t_p))) if p_times.size else -1
            if i >= 0 and abs(p_times[i] - t_p) < 1e-3:
                pr[i] = 1000.0 * row[3]
                qrs[i] = row[4]
    return {"p_times": p_times, "conducted": ~np.isnan(pr), "pr_ms": pr, "qrs_ms": qrs,
            "n_escape": int(np.sum(np.isin(b[:, 2], (cv.ORIGIN_ESCAPE, cv.ORIGIN_VESC))))}


@experiment("ecg.second_degree_block")
def second_degree_block(ctx, site: str = "node", settle_s: float = 60.0, record_s: float = 120.0) -> dict:
    """Second-degree AV block in sinus rhythm at the resting sinus rate.

    site 'node': AV-nodal disease, all nodal times scaled (m_avn) by the smallest multiple of 0.1 that
    blocks P waves within 30 s. site 'infranodal': His-Purkinje refractory period, with 5% beat-to-beat
    jitter, at the smallest multiple (1% steps) of the resting sinus cycle that blocks P waves within 30 s;
    ventricular escape site. The setting is a
    protocol choice to place the patient in second-degree block; what is scored is the PR pattern."""
    s = reference_sim(ctx.seed)
    if site == "node":
        m = 1.0
        while m < 6.0:
            m = round(m + 0.1, 1)
            s.set_param("m_avn", m)
            rec = record(s, 30.0, seed=ctx.seed)
            if not _p_wave_fate(rec, rec.t_now - 25.0)["conducted"].all():
                break
        setting = {"m_avn": m}
    else:
        # His-Purkinje refractory period raised in 1% steps of the resting sinus cycle (5% beat-to-beat
        # jitter) until P waves block within 30 s: the mildest infranodal disease that drops beats
        rr = float(np.mean(s.run(20.0).beats[:, cv.B_RR]))
        s.set_param("hp_jit", 0.05)
        s.set_param("esc_site", 1.0)
        k = 0.80
        while k < 1.2:
            k = round(k + 0.01, 2)
            s.set_param("hp_erp", k * rr)
            rec = record(s, 30.0, seed=ctx.seed)
            if not _p_wave_fate(rec, rec.t_now - 25.0)["conducted"].all():
                break
        setting = {"hp_erp_rr": k, "hp_jit": 0.05}
    s.settle(settle_s)
    rec = record(s, record_s, seed=ctx.seed, rec=EcgRecorder(seed=ctx.seed, keep_s=record_s + 10.0))
    out = _p_wave_fate(rec, rec.t_now - record_s)
    out["setting"] = setting
    return out


@experiment("ecg.af_onset")
def af_onset(ctx, minutes: float = 5.0) -> dict:
    """Atrial fibrillation starting in the resting reference patient, untreated; ventricular rate and RR
    irregularity over the last minute (the reflexes respond to the loss of atrial transport meanwhile)."""
    s = reference_sim(ctx.seed)
    s.set_param("rhythm", float(cv.RHYTHM_AF))
    s.settle(60.0 * minutes - 60.0)
    b = s.run(60.0).beats
    rr = b[:, cv.B_RR]
    return {"hr_bpm": 60.0 / float(np.mean(rr)), "rr_cv": float(np.std(rr) / np.mean(rr)),
            "n_beats": float(len(rr))}


@experiment("ecg.potassium_low")
def potassium_low(ctx, ks: tuple = (4.2, 3.5, 3.0, 2.6), seconds: float = 30.0) -> dict:
    """One resting circulation record drawn at several serum K values (mmol/L), noise-free. For each K, from a
    late beat: T-wave peak (between QRS end and T end) and U-wave peak (up to 250 ms after T end) in V2 and V3,
    in mV, and the beat's QT (ms)."""
    s = reference_sim(ctx.seed)
    chunks = [s.run(10.0) for _ in range(int(round(seconds / 10.0)))]
    out = {}
    for k in ks:
        rec = EcgRecorder(seed=ctx.seed)
        for c in chunks:
            rec.add(c, k)
        t_q, _rr, _o, _pr, qrs, qt, _k = rec.beats[-5]
        t, x = rec.strip(10.0, noise=False, fs=2000.0)
        f = {"qt_ms": float(qt)}
        for lead in ("V2", "V3"):
            y = x[:, LEAD_INDEX[lead]]
            w_t = (t > t_q + qrs / 1000.0) & (t <= t_q + qt / 1000.0)
            w_u = (t > t_q + qt / 1000.0) & (t <= t_q + qt / 1000.0 + 0.25)
            f[f"t_{lead}_mv"] = float(y[w_t].max())
            f[f"u_{lead}_mv"] = float(y[w_u].max())
        f["u_over_t"] = max(f["u_V2_mv"] / f["t_V2_mv"], f["u_V3_mv"] / f["t_V3_mv"])
        out[float(k)] = f
    return out

