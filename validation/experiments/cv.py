"""Cardiovascular / autonomic experiment protocols."""
from __future__ import annotations

import numpy as np

import physio.cv_core as cv
from physio.cvsim import CVSim, calibrate_reflex_reference, observables
from physio.phenotypes import phenotype_params

from ..registry import experiment

_REF_SNAP: dict[tuple, dict] = {}


def reference_sim(seed: int = 0, phenotype: str | None = None) -> CVSim:
    """A fresh copy of the calibrated, settled reference patient (healthy adult, supine), or of a chronic
    phenotype of it (physio/phenotypes.py), whose baroreflex is referenced to its own resting pressure."""
    key = (seed, phenotype)
    if key not in _REF_SNAP:
        s = CVSim(params=phenotype_params(phenotype), seed=seed)
        calibrate_reflex_reference(s)
        s.settle(60.0)
        _REF_SNAP[key] = s.snapshot()
    s = CVSim(params=phenotype_params(phenotype), seed=seed)
    s.restore(_REF_SNAP[key])
    return s


def resp_pulsus(res, resp_rate: float) -> float:
    """Mean over complete breaths of (max - min) beat systolic pressure: the clinical
    paradoxical-pulse measurement (Korotkoff onset in expiration vs inspiration)."""
    b = res.beats
    if len(b) < 4:
        return float("nan")
    period = 60.0 / resp_rate
    idx = np.floor(b[:, cv.B_T_ONSET] / period).astype(int)
    vals = []
    for k in np.unique(idx)[1:-1]:  # drop partial first/last breaths
        sb = b[idx == k, cv.B_SBP]
        if len(sb) >= 2:
            vals.append(sb.max() - sb.min())
    return float(np.mean(vals)) if vals else float("nan")


def measure(sim: CVSim, seconds: float = 30.0) -> dict:
    res = sim.run(seconds)
    o = observables(res)
    o["pulsus_paradoxus_mmhg"] = resp_pulsus(res, sim.get_param("resp_rate"))
    o["_beats"] = res.beats
    return o


@experiment("cv.rest")
def rest(ctx) -> dict:
    return measure(reference_sim(ctx.seed), 60.0)


@experiment("cv.hemorrhage")
def hemorrhage(ctx, frac: float, minutes: float = 10.0, after_min: float = 0.0) -> dict:
    """Remove `frac` of total blood volume from the venous reservoirs at a constant rate
    over `minutes`, then wait `after_min`, then measure. No transcapillary refill or
    renal compensation (cardiovascular core only)."""
    s = reference_sim(ctx.seed)
    total = s.blood_volume() * frac
    i_spl = cv.STATE_NAMES.index("V_spl")
    i_oth = cv.STATE_NAMES.index("V_oth")
    n = int(minutes * 60)
    for _ in range(n):
        s.y[i_spl] -= 0.4 * total / n
        s.y[i_oth] -= 0.6 * total / n
        s.run(1.0)
    if after_min > 0:
        s.settle(after_min * 60.0)
    return measure(s, 30.0)


@experiment("cv.effusion")
def effusion(ctx, ml: float) -> dict:
    s = reference_sim(ctx.seed)
    s.set_param("peri_veff", ml)
    s.settle(60.0)
    return measure(s, 60.0)


@experiment("cv.rhythm")
def rhythm(ctx, code: int) -> dict:
    s = reference_sim(ctx.seed)
    s.set_param("rhythm", float(code))
    s.settle(60.0)
    return measure(s, 120.0)


@experiment("cv.af_rate_matched")
def af_rate_matched(ctx, tol_bpm: float = 3.0) -> dict:
    """Atrial fibrillation with the ventricular rate brought down to the sinus rate (all AV-nodal times scaled
    by m_avn in steps of 0.1, as nodal disease or rate-control drugs do): isolates the loss of atrial
    contraction from the effect of a faster rate."""
    hr0 = ctx.get("cv.rest")["hr_bpm"]
    m = 1.0
    while m <= 4.0:
        s = reference_sim(ctx.seed)
        s.set_param("rhythm", 1.0)
        s.set_param("m_avn", m)
        s.settle(60.0)
        o = measure(s, 120.0)
        if o["hr_bpm"] <= hr0 + tol_bpm:
            o = dict(o)
            o["m_avn"] = m
            return o
        m = round(m + 0.1, 2)
    raise RuntimeError("AF ventricular rate could not be matched to sinus rate")


@experiment("cv.param")
def param_change(ctx, name: str, value: float, settle_s: float = 90.0) -> dict:
    s = reference_sim(ctx.seed)
    s.set_param(name, value)
    s.settle(settle_s)
    return measure(s, 60.0)


# ---------------------------------------------------------------------------- added 2026-12-10 (round 1)
SYSTEMIC = ("ao", "sa", "cer", "ren", "spl", "oth", "vc")


def _v0_eff(s: CVSim, comp: str) -> float:
    """Unstressed volume of a vascular compartment, including reflex/drug modulation."""
    if comp == "spl":
        return (s.get_param("spl_v0") + s.y[cv.STATE_NAMES.index("x_vuspl")]) * s.get_param("m_vu")
    if comp == "oth":
        return (s.get_param("oth_v0") + s.y[cv.STATE_NAMES.index("x_vuoth")]) * s.get_param("m_vu")
    return s.get_param(f"{comp}_v0")


@experiment("cv.volumes")
def volumes(ctx) -> dict:
    """Stressed volume and mean systemic filling pressure of the settled reference circulation.
    MSFP is the static estimate: systemic stressed volume / systemic compliance."""
    s = reference_sim(ctx.seed)
    s.run(5.0)
    v = {c: s.y[cv.STATE_NAMES.index("V_" + c)] for c in SYSTEMIC + ("pa", "pc", "pv")}
    stressed_sys = sum(v[c] - _v0_eff(s, c) for c in SYSTEMIC)
    comp_sys = sum(s.get_param(f"{c}_c") for c in SYSTEMIC)
    stressed_all = stressed_sys + sum(v[c] - s.get_param(f"{c}_v0") for c in ("pa", "pc", "pv"))
    return {"stressed_fraction": stressed_all / s.blood_volume(), "msfp_mmhg": stressed_sys / comp_sys,
            "stressed_systemic_ml": stressed_sys}


@experiment("cv.elastance")
def elastance(ctx) -> dict:
    """Effective LV end-systolic elastance (with reflex inotropy) and arterial elastance Ea = ESP/SV,
    ESP estimated as 0.9 x systolic pressure."""
    s = reference_sim(ctx.seed)
    o = measure(s, 30.0)
    ees = s.get_param("lv_ees") * s.get_param("m_elv") * (1.0 + s.y[cv.STATE_NAMES.index("x_elv")])
    ea = 0.9 * o["sbp_mmhg"] / o["sv_ml"]
    return {"ees": ees, "ea": ea, "ea_ees": ea / ees}


@experiment("cv.pacing")
def pacing(ctx, steps: tuple = (31.0, 51.0), step_min: float = 3.0) -> list[dict]:
    """Right-atrial pacing in steps above the resting rate; one sample per 30 s."""
    s = reference_sim(ctx.seed)
    base = measure(s, 30.0)
    out = [dict(base, t_min=0.0)]
    t = 0.0
    for dhr in steps:
        s.set_param("pace_rate", base["hr_bpm"] + dhr)
        for _ in range(int(step_min * 2)):
            o = measure(s, 30.0)
            t += 0.5
            out.append(dict(o, t_min=t))
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True runs [start, end) of a boolean series, leaving out runs cut by either end of the record."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(int(a), int(b)) for a, b in zip(starts, ends) if a > 0 and b < len(mask)]


def la_pv_features(res, atrial_on: float = 0.02, mv_open: float = 1.0) -> dict:
    """Beat-level left-atrial pressure waves and pulmonary-vein inflow phases from one waveform record.

    Each sample is labelled atrial systole (atrial activation above `atrial_on`), ventricular systole (atrium
    relaxed, no forward mitral flow: isovolumic periods and ejection) or diastolic filling (atrium relaxed, forward
    mitral flow above `mv_open` mL/s). Per beat:
      a wave = peak LA pressure in atrial systole; v wave = peak LA pressure in ventricular systole (it peaks
      as the mitral valve opens);
      pulmonary-vein S = peak vein-to-atrium flow in ventricular systole, S_min = its lowest value there (below
      zero = systolic flow reversal); D = peak flow in the filling run that starts at mitral opening;
      Ar = most negative flow in atrial systole (0 when flow never reverses), Ar duration = how long flow stays
      reversed around that minimum.
    Values are means over complete beats (NaN when a phase never occurs, e.g. no a wave in AF). Flows in mL/s."""
    F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}
    w = res.wave
    t, pla, ea = w[:, F["t"]], w[:, F["p_la"]], w[:, F["e_la"]]
    qmv, qpv = w[:, F["q_mv"]], w[:, F["q_pvein"]]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else float("nan")
    atr = ea > atrial_on
    sys_ = (~atr) & (qmv <= mv_open)
    fill = (~atr) & (qmv > mv_open)
    a_runs, s_runs = _runs(atr), _runs(sys_)
    fill_starts = {a: b for a, b in _runs(fill)}
    d_runs = [(b, fill_starts[b]) for _, b in s_runs if b in fill_starts]

    def mean_of(vals):
        return float(np.mean(vals)) if len(vals) else float("nan")

    ar_dur = []
    for a, b in a_runs:
        i = a + int(np.argmin(qpv[a:b]))
        if qpv[i] >= 0.0:
            ar_dur.append(0.0)
            continue
        lo, hi = i, i
        while lo > 0 and qpv[lo - 1] < 0.0:
            lo -= 1
        while hi < len(qpv) - 1 and qpv[hi + 1] < 0.0:
            hi += 1
        ar_dur.append((hi - lo + 1) * dt * 1000.0)
    return {
        "lap_a_wave_mmhg": mean_of([pla[a:b].max() for a, b in a_runs]),
        "lap_v_wave_mmhg": mean_of([pla[a:b].max() for a, b in s_runs]),
        "lap_wave_mean_mmhg": float(pla.mean()),
        # x trough = lowest LA pressure in ventricular systole (it falls first, then rises to the v wave)
        "lap_x_trough_mmhg": mean_of([pla[a:b].min() for a, b in s_runs]),
        "pv_s_peak_mls": mean_of([qpv[a:b].max() for a, b in s_runs]),
        "pv_s_min_mls": mean_of([qpv[a:b].min() for a, b in s_runs]),
        "pv_d_peak_mls": mean_of([qpv[a:b].max() for a, b in d_runs]),
        "pv_ar_peak_mls": mean_of([min(qpv[a:b].min(), 0.0) for a, b in a_runs]),
        "pv_ar_duration_ms": mean_of(ar_dur),
        # forward vein inflow volume per beat in ventricular systole (S1 + S2) and in diastolic filling (D), mL; the
        # systolic fraction S / (S + D) is the velocity-time-integral ratio Doppler reports (same area for both)
        "pv_s_vol_ml": mean_of([np.clip(qpv[a:b], 0.0, None).sum() * dt for a, b in s_runs]),
        "pv_d_vol_ml": mean_of([np.clip(qpv[a:b], 0.0, None).sum() * dt for a, b in d_runs]),
        "n_beats_la": len(s_runs),
    }


def atrial_volume_features(res, atrial_on: float = 0.02) -> dict:
    """Phasic left- and right-atrial volumes, the way CMR volume-time curves are read, as means over complete
    atrial cycles (atrial activation onset to the next onset): maximum (end of ventricular systole), minimum (end
    of atrial contraction) and the volume when atrial contraction starts (pre-A). Total emptying = max - min,
    passive (conduit/reservoir) emptying = max - pre-A, active (booster) emptying = pre-A - min. NaN without
    atrial activation (AF)."""
    w = res.wave
    F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}
    out = {}
    for ch, key, act in (("la", "v_la", "e_la"), ("ra", "v_ra", "e_ra")):
        ea = w[:, F[act]]
        on = np.flatnonzero((ea[1:] > atrial_on) & (ea[:-1] <= atrial_on)) + 1
        v = w[:, F[key]]
        mx, mn, pre = [], [], []
        for a, b in zip(on[:-1], on[1:]):
            mx.append(v[a:b].max())
            mn.append(v[a:b].min())
            pre.append(v[a])
        if not mx:
            for k in ("max", "min", "prea", "total", "passive", "active", "ef"):
                out[f"{ch}_{k}_ml" if k != "ef" else f"{ch}_ef_pct"] = float("nan")
            continue
        mx, mn, pre = float(np.mean(mx)), float(np.mean(mn)), float(np.mean(pre))
        out.update({f"{ch}_max_ml": mx, f"{ch}_min_ml": mn, f"{ch}_prea_ml": pre,
                    f"{ch}_total_ml": mx - mn, f"{ch}_passive_ml": mx - pre, f"{ch}_active_ml": pre - mn,
                    f"{ch}_ef_pct": 100.0 * (mx - mn) / mx})
    return out


def mitral_inflow_features(res, mv_area_cm2: float) -> dict:
    """Mitral inflow Doppler from one waveform record, per beat between ejection onsets: E = peak forward flow in
    the first 45% of the filling run, A = peak in its last 35%, both as velocity over the valve area (m/s);
    deceleration time DT = the E-wave down-slope extrapolated to zero from its 80% and 40% points (ms). The same
    reading the circulation fit uses (tools/calibrate_cv.py)."""
    F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}
    w = res.wave
    t, q = w[:, F["t"]], w[:, F["q_mv"]]
    ej = (w[:, F["q_av"]] > 5.0).astype(int)
    starts = np.where(np.diff(ej) == 1)[0]
    E, A, DT = [], [], []
    for a, b in zip(starts[:-1], starts[1:]):
        qq, tt = q[a:b], t[a:b]
        pos = np.where(qq > 1.0)[0]
        if len(pos) < 10:
            continue
        i0, i1 = pos[0], pos[-1]
        n = i1 - i0
        e_seg = qq[i0:i0 + int(0.45 * n) + 1]
        a_seg = qq[i0 + int(0.65 * n):i1 + 1]
        iE = i0 + int(np.argmax(e_seg))
        Ep, Ap = qq[iE], float(a_seg.max())
        E.append(Ep / mv_area_cm2 / 100.0)
        A.append(Ap / mv_area_cm2 / 100.0)
        after = qq[iE:i0 + int(0.65 * n)]
        i80 = np.where(after < 0.8 * Ep)[0]
        i40 = np.where(after < 0.4 * Ep)[0]
        if len(i80) and len(i40) and i40[0] > i80[0]:
            t80, t40 = tt[iE + i80[0]], tt[iE + i40[0]]
            DT.append(1000.0 * ((t80 - tt[iE]) + 2.0 * (t40 - t80)))
    if not E:
        return dict(e_ms=float("nan"), a_ms=float("nan"), e_a=float("nan"), dt_ms=float("nan"))
    return dict(e_ms=float(np.mean(E)), a_ms=float(np.mean(A)), e_a=float(np.mean(E) / np.mean(A)),
                dt_ms=float(np.mean(DT)) if DT else float("nan"))


def heart_volume_features(res, atrial_on: float = 0.02) -> dict:
    """Sum of the four chamber blood volumes over each complete atrial cycle (onset to onset): mean maximum and mean
    swing (max - min), mL. The model has no myocardial volume, so this is the blood part of the total heart volume
    that CMR outlines; NaN without atrial activation."""
    w = res.wave
    F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}
    ea = w[:, F["e_la"]]
    tot = w[:, F["v_lv"]] + w[:, F["v_rv"]] + w[:, F["v_la"]] + w[:, F["v_ra"]]
    on = np.flatnonzero((ea[1:] > atrial_on) & (ea[:-1] <= atrial_on)) + 1
    mx = [tot[a:b].max() for a, b in zip(on[:-1], on[1:])]
    sw = [tot[a:b].max() - tot[a:b].min() for a, b in zip(on[:-1], on[1:])]
    return {"heart_blood_max_ml": float(np.mean(mx)) if mx else float("nan"),
            "heart_blood_swing_ml": float(np.mean(sw)) if sw else float("nan")}


def ra_wave_features(res, atrial_on: float = 0.02, tv_open: float = 1.0) -> dict:
    """Right-atrial a and v waves, labelled like la_pv_features: a wave = peak RA pressure while the atria are
    activated, v wave = peak RA pressure in ventricular systole (atria relaxed, no forward tricuspid flow).
    Means over complete beats; mmHg, absolute (intrathoracic pressure included)."""
    F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}
    w = res.wave
    pra, ea, qtv = w[:, F["p_ra"]], w[:, F["e_ra"]], w[:, F["q_tv"]]
    atr = ea > atrial_on
    a_runs, s_runs = _runs(atr), _runs((~atr) & (qtv <= tv_open))
    a = [pra[i:j].max() for i, j in a_runs]
    v = [pra[i:j].max() for i, j in s_runs]
    return {"rap_a_wave_mmhg": float(np.mean(a)) if a else float("nan"),
            "rap_v_wave_mmhg": float(np.mean(v)) if v else float("nan"),
            "rap_wave_mean_mmhg": float(pra.mean())}


def atrial_timing_features(res, atrial_on: float = 0.02, mv_open: float = 1.0) -> dict:
    """Atrial mechanical timing as Doppler and tissue Doppler read it, against P-wave onset (`res.atrial`, the
    times the ECG layer draws P waves from) and QRS onset (beat `t_onset`, where the ECG draws Q):
      p_to_a_onset_ms  = P onset to the start of left-atrial contraction (activation above `atrial_on`), the
                         model's counterpart of the mitral A' (annular) onset;
      p_to_ra_onset_ms = the same for the right atrium (tricuspid A' onset); interatrial_ms = LA minus RA onset
                         (the right atrium is activated first; they differ by `a_ia`);
      p_to_a_peak_ms   = P onset to the peak forward mitral flow of atrial systole (A-wave peak);
      mv_a_duration_ms = start of atrial contraction to the end of forward mitral flow (A-wave duration);
      q_to_mv_close_ms = QRS onset to the end of the forward mitral flow run in progress at, or last before, it
                         (negative when inflow stops before Q).
    Means over complete events; NaN when a phase never occurs."""
    F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}
    w = res.wave
    t, ea, era, qmv = w[:, F["t"]], w[:, F["e_la"]], w[:, F["e_ra"]], w[:, F["q_mv"]]
    nan = float("nan")
    if len(t) < 3:
        return dict(p_to_a_onset_ms=nan, p_to_ra_onset_ms=nan, interatrial_ms=nan, p_to_a_peak_ms=nan,
                    mv_a_duration_ms=nan, q_to_mv_close_ms=nan)
    t_lo, t_hi = float(t[0]), float(t[-1])
    fwd = _runs(qmv > mv_open)
    on, on_ra, pk, dur = [], [], [], []
    for tp in (res.atrial if res.atrial is not None else []):
        if tp < t_lo or tp > t_hi - 0.5:
            continue
        i0 = int(np.searchsorted(t, tp))
        act_ra = np.flatnonzero((era[i0 + 1:] > atrial_on) & (era[i0:-1] <= atrial_on))
        if len(act_ra):
            on_ra.append(1000.0 * (t[i0 + 1 + int(act_ra[0])] - tp))
        act = np.flatnonzero((ea[i0 + 1:] > atrial_on) & (ea[i0:-1] <= atrial_on))   # the next upward crossing
        if not len(act):
            continue
        i_on = i0 + 1 + int(act[0])
        on.append(1000.0 * (t[i_on] - tp))
        run = [(a, b) for a, b in fwd if a <= i_on < b]
        if not run:                      # mitral valve closed when the atrium contracts (no A wave)
            continue
        b = run[0][1]
        dur.append(1000.0 * (t[b] - t[i_on]))
        pk.append(1000.0 * (t[i_on + int(np.argmax(qmv[i_on:b]))] - tp))
    qc = []
    for tq in res.beats[:, cv.B_T_ONSET]:
        if tq < t_lo + 0.5 or tq > t_hi - 0.5:
            continue
        iq = int(np.searchsorted(t, tq))
        prior = [(a, b) for a, b in fwd if a < iq]
        if prior:
            qc.append(1000.0 * (t[prior[-1][1]] - tq))

    def m(v):
        return float(np.mean(v)) if v else nan
    return dict(p_to_a_onset_ms=m(on), p_to_ra_onset_ms=m(on_ra), interatrial_ms=m(on) - m(on_ra),
                p_to_a_peak_ms=m(pk), mv_a_duration_ms=m(dur), q_to_mv_close_ms=m(qc))


@experiment("cv.la_pv")
def la_pv(ctx, settle_s: float = 90.0, volume_frac: float = 0.0, **params) -> dict:
    """Set parameters (e.g. a mitral regurgitant orifice mv_reg) and optionally scale every compartment's blood
    volume by 1 + volume_frac, settle with reflexes active, then measure left-atrial pressure waves and
    pulmonary-vein inflow phases from 20 s of waveforms (la_pv_features)."""
    s = reference_sim(ctx.seed)
    for k, v in params.items():
        s.set_param(k, v)
    if volume_frac:
        s.y[:14] *= (1.0 + volume_frac)
    s.settle(settle_s)
    res = s.run(20.0, wave_every=4)
    o = observables(res)
    o.update(la_pv_features(res))
    o.update(atrial_volume_features(res))
    o.update(atrial_timing_features(res))
    o.update(heart_volume_features(res))
    o.update(mitral_inflow_features(res, s.get_param("mv_eoa")))
    o["la_res_compliance_ml_mmhg"] = o["la_total_ml"] / (o["lap_v_wave_mmhg"] - o["lap_x_trough_mmhg"])
    o["lap_v_minus_mean_mmhg"] = o["lap_v_wave_mmhg"] - o["lap_wave_mean_mmhg"]
    o["pv_systolic_fraction_pct"] = 100.0 * o["pv_s_vol_ml"] / (o["pv_s_vol_ml"] + o["pv_d_vol_ml"])
    return o


def as_jet_features(res, eoa_cm2: float, on_mls: float = 1.0) -> dict:
    """Beat-level transaortic jet and pressure features from one waveform record, read the way continuous-wave
    Doppler and a catheter would read them.

    Jet velocity v = forward valve flow / effective orifice area (the vena-contracta velocity of the Bernoulli
    valve), in m/s. Per complete ejection (forward flow above `on_mls` mL/s):
      Vmax; peak instantaneous gradient 4 Vmax^2; Doppler mean gradient = mean of 4 v^2 over ejection; catheter
      mean gradient = mean LV minus aortic-root pressure over ejection; acceleration time (ejection onset to peak
      velocity) and ejection time in ms; velocity-time integral in cm and the share of it in the first third of
      ejection; peak flow / forward stroke volume (1/s); mean systolic flow = forward stroke volume / ejection
      time (mL/s).
    Per beat (one ejection onset to the next): peak LV pressure, peak aortic-root pressure, the catheter
    peak-to-peak gradient (difference of the two peaks) and the maximal instantaneous LV - aortic gradient.
    Values are means over beats."""
    F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}
    w = res.wave
    t, q = w[:, F["t"]], w[:, F["q_av"]]
    plv, pao = w[:, F["p_lv"]], w[:, F["p_ao"]]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else float("nan")
    runs = _runs(q > on_mls)
    keys = ("vmax", "pig", "mg_dop", "mg_cath", "at", "et", "vti", "vti13", "qpk_sv", "qmean", "sv")
    rows = {k: [] for k in keys}
    for a, b in runs:
        qq = q[a:b]
        v = qq / eoa_cm2 / 100.0
        ip = int(np.argmax(qq))
        sv = float(qq.sum() * dt)
        et = (b - a) * dt
        n3 = max(1, int(round((b - a) / 3.0)))
        rows["vmax"].append(v[ip])
        rows["pig"].append(4.0 * v[ip] ** 2)
        rows["mg_dop"].append(float(np.mean(4.0 * v ** 2)))
        rows["mg_cath"].append(float(np.mean(plv[a:b] - pao[a:b])))
        rows["at"].append(ip * dt * 1000.0)
        rows["et"].append(et * 1000.0)
        rows["vti"].append(sv / eoa_cm2)
        rows["vti13"].append(float(qq[:n3].sum() * dt) / sv if sv > 0 else float("nan"))
        rows["qpk_sv"].append(qq[ip] / sv if sv > 0 else float("nan"))
        rows["qmean"].append(sv / et if et > 0 else float("nan"))
        rows["sv"].append(sv)
    lvsp, aosp, p2p, maxig = [], [], [], []
    for (a, _), (a2, _) in zip(runs[:-1], runs[1:]):
        lv, ao = plv[a:a2], pao[a:a2]
        lvsp.append(lv.max())
        aosp.append(ao.max())
        p2p.append(lv.max() - ao.max())
        maxig.append(float(np.max(lv - ao)))

    def m(vals):
        return float(np.mean(vals)) if len(vals) else float("nan")

    o = {f"av_{k}": m(rows[k]) for k in keys}
    o.update(av_lvsp_mmhg=m(lvsp), av_ao_sbp_mmhg=m(aosp), av_peak_to_peak_mmhg=m(p2p),
             av_max_inst_gradient_mmhg=m(maxig), n_ejections=len(runs))
    o["av_mg_pig_ratio"] = o["av_mg_dop"] / o["av_pig"] if o["av_pig"] > 0 else float("nan")
    o["av_at_et_ratio"] = o["av_at"] / o["av_et"] if o["av_et"] > 0 else float("nan")
    return o


@experiment("cv.as_jet")
def as_jet(ctx, av_eoa: float, settle_s: float = 90.0, **params) -> dict:
    """Set the aortic valve's effective orifice area (cm2) and any other parameters, settle with reflexes active,
    then read 20 s of 1 ms waveforms as a Doppler/catheter study would (as_jet_features)."""
    s = reference_sim(ctx.seed)
    s.set_param("av_eoa", av_eoa)
    for k, v in params.items():
        s.set_param(k, v)
    s.settle(settle_s)
    res = s.run(20.0, wave_every=2)
    o = observables(res)
    o.update(as_jet_features(res, av_eoa))
    return o


@experiment("cv.av_change")
def av_change(ctx, eoa_before: float, eoa_after: float, after_s: float, settle_s: float = 90.0, **params) -> dict:
    """Valve intervention: settle with orifice `eoa_before`, measure 20 s, change the orifice to `eoa_after` (reflexes
    active, nothing else changed) and measure the 20 s centred `after_s` seconds after the change."""
    s = reference_sim(ctx.seed)
    s.set_param("av_eoa", eoa_before)
    for k, v in params.items():
        s.set_param(k, v)
    s.settle(settle_s)
    r0 = s.run(20.0, wave_every=2)
    before = observables(r0)
    before.update(as_jet_features(r0, eoa_before))
    s.set_param("av_eoa", eoa_after)
    s.settle(max(after_s - 10.0, 0.0))
    r1 = s.run(20.0, wave_every=2)
    after = observables(r1)
    after.update(as_jet_features(r1, eoa_after))
    return {"before": before, "after": after}


@experiment("cv.valve")
def valve(ctx, param: str, value: float, settle_s: float = 90.0, **extra) -> dict:
    """Change one valve (or other) parameter, settle, and measure beat-level detail from waveforms:
    mean transaortic gradient during ejection, peak aortic jet velocity, LA v wave."""
    s = reference_sim(ctx.seed)
    s.set_param(param, value)
    for k, v in extra.items():
        s.set_param(k, v)
    s.settle(settle_s)
    res = s.run(20.0, wave_every=4)
    o = observables(res)
    w = res.wave
    F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}
    q = w[:, F["q_av"]]
    ej = q > 5.0
    grad = w[ej, F["p_lv"]] - w[ej, F["p_ao"]]
    o["av_mean_gradient_mmhg"] = float(grad.mean()) if ej.any() else float("nan")
    o["av_vmax_ms"] = float(q.max() / s.get_param("av_eoa") / 100.0)
    b = res.beats
    o["la_vwave_mmhg"] = float(np.mean(b[:, cv.B_LA_MAX])) if len(b) else float("nan")
    return o


@experiment("cv.volume_step")
def volume_step(ctx, frac: float, settle_s: float = 120.0, open_loop: bool = False, **params) -> dict:
    """Add (frac > 0) or remove blood volume in proportion to every compartment, optionally change
    parameters, settle, measure (cardiac function curve). open_loop=True freezes the baroreflex
    effectors at their resting values first (the heart's own function curve at fixed autonomic state)."""
    s = reference_sim(ctx.seed)
    if open_loop:
        s.set_param("br_on", 0.0)
    for k, v in params.items():
        s.set_param(k, v)
    s.y[:14] *= (1.0 + frac)
    s.settle(settle_s)
    return measure(s, 30.0)


@experiment("cv.tamponade")
def tamponade(ctx, co_fall: float = 0.35) -> dict:
    """Severe tamponade: the smallest effusion (25 mL steps) that lowers cardiac output by `co_fall`."""
    base = measure(reference_sim(ctx.seed), 30.0)
    ml = 0.0
    while ml < 2000.0:
        ml += 25.0
        o = ctx.get("cv.effusion", ml=ml)
        if o["co_lpm"] <= (1.0 - co_fall) * base["co_lpm"]:
            o = dict(o)
            o["effusion_ml"] = ml
            o["base"] = base
            return o
    raise RuntimeError("no effusion volume reached the cardiac-output fall")


# ---------------------------------------------------------------------------- breathing
def _harmonic(phi: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Least squares y = a + b cos(2 pi phi) + c sin(2 pi phi): mean, peak-to-peak swing as % of the mean,
    and the breathing phase of the maximum."""
    X = np.column_stack([np.ones_like(phi), np.cos(2.0 * np.pi * phi), np.sin(2.0 * np.pi * phi)])
    a, b, c = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(a), float(200.0 * np.hypot(b, c) / a), float((np.arctan2(c, b) / (2.0 * np.pi)) % 1.0)


RESP_QUANTITIES = (
    # name, phase reference: "on" = beat onset (end-diastole), "e" = time of the E peak, "mid" = mid-beat
    ("rv_edv", "on"), ("lv_edv", "on"), ("rv_sv", "on"), ("lv_sv", "on"), ("sbp", "on"), ("mpa_net", "on"),
    ("tv_e", "tv"), ("mv_e", "mv"), ("tv_vti", "mid"), ("mv_vti", "mid"),
    ("svc", "mid"), ("ivc", "mid"), ("svc_fwd", "mid"), ("hv", "mid"), ("ivc_infra", "mid"), ("pvein", "mid"),
)


def resp_windows(ti: float) -> dict[str, tuple[float, float]]:
    """Breathing-phase windows (start, end) as fractions of the breath; inspiration runs from 0 to ti."""
    return {"insp": (0.0, ti), "exp": (ti, 1.0),
            "early_insp": (0.0, 0.5 * ti), "early_exp": (ti, ti + (1.0 - ti) / 3.0),
            "end_insp": (ti - 0.08, ti + 0.08), "end_exp": (0.84, 1.0)}


def resp_variation(s: CVSim, seconds: float = 240.0) -> dict:
    """Beat-by-beat effect of spontaneous breathing over `seconds`.

    Breathing phase phi runs from 0 to 1 over each breath. Inspiration is phi < ti, where ti is the
    inspiratory fraction (`resp_ti`, or 0.5 for the legacy symmetric breath), so end-inspiration is phi = ti.

    Each beat gets a phase:
    - at beat onset (end-diastole): volumes, stroke volumes, systolic pressure and pulmonary-artery net flow
      per beat;
    - at the time of the E peak: tricuspid and mitral E;
    - at mid-beat: per-beat valve inflow volumes (VTI x area) and caval, hepatic-vein and pulmonary-vein flows.

    For each quantity it returns:
    - the mean;
    - the harmonic peak-to-peak swing (% of the mean) and the phase of its maximum;
    - the mean in each window of `resp_windows`;
    - `insp_change_pct`: whole inspiration vs whole expiration, % of the expiratory mean.
    """
    rate = s.get_param("resp_rate")
    ti = s.get_param("resp_ti")
    ti = ti if ti > 0.0 else 0.5
    t0, ph0 = s.time, float(s.y[cv.S_RESP_PHASE])
    r = s.run(seconds, wave_every=5)
    w, b = r.wave, r.beats
    F = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}
    tw = w[:, F["t"]]
    dtw = float(np.median(np.diff(tw)))
    on = b[:, cv.B_T_ONSET]
    phase = lambda t: (ph0 + (np.asarray(t) - t0) * rate / 60.0) % 1.0  # noqa: E731
    rows: dict[str, list] = {k: [] for k, _ in RESP_QUANTITIES}
    ph: dict[str, list] = {"on": [], "tv": [], "mv": [], "mid": []}
    for i in range(1, len(on) - 1):
        m = (tw >= on[i]) & (tw < on[i + 1])
        if m.sum() < 10:
            continue
        ph["on"].append(phase(on[i]))
        ph["mid"].append(phase(0.5 * (on[i] + on[i + 1])))
        rows["rv_edv"].append(b[i, cv.B_EDV_RV])
        rows["lv_edv"].append(b[i, cv.B_EDV_LV])
        rows["rv_sv"].append(b[i, cv.B_EDV_RV] - b[i, cv.B_ESV_RV])
        rows["lv_sv"].append(b[i, cv.B_EDV_LV] - b[i, cv.B_ESV_LV])
        rows["sbp"].append(b[i, cv.B_SBP])
        rows["mpa_net"].append(w[m, F["q_pv"]].sum() * dtw)
        for valve in ("tv", "mv"):
            q = w[m, F["q_" + valve]]
            j = int(np.argmax(q))
            ph[valve].append(phase(tw[m][j]))
            rows[valve + "_e"].append(q[j])
            rows[valve + "_vti"].append(np.clip(q, 0.0, None).sum() * dtw)
        rows["svc"].append(w[m, F["q_svc"]].mean())
        rows["ivc"].append(w[m, F["q_ivc"]].mean())
        rows["svc_fwd"].append(np.clip(w[m, F["q_svc"]], 0.0, None).sum() * dtw)
        rows["hv"].append(w[m, F["q_hv"]].mean())
        rows["ivc_infra"].append(w[m, F["q_ivc_infra"]].mean())
        rows["pvein"].append(w[m, F["q_pvein"]].mean())
    P = {k: np.asarray(v) for k, v in ph.items()}
    win = resp_windows(ti)
    out = {"resp_rate": rate, "pit_amp": s.get_param("pit_amp"), "resp_ti": ti, "windows": win,
           "pulsus_paradoxus_mmhg": resp_pulsus(r, rate), "beats": {}}
    for k, ref in RESP_QUANTITIES:
        phi, y = P[ref], np.asarray(rows[k])
        mean, pp, pmax = _harmonic(phi, y)
        wm = {}
        for name, (lo, hi) in win.items():
            sel = (phi >= lo) & (phi < hi)
            wm[name] = float(y[sel].mean()) if sel.any() else float("nan")
        out[k] = {"mean": mean, "pp_pct": pp, "phase_max": pmax, "win": wm,
                  "insp_change_pct": float(100.0 * (wm["insp"] / wm["exp"] - 1.0))}
        out["beats"][k] = (phi, y)
    return out


def resp_change(o: dict, quantity: str, a: str, b: str, relative_to: str = "b") -> float:
    """% change of `quantity` from window b to window a in a resp_variation result.

    relative_to "b": 100 x (a - b) / b. relative_to "mean": 100 x (a - b) / ((a + b) / 2), i.e. relative to
    the mean of the two windows, as papers that report changes against the breathing-cycle mean do."""
    w = o[quantity]["win"]
    if relative_to == "mean":
        return 200.0 * (w[a] - w[b]) / (w[a] + w[b])
    if relative_to != "b":
        raise ValueError(f"relative_to must be 'b' or 'mean', not {relative_to!r}")
    return 100.0 * (w[a] / w[b] - 1.0)


def resp_target_metrics(o: dict) -> dict:
    """The breathing targets (validation/targets/cv_respiration.yaml), each with its own paper's comparison,
    from a resp_variation result. Shared by the bindings and the circulation calibrator.

    - Claessen 2014 (CMR): end-inspiration vs end-expiration beats, beats placed at end-diastole, change
      relative to the mean of the two values. RV keys are inspiration minus expiration; LV keys
      (`*_exp`) are expiration minus inspiration, as the paper reports them.
    - Weiss 2024 (4D flow): pulmonary-artery net flow per beat over the whole of inspiration, and IVC
      flow above the hepatic veins at end-inspiration, each relative to end-expiration.
    - Appleton 1987: SVC forward volume per beat (velocity integral x a constant area), inspiration mean
      over expiration mean.
    - Zoghbi 1990: valve E peaks (at the time of the peak) and inflow volume per beat (at mid-beat), early
      inspiration vs early expiration, relative to early expiration.
    """
    svc = o["svc_fwd"]["win"]
    return {
        "rvedv_insp_change_pct": resp_change(o, "rv_edv", "end_insp", "end_exp", "mean"),
        "rvsv_insp_change_pct": resp_change(o, "rv_sv", "end_insp", "end_exp", "mean"),
        "lvedv_exp_change_pct": resp_change(o, "lv_edv", "end_exp", "end_insp", "mean"),
        "lvsv_exp_change_pct": resp_change(o, "lv_sv", "end_exp", "end_insp", "mean"),
        "mpa_flow_insp_change_pct": resp_change(o, "mpa_net", "insp", "end_exp"),
        "ivc_flow_endinsp_change_pct": resp_change(o, "ivc", "end_insp", "end_exp"),
        "svc_vti_insp_exp_ratio": svc["insp"] / svc["exp"],
        "tricuspid_e_insp_change_pct": resp_change(o, "tv_e", "early_insp", "early_exp"),
        "tricuspid_vti_insp_change_pct": resp_change(o, "tv_vti", "early_insp", "early_exp"),
        "mitral_e_insp_change_pct": resp_change(o, "mv_e", "early_insp", "early_exp"),
        "mitral_vti_insp_change_pct": resp_change(o, "mv_vti", "early_insp", "early_exp"),
    }


@experiment("cv.respiration")
def respiration(ctx, amp_mult: float = 1.0, effusion_ml: float = 0.0) -> dict:
    """Quiet spontaneous breathing at rest (optionally a larger pleural swing or an effusion): respiratory
    variation of right and left stroke volume, systolic pressure, E waves and caval flows."""
    s = reference_sim(ctx.seed)
    if amp_mult != 1.0:
        s.set_param("pit_amp", s.get_param("pit_amp") * amp_mult)
    if effusion_ml:
        s.set_param("peri_veff", effusion_ml)
    if amp_mult != 1.0 or effusion_ml:
        s.settle(60.0)
    return resp_variation(s, 240.0)


# ---------------------------------------------------------------------------- autonomic protocols
def _beats(s: CVSim, seconds: float):
    return s.run(seconds).beats


@experiment("cv.beats_rest")
def beats_rest(ctx, seconds: float = 300.0) -> dict:
    """Beat-by-beat record at rest (onset time, R-R interval, systolic and diastolic pressure)."""
    b = _beats(reference_sim(ctx.seed), seconds)
    return {"t": b[:, cv.B_T_ONSET], "rr_ms": 1000.0 * b[:, cv.B_RR], "sbp": b[:, cv.B_SBP], "dbp": b[:, cv.B_DBP]}


@experiment("cv.pressor_ramp")
def pressor_ramp(ctx, mult: float = 1.6, ramp_s: float = 30.0, hold_s: float = 30.0) -> dict:
    """Modified-Oxford-style pressor test: splanchnic and 'other' arteriolar resistance ramped from 1x to
    `mult` over `ramp_s` (a vasoconstrictor bolus), beats recorded from 20 s before the ramp."""
    return pressor_ramp_on(reference_sim(ctx.seed), mult, ramp_s, hold_s)


def pressor_ramp_on(s: CVSim, mult: float = 1.6, ramp_s: float = 30.0, hold_s: float = 30.0) -> dict:
    """The cv.pressor_ramp protocol on a given (settled) circulation; also used by tools/calibrate_reflex.py."""
    rec = [_beats(s, 20.0)]
    n = int(ramp_s)
    for i in range(1, n + 1):
        f = 1.0 + (mult - 1.0) * i / n
        s.set_param("m_rspl", f)
        s.set_param("m_roth", f)
        rec.append(_beats(s, 1.0))
    rec.append(_beats(s, hold_s))
    b = np.vstack([r for r in rec if len(r)])
    return {"t": b[:, cv.B_T_ONSET], "rr_ms": 1000.0 * b[:, cv.B_RR], "sbp": b[:, cv.B_SBP], "dbp": b[:, cv.B_DBP],
            "ramp_t0": float(b[0, cv.B_T_ONSET] + 20.0)}


@experiment("cv.valsalva")
def valsalva(ctx, strain_mmhg: float = 40.0, strain_s: float = 15.0) -> dict:
    """Valsalva manoeuvre: expiratory strain of `strain_mmhg` against a closed manometer for `strain_s`,
    then release. At constant lung volume the change in pleural pressure equals the change in airway
    pressure, and the abdominal wall contracts with the relaxed diaphragm transmitting it, so pleural and
    intra-abdominal pressures both rise by the strain. Beats from 20 s before strain to 45 s after release."""
    return valsalva_on(reference_sim(ctx.seed), strain_mmhg, strain_s)


def valsalva_on(s: CVSim, strain_mmhg: float = 40.0, strain_s: float = 15.0) -> dict:
    """The cv.valsalva protocol on a given (settled) circulation; also used by tools/calibrate_reflex.py."""
    pit0 = s.get_param("pit0")
    pre = _beats(s, 20.0)
    s.set_param("pit0", pit0 + strain_mmhg)
    s.set_param("iap_ext", strain_mmhg)
    during = _beats(s, strain_s)
    s.set_param("pit0", pit0)
    s.set_param("iap_ext", 0.0)
    post = _beats(s, 45.0)
    b = np.vstack([pre, during, post])
    t_on = float(pre[-1, cv.B_T_ONSET] + pre[-1, cv.B_RR]) if len(pre) else 20.0
    return {"t": b[:, cv.B_T_ONSET], "rr_ms": 1000.0 * b[:, cv.B_RR], "sbp": b[:, cv.B_SBP], "dbp": b[:, cv.B_DBP],
            "t_strain": float(during[0, cv.B_T_ONSET]) if len(during) else t_on,
            "t_release": float(post[0, cv.B_T_ONSET]) if len(post) else t_on + strain_s}


def systolic_intervals(res) -> dict:
    """Systolic time intervals from a waveform record (needs wave sampling) and its beat records: per complete
    beat, ventricular activation onset to aortic valve opening (mechanical pre-ejection; no electromechanical
    delay is modelled), LV ejection time (forward aortic flow > 5 mL/s) and peak aortic flow; means over the
    beats, with the heart rate over the same beats."""
    W = {n: i for i, n in enumerate(cv.WAVE_FIELDS)}
    t, q = res.wave[:, W["t"]], res.wave[:, W["q_av"]]
    onset = res.beats[:, cv.B_T_ONSET]
    ej = q > 5.0
    up = np.where(ej[1:] & ~ej[:-1])[0] + 1
    down = np.where(~ej[1:] & ej[:-1])[0] + 1
    pep, lvet, qpk = [], [], []
    for a, b in zip(onset[:-1], onset[1:]):
        o = up[(t[up] > a) & (t[up] < b)]
        if not len(o):
            continue
        f = down[(down > o[0]) & (t[down] <= b)]
        if not len(f):
            continue
        pep.append(t[o[0]] - a)
        lvet.append(t[f[0]] - t[o[0]])
        qpk.append(float(q[o[0]:f[0]].max()))
    if not lvet:
        nan = float("nan")
        return dict(pep_mech_ms=nan, lvet_ms=nan, q_av_peak_mls=nan, hr_sti_bpm=nan)
    return dict(pep_mech_ms=1000.0 * float(np.mean(pep)), lvet_ms=1000.0 * float(np.mean(lvet)),
                q_av_peak_mls=float(np.mean(qpk)), hr_sti_bpm=60.0 / float(np.mean(np.diff(onset))))


@experiment("cv.systolic_intervals")
def systolic_intervals_rest(ctx, seconds: float = 20.0) -> dict:
    """Resting systolic time intervals (1-ms waveform sampling)."""
    s = reference_sim(ctx.seed)
    return systolic_intervals(s.run(seconds, wave_every=2))


@experiment("cv.deep_breathing")
def deep_breathing(ctx, rate: float = 6.0, vt_ratio: float = 1200.0 / 500.0, minutes: float = 1.0) -> dict:
    """Deep-breathing heart-rate test: paced breathing at `rate` breaths/min with a tidal volume of about
    1.2 L (shields2009) against 0.5 L at rest (respiratory.vent.tidal_volume), so the pleural-pressure swing
    is scaled by `vt_ratio` (lung compliance taken as linear over this range). 30 s of paced breathing
    first, then beats over `minutes`, with each beat's respiratory phase (0 = end-expiration)."""
    return deep_breathing_on(reference_sim(ctx.seed), rate, vt_ratio, minutes)


def deep_breathing_on(s: CVSim, rate: float = 6.0, vt_ratio: float = 1200.0 / 500.0, minutes: float = 1.0) -> dict:
    """The cv.deep_breathing protocol on a given (settled) circulation; also used by the HRV calibrator."""
    s.set_param("resp_rate", rate)
    s.set_param("pit_amp", s.get_param("pit_amp") * vt_ratio)
    s.settle(30.0)
    t0, ph0 = s.time, float(s.y[cv.S_RESP_PHASE])
    b = s.run(minutes * 60.0).beats
    t = b[:, cv.B_T_ONSET]
    return {"t": t, "rr_ms": 1000.0 * b[:, cv.B_RR], "cycle": np.floor(ph0 + (t - t0) * rate / 60.0)}


@experiment("cv.blockade")
def blockade(ctx) -> dict:
    """Complete autonomic blockade (beta-adrenergic and muscarinic): both cardiac chronotropic effector
    states held at zero, reflex off; heart rate settles at the intrinsic rate."""
    s = reference_sim(ctx.seed)
    s.set_param("br_on", 0.0)
    s.y[cv.STATE_NAMES.index("x_ts")] = 0.0
    s.y[cv.STATE_NAMES.index("x_tv")] = 0.0
    s.settle(30.0)
    return measure(s, 30.0)
