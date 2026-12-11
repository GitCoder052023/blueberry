"""Guarantees of the ECG layer (code-enforced, not realism targets)."""
import math

import numpy as np
import pytest

import physio.cv_core as cv
from physio.ecg import LEAD_INDEX, EcgRecorder, ecg_params, k_effects, project


def synthetic_beats(rrs, t0=0.0, origin=cv.ORIGIN_SINUS, pr=0.16):
    """Beat records in the cv_core layout for a given R-R sequence (s)."""
    b = np.zeros((len(rrs), cv.N_BEAT))
    t = t0
    for i, rr in enumerate(rrs):
        b[i, cv.B_T_ONSET] = t
        b[i, cv.B_RR] = rr
        b[i, cv.B_ORIGIN] = origin
        b[i, cv.B_PR] = pr if origin == cv.ORIGIN_SINUS else -1.0
        t += rr
    return b, t


def feed(rec, rrs, k=4.2, t0=0.0, origin=cv.ORIGIN_SINUS):
    b, t1 = synthetic_beats(rrs, t0=t0, origin=origin)
    atrial = b[:, cv.B_T_ONSET] - 0.16 if origin == cv.ORIGIN_SINUS else np.zeros(0)
    rec.add_arrays(b, atrial, t1, k)
    return t1


def test_derived_leads_follow_einthoven_and_goldberger():
    v = np.random.default_rng(0).standard_normal((50, 3))
    x = project(v)
    i, ii, iii = x[:, LEAD_INDEX["I"]], x[:, LEAD_INDEX["II"]], x[:, LEAD_INDEX["III"]]
    assert np.allclose(iii, ii - i)
    assert np.allclose(x[:, LEAD_INDEX["aVR"]] + x[:, LEAD_INDEX["aVL"]] + x[:, LEAD_INDEX["aVF"]], 0.0)


def test_strip_is_deterministic():
    a, b = EcgRecorder(seed=3), EcgRecorder(seed=3)
    for r in (a, b):
        feed(r, [0.85] * 40)
    ta, xa = a.strip(10.0)
    tb, xb = b.strip(10.0)
    assert np.array_equal(ta, tb) and np.array_equal(xa, xb)


def test_measured_intervals_match_the_model():
    rec = EcgRecorder()
    feed(rec, [0.8] * 120)
    m = rec.measure()
    p = ecg_params()
    assert m["hr_bpm"] == pytest.approx(75.0, rel=1e-6)
    assert m["pr_ms"] == pytest.approx(160.0, abs=0.5)
    assert m["qrs_ms"] == pytest.approx(p["qrs_ms"])
    assert m["qt_ms"] == pytest.approx(p["qt_ref_ms"] * 0.8 ** p["qt_rr_exp"], rel=1e-6)
    assert m["qtc_bazett_ms"] == pytest.approx(m["qt_ms"] / math.sqrt(0.8))


def test_qt_lags_heart_rate_changes():
    """After an abrupt R-R step QT moves toward its new steady state with the adaptation time constant."""
    p = ecg_params()
    rec = EcgRecorder(keep_s=1000.0)
    t = feed(rec, [1.0] * 300)
    qt_old = rec.qt_steady_ms(1.0)
    qt_new = rec.qt_steady_ms(0.6)
    n_tau = int(round(p["qt_tau_s"] / 0.6))
    feed(rec, [0.6] * (3 * n_tau), t0=t)
    qt = rec.beats[-3 * n_tau:, 5]
    assert qt[0] > qt_new + 0.9 * (qt_old - qt_new)           # first beat: still near the old QT
    assert np.all(np.diff(qt) <= 1e-9)                          # monotonic approach
    frac_left = (qt[n_tau - 1] - qt_new) / (qt_old - qt_new)    # after about one time constant
    assert 0.25 < frac_left < 0.45
    assert qt[-1] - qt_new < 0.1 * (qt_old - qt_new)


def test_qt_depends_only_on_past_cycles():
    """A beat's QT is set by the R-R history before it, not by when the next beat comes."""
    qts = []
    for last_rr in (0.5, 1.5):
        rec = EcgRecorder()
        feed(rec, [0.8] * 50 + [last_rr])
        qts.append(rec.beats[-1, 5])
    assert qts[0] == qts[1]


def test_qrs_complex_spans_the_qrs_duration():
    """The QRS components are placed as fractions of the QRS duration, so a longer QRS stays inside its
    onset and offset."""
    for qrs_ms in (80.0, 100.0, 140.0):
        rec = EcgRecorder(params=ecg_params(qrs_ms=qrs_ms))
        feed(rec, [1.0] * 10)
        t_q = rec.beats[-3, 0]
        t = np.arange(t_q - 0.05, t_q + qrs_ms / 1000.0 + 0.05, 0.0005)
        mag = np.linalg.norm(rec._vector(t), axis=1)
        inside = (t >= t_q) & (t <= t_q + qrs_ms / 1000.0)
        near = ~inside & (t > t_q - 0.03) & (t < t_q + qrs_ms / 1000.0 + 0.01)
        assert mag[near].max() < 0.2 * mag[inside].max()


def test_normal_qrs_has_no_notches():
    """A normal conducted QRS is smooth in every lead (notching or fragmentation marks scar), so the default
    heart vectors must not sum to a notched complex; men and women, 60 and 100 beats/min."""
    for sex in ("M", "F"):
        for rr in (1.0, 0.6):
            rec = EcgRecorder(sex=sex)
            t1 = feed(rec, [rr] * 8)
            m = rec.morphology(t_end=t1, seconds=5 * rr)
            assert max(m[f"notch_{lead}"] for lead in LEAD_INDEX) < 0.01


def test_sinus_p_wave_is_upright_in_i_ii_and_avf():
    """Sinus rhythm means a P wave upright in I, II and aVF and inverted in aVR, so the fitted atrial vectors
    must give that (no more than a trace of the opposite sign) at 60 and 75 beats/min."""
    for rr in (1.0, 0.8):
        rec = EcgRecorder()
        t1 = feed(rec, [rr] * 8)
        s = rec.beat_signals(t_end=t1, seconds=5 * rr)
        x = s["x"][s["w_p"]]
        for lead, sign in (("I", 1.0), ("II", 1.0), ("aVF", 1.0), ("aVR", -1.0)):
            y = sign * x[:, LEAD_INDEX[lead]]
            assert y.max() > 0.01 and -y.min() < 0.1 * y.max()


def test_women_have_a_longer_qt_and_a_shorter_qrs():
    p = ecg_params()
    m, f = EcgRecorder(sex="M"), EcgRecorder(sex="F")
    assert f.qt_steady_ms(1.0) - m.qt_steady_ms(1.0) == pytest.approx(p["qt_female_ms"])
    for rec in (m, f):
        feed(rec, [0.9] * 20)
    assert f.beats[-1, 4] - m.beats[-1, 4] == pytest.approx(p["qrs_female_ms"])


def _peak(rec, lead, t_from, t_to):
    t, x = rec.strip(10.0, noise=False)
    m = (t >= t_from) & (t <= t_to)
    return x[m, LEAD_INDEX[lead]]


def test_potassium_changes_the_ecg_in_the_documented_directions():
    p = ecg_params()
    assert k_effects(p["k_ref"], p) == pytest.approx(
        {"t_gain": 1.0, "t_asc": 1.0, "qt_ms": 0.0, "qrs": 1.0, "p_gain": 1.0, "p_add_ms": 0.0, "u_gain": 1.0,
         "st_mv": 0.0})
    hi, normal, low = k_effects(7.0, p), k_effects(4.2, p), k_effects(2.5, p)
    assert hi["t_gain"] > normal["t_gain"] > low["t_gain"]
    assert hi["qt_ms"] < normal["qt_ms"] < low["qt_ms"]
    assert k_effects(7.5, p)["qrs"] > 1.0
    assert k_effects(p["k_p_loss"], p)["p_gain"] == 0.0
    u_over_t = [p["u_ratio"] * k_effects(k, p)["u_gain"] / k_effects(k, p)["t_gain"] for k in (4.2, 3.2, 2.5)]
    assert u_over_t[0] < u_over_t[1] < u_over_t[2]               # U grows relative to T as K falls
    # below the steep-range top, per mmol/L: QTcF (= QT at R-R 1 s) and relative T amplitude as Krogager 2019
    lo1, lo2 = k_effects(p["k_low_thr"] - 1.0, p), k_effects(p["k_low_thr"] - 2.0, p)
    assert lo2["qt_ms"] - lo1["qt_ms"] == pytest.approx(p["k_qt_lo_ms"])
    assert lo1["t_gain"] - lo2["t_gain"] == pytest.approx(p["k_t_flat"])
    # and the drawn T wave follows
    peaks = {}
    for k in (4.2, 7.0):
        rec = EcgRecorder()
        feed(rec, [0.8] * 40, k=k)
        peaks[k] = _peak(rec, "V3", rec.t_now - 10.0, rec.t_now).max()
    assert peaks[7.0] > 1.3 * peaks[4.2]


def _beat_features(k: float, rr: float = 0.8) -> dict[str, float]:
    """Noise-free features of one beat at serum K: T and U peaks in V2 and V3 (mV), P peak in II (mV), QRS and
    QT (ms) and the width of the ascending T limb at half height (ms)."""
    rec = EcgRecorder()
    feed(rec, [rr] * 30, k=k)
    t_q, _rr, _o, pr, qrs, qt, _k = rec.beats[-5]
    t, x = rec.strip(10.0, noise=False, fs=2000.0)
    out = {"qrs": qrs, "qt": qt}
    for lead in ("V2", "V3"):
        y = x[:, LEAD_INDEX[lead]]
        w_t = (t > t_q + qrs / 1000.0) & (t <= t_q + qt / 1000.0)
        w_u = (t > t_q + qt / 1000.0) & (t <= t_q + qt / 1000.0 + 0.25)
        out[f"t_{lead}"], out[f"u_{lead}"] = float(y[w_t].max()), float(y[w_u].max())
    y = x[:, LEAD_INDEX["V3"]]
    w_t = (t > t_q + qrs / 1000.0) & (t <= t_q + qt / 1000.0)
    i_pk = int(np.argmax(np.where(w_t, y, -np.inf)))
    half = y[i_pk] / 2.0
    j = i_pk
    while y[j] > half:
        j -= 1
    out["t_rise_ms"] = (t[i_pk] - t[j]) * 1000.0
    w_p = (t >= t_q - pr - 0.01) & (t <= t_q - 0.02)
    out["p_II"] = float(x[w_p, LEAD_INDEX["II"]].max())
    return out


def test_hyperkalaemia_sequence():
    """rhythm_ecg.electrolyte.hyperkalaemia_ecg_sequence, ECG-layer part: as K rises, tall narrow-based (peaked) T
    waves and a shorter QT come first (from about 5.5 mmol/L); QRS widening and loss of P waves only above about
    6.5. (PR lengthening, escape rhythms and the sine wave belong to the conduction model.)"""
    f = {k: _beat_features(k) for k in (4.2, 5.4, 6.0, 6.4, 7.0, 7.5, 8.0)}
    # T: hardly changed below 5.5, then tall and peaked
    assert f[5.4]["t_V3"] < 1.1 * f[4.2]["t_V3"]
    assert f[6.0]["t_V3"] > 1.2 * f[4.2]["t_V3"] and f[6.0]["t_rise_ms"] < 0.9 * f[4.2]["t_rise_ms"]
    assert f[7.0]["t_V3"] > f[6.0]["t_V3"]
    assert f[6.0]["qt"] < f[4.2]["qt"]
    # QRS and P unchanged while the T wave is already peaked; widened QRS and fading P above 6.5. (The decaying
    # U wave of the previous beat still reaches into the next P wave, by a few uV, and moves with QT; hence 1 uV.)
    for k in (5.4, 6.0, 6.4):
        assert f[k]["qrs"] == pytest.approx(f[4.2]["qrs"])
        assert f[k]["p_II"] == pytest.approx(f[4.2]["p_II"], abs=1e-3)
    assert f[7.0]["qrs"] > 110.0 and f[7.5]["qrs"] > f[7.0]["qrs"]
    assert f[7.0]["p_II"] < 0.8 * f[4.2]["p_II"]
    assert f[8.0]["p_II"] < 0.01


def test_hypokalaemia_u_wave():
    """rhythm_ecg.electrolyte.hypokalaemia_u_wave: falling K enlarges U and shrinks T; below about 2.7 mmol/L U is
    taller than T in the same lead. Normal U is about 11% of T where it is largest (V2-V3)."""
    f = {k: _beat_features(k) for k in (4.2, 3.5, 3.0, 2.6)}
    ratio = {k: max(f[k]["u_V2"] / f[k]["t_V2"], f[k]["u_V3"] / f[k]["t_V3"]) for k in f}
    assert 0.05 < ratio[4.2] < 0.2
    assert ratio[4.2] < ratio[3.5] < ratio[3.0] < ratio[2.6]
    assert f[4.2]["t_V3"] > f[3.5]["t_V3"] > f[3.0]["t_V3"] > f[2.6]["t_V3"]
    assert ratio[3.0] < 1.0 < ratio[2.6]
    assert f[2.6]["qt"] > f[4.2]["qt"]


def test_ventricular_beats_are_wide_with_discordant_t():
    rec = EcgRecorder()
    feed(rec, [1.7] * 20, origin=cv.ORIGIN_VESC)
    m = rec.measure(seconds=30.0)
    assert m["qrs_ms"] >= 120.0
    # T vector opposes the mean QRS vector of ventricular beats
    p = ecg_params()
    from physio.ecg import heart_vector
    qrs = heart_vector(p["w2_mv"], p["w2_theta"], p["w2_phi"])
    tv = heart_vector(p["wt_mv"], p["wt_theta"], p["wt_phi"])
    assert float(qrs @ tv) < 0.0


def test_af_strip_has_no_p_waves_and_irregular_rr():
    from physio.cvsim import CVSim, calibrate_reflex_reference
    from physio.params import default_params
    s = CVSim(params=default_params(), seed=2)
    calibrate_reflex_reference(s)
    s.settle(20.0)
    s.set_param("rhythm", cv.RHYTHM_AF)
    rec = EcgRecorder()
    for _ in range(4):
        rec.add(s.run(10.0))
    recent = rec.atrial[rec.atrial > rec.t_now - 20.0]
    assert recent.size == 0
    rr = np.diff(rec.beats[rec.beats[:, 0] > rec.t_now - 20.0, 0])
    assert rr.std() / rr.mean() > 0.1


def test_every_ecg_parameter_has_provenance():
    from validation.provenance import entries_of, problems
    assert not problems(entries_of("physio.ecg"))
