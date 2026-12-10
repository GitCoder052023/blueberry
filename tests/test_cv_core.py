"""Guarantees of the cardiovascular core (code-enforced, not realism targets)."""
import numpy as np
import pytest
import yaml

import physio.cv_core as cv
from physio.cvsim import CVSim, observables
from physio.params import DEFAULTS, default_params


@pytest.fixture(scope="module")
def settled():
    s = CVSim(params=default_params(), seed=1)
    s.settle(40.0)
    return s.snapshot()


def fresh(snap, **over):
    s = CVSim(params=default_params(**over), seed=snap["seed"])
    s.restore(snap)
    for k, v in over.items():
        s.set_param(k, v)
    return s


def test_blood_volume_conserved(settled):
    s = fresh(settled)
    v0 = s.blood_volume()
    s.run(120.0)
    assert abs(s.blood_volume() - v0) / v0 < 1e-9


def test_blood_volume_conserved_in_af_and_lesions(settled):
    s = fresh(settled, rhythm=1.0, mv_reg=0.3, av_eoa=0.8, peri_veff=150.0)
    v0 = s.blood_volume()
    s.run(60.0)
    assert abs(s.blood_volume() - v0) / v0 < 1e-9


def test_deterministic_same_seed(settled):
    a = fresh(settled, rhythm=1.0)
    b = fresh(settled, rhythm=1.0)
    ra, rb = a.run(30.0), b.run(30.0)
    assert np.array_equal(a.y, b.y)
    assert np.array_equal(ra.beats, rb.beats)


def test_different_seed_changes_af(settled):
    a = fresh(settled, rhythm=1.0)
    b = fresh(settled, rhythm=1.0)
    b.rng = np.random.default_rng(12345)
    a.run(30.0)
    b.run(30.0)
    assert not np.array_equal(a.y, b.y)


def test_snapshot_restore_roundtrip(settled):
    s = fresh(settled, rhythm=1.0)
    s.run(5.0)
    snap = s.snapshot()
    r1 = s.run(20.0)
    y1 = s.y.copy()
    s.restore(snap)
    r2 = s.run(20.0)
    assert np.array_equal(y1, s.y)
    assert np.array_equal(r1.beats, r2.beats)


def test_timestep_convergence(settled):
    """Halving dt changes key observables by < 1%."""
    a = fresh(settled)
    b = fresh(settled)
    b.dt = a.dt / 2.0
    oa = observables(a.run(20.0))
    ob = observables(b.run(20.0))
    for k in ("map_mmhg", "co_lpm", "hr_bpm", "lvedv_ml", "pcwp_mmhg", "sbp_mmhg"):
        assert abs(oa[k] - ob[k]) <= 0.01 * max(abs(ob[k]), 1.0), (k, oa[k], ob[k])


def test_physiological_bounds_at_rest(settled):
    o = observables(fresh(settled).run(20.0))
    assert 40 < o["hr_bpm"] < 120
    assert 60 < o["map_mmhg"] < 120
    assert 3.0 < o["co_lpm"] < 9.0
    assert all(np.isfinite(v) for v in o.values())


def test_every_parameter_has_provenance():
    with open("validation/sources.yaml") as f:
        sources = yaml.safe_load(f)
    assert set(DEFAULTS) == set(cv.PARAM_NAMES), "params.py and cv_core.PARAM_NAMES disagree"
    for name, (_v, prov, _note) in DEFAULTS.items():
        assert prov, name
        head = prov.split(":")[0]
        if head in ("calibrated", "structural"):
            if head == "calibrated":
                assert ":" in prov and prov.split(":", 1)[1].strip(), f"{name}: say what it was calibrated to"
            continue
        assert head in sources, f"{name}: provenance key {head!r} not in validation/sources.yaml"


def test_abrupt_large_effusion_stays_finite(settled):
    """An instant 400 mL effusion target with a stiff pericardium used to diverge."""
    s = fresh(settled, peri_lam=0.03, peri_veff=400.0)
    s.run(60.0)
    assert np.all(np.isfinite(s.y))
    assert abs(s.get_state("v_eff") - 400.0) < 1e-6


def _mean_state(s, name, seconds=10.0, step=0.02):
    """Time average of one state variable over the next `seconds` of simulation."""
    vals = []
    for _ in range(int(round(seconds / step))):
        s.run(step)
        vals.append(s.get_state(name))
    return float(np.mean(vals))


def test_septum_shifts_left_with_rv_pressure_overload(settled):
    """Raising pulmonary vascular resistance loads the RV and moves the septum toward the LV. Compared as
    the time-averaged septal position: a single end-of-run snapshot lands at an arbitrary point of a beat,
    and with heart-rate variability on, at a different point in each run."""
    base = fresh(settled)
    base.run(50.0)
    v0 = _mean_state(base, "v_spt")
    s = fresh(settled, r_pa_pc=0.0436 * 6)
    s.run(50.0)
    assert _mean_state(s, "v_spt") < v0 - 0.5


def test_double_hill_activation_peaks_at_one_and_scales_with_rr():
    """The double-Hill ventricular activation is normalised to a peak of exactly 1 (within grid error) and
    its time to peak shortens with heart rate by the same sqrt(RR) rule as the raised cosine."""
    t1, t2, m1, m2 = 0.3008, 0.5054, 1.32, 21.9
    peaks = []
    for s in (1.0, 0.8):
        k = cv._dhill_norm(t1 * s, t2 * s, m1, m2)
        tt = np.linspace(0.0, 2.0 * t2 * s, 20001)
        e = np.array([cv._vact(x, 0.3, 0.2, 1.0, t1 * s, t2 * s, m1, m2, k) for x in tt])
        assert abs(e.max() - 1.0) < 1e-3
        assert e[0] == 0.0 and e[-1] < 1e-5
        peaks.append(tt[np.argmax(e)])
    assert abs(peaks[1] / peaks[0] - 0.8) < 0.01
