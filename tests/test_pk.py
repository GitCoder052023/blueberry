"""Exactness checks for the linear PK engine (physio/drugs/pk.py)."""
import math

import numpy as np
import pytest

from physio.drugs.pk import CENT, DrugState, PK, PKModel, emax, half_life_from


def run(pk, st, hours, dt_h=1 / 60, gfr_rel=1.0):
    for _ in range(int(round(hours / dt_h))):
        pk.step(st, dt_h, gfr_rel)


def test_one_compartment_bolus_half_life():
    pk = PK(PKModel(v1=20.0, cl=10.0))
    st = DrugState()
    pk.bolus(st, 100.0)
    t_half = half_life_from(20.0, 10.0)
    run(pk, st, t_half, dt_h=t_half / 50)
    assert pk.cp(st) == pytest.approx(2.5, rel=1e-9)


def test_infusion_steady_state_and_ledger():
    pk = PK(PKModel(v1=10.0, cl=5.0, v2=30.0, q2=8.0))
    st = DrugState(infusion=50.0)
    run(pk, st, 250.0, dt_h=0.25)                                     # terminal t1/2 ~7.7 h
    assert pk.cp(st) == pytest.approx(50.0 / 5.0, rel=1e-6)          # Css = R / CL
    in_body = st.x[:4].sum()
    assert st.given == pytest.approx(in_body + st.eliminated, rel=1e-3)


def test_step_size_independence():
    m = PKModel(v1=10.0, cl=3.0, v2=40.0, q2=6.0, ka=1.2, f_oral=0.6)
    a, b = PK(m), PK(m)
    sa, sb = DrugState(), DrugState()
    a.bolus(sa, 80.0, "oral")
    b.bolus(sb, 80.0, "oral")
    run(a, sa, 6.0, dt_h=1 / 360)
    run(b, sb, 6.0, dt_h=0.5)
    assert np.allclose(sa.x, sb.x, rtol=1e-9, atol=1e-12)


def test_oral_bioavailability_auc():
    m = PKModel(v1=15.0, cl=6.0, ka=2.0, f_oral=0.5)
    pk, st = PK(m), DrugState()
    pk.bolus(st, 100.0, "oral")
    auc, dt = 0.0, 1 / 60
    for _ in range(int(48 / dt)):
        c0 = pk.cp(st)
        pk.step(st, dt)
        auc += 0.5 * (c0 + pk.cp(st)) * dt
    assert auc == pytest.approx(0.5 * 100.0 / 6.0, rel=1e-3)           # AUC = F*Dose/CL


def test_renal_scaling():
    m = PKModel(v1=30.0, cl=6.0, fe=0.8)
    pk = PK(m)
    st1, st2 = DrugState(), DrugState()
    pk.bolus(st1, 100.0)
    pk.bolus(st2, 100.0)
    run(pk, st1, 5.0, dt_h=0.1, gfr_rel=1.0)
    run(pk, st2, 5.0, dt_h=0.1, gfr_rel=0.0)
    k_anuric = 6.0 * 0.2 / 30.0
    assert pk.cp(st2) == pytest.approx(100.0 / 30.0 * math.exp(-k_anuric * 5.0), rel=1e-9)
    assert pk.cp(st1) < pk.cp(st2)
    assert st2.renal_excreted == pytest.approx(0.0, abs=1e-12)


def test_effect_site_lags_plasma():
    pk = PK(PKModel(v1=10.0, cl=5.0, ke0=math.log(2) / (10 / 60)))  # effect-site t1/2 10 min
    st = DrugState(infusion=10.0)
    pk.step(st, 10 / 60)
    assert 0.0 < pk.ce(st) < pk.cp(st)
    run(pk, st, 40.0, dt_h=0.5)
    assert pk.ce(st) == pytest.approx(pk.cp(st), rel=1e-6)


def test_weight_scaling():
    m = PKModel(v1=20.0, cl=10.0)
    pk = PK(m, weight_kg=140.0)
    assert pk.v1 == pytest.approx(40.0)
    assert pk.cl == pytest.approx(10.0 * 2 ** 0.75)


def test_emax():
    assert emax(0.0, 1.0, 2.0) == 0.0
    assert emax(2.0, 1.0, 2.0) == pytest.approx(0.5)
    assert emax(1e9, 0.7, 2.0, 2.0) == pytest.approx(0.7)
