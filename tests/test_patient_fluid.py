"""Patient (multi-rate coupling) and the fluid/renal layer: invariants, not realism.

Realism lives in the scorecard (validation/). These tests guard conservation, determinism,
steady state and provenance.
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import yaml

from physio.fluid_renal import PARAMS, FluidRenal
from physio.patient import Patient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def base_snap():
    pt = Patient(seed=3).add(FluidRenal()).initialise()
    return pt.snapshot()


def fresh(snap) -> Patient:
    pt = Patient(seed=3).add(FluidRenal())
    pt.restore(snap)
    return pt


def ledgers(pt):
    fr = pt.module("fluid_renal")
    s = fr.s
    return dict(
        water=fr.body_water(),
        na=s["na_ecf"],
        cl=s["cl_ecf"],
        k=s["k_ecf"] + s["k_icf"],
        w_net=s["w_in"] - s["w_out"],
        na_net=s["na_in"] - s["na_out"],
        cl_net=s["cl_in"] - s["cl_out"],
        k_net=s["k_in"] - s["k_out"],
    )


def test_mass_balance_closes_under_stress(base_snap):
    """Water, Na, Cl and K: change in body content equals the ledger (in - out), through
    infusion, haemorrhage, transfusion, a loop-diuretic block, insulin-like K shift and a binder."""
    pt = fresh(base_snap)
    fr = pt.module("fluid_renal")
    a = ledgers(pt)
    pt.signals.update(iv_ns_ml_min=1000 / 60, loop_block=0.6, k_uptake_mult=1.3, gut_k_binding_mmol_min=0.02)
    pt.advance(1800, mode="fast")
    fr.bleed(pt, 300.0)
    pt.advance(600, mode="fast")
    fr.transfuse(pt, 250.0)
    pt.signals.clear()
    pt.advance(1800, mode="fast")
    b = ledgers(pt)
    for q in ("water", "na", "cl", "k"):
        change = b[q] - a[q]
        net = b[f"{'w' if q == 'water' else q}_net"] - a[f"{'w' if q == 'water' else q}_net"]
        assert change == pytest.approx(net, rel=1e-9, abs=1e-6), q


def test_circulating_volume_tracks_plasma_plus_red_cells(base_snap):
    pt = fresh(base_snap)
    fr = pt.module("fluid_renal")
    pt.signals["iv_lr_ml_min"] = 25.0
    pt.advance(1200, mode="fast")
    s = fr.s
    assert pt.blood_volume() == pytest.approx(s["v_plasma"] + s["v_rbc"], rel=1e-6)


def test_baseline_is_steady(base_snap):
    """A healthy patient on the default diet stays put for 6 h (no drift from calibration)."""
    pt = fresh(base_snap)
    o0 = pt.observe()
    pt.advance(6 * 3600, mode="fast")
    o1 = pt.observe()
    assert o1["serum_na_mmol"] == pytest.approx(o0["serum_na_mmol"], abs=0.3)
    assert o1["serum_k_mmol"] == pytest.approx(o0["serum_k_mmol"], abs=0.05)
    assert o1["serum_creatinine_mgdl"] == pytest.approx(o0["serum_creatinine_mgdl"], rel=0.02)
    assert o1["plasma_volume_ml"] == pytest.approx(o0["plasma_volume_ml"], rel=0.01)
    assert o1["urine_output_ml_cumulative"] == pytest.approx(6 * 64.6, rel=0.1)   # intake-matched
    assert o1["urine_na_mmol_cumulative"] == pytest.approx(6 * 97.0 / 24, rel=0.15)
    assert o1["urine_glucose_g_day"] < 0.5


def test_patient_snapshot_restore_is_exact(base_snap):
    pt = fresh(base_snap)
    pt.signals["iv_ns_ml_min"] = 10.0
    pt.advance(300, mode="full")
    mid = pt.snapshot()
    pt.advance(300, mode="full")
    end1 = pt.observe()
    pt.restore(mid)
    pt.advance(300, mode="full")
    end2 = pt.observe()
    for k, v in end1.items():
        if isinstance(v, float) and np.isfinite(v):
            assert end2[k] == v, k


def test_patient_is_deterministic(base_snap):
    outs = []
    for _ in range(2):
        pt = fresh(base_snap)
        pt.signals["loop_block"] = 0.5
        pt.advance(600, mode="fast")
        outs.append(pt.observe())
    assert outs[0] == outs[1]


def test_every_fluid_param_has_provenance():
    sources = yaml.safe_load(open(os.path.join(ROOT, "validation", "sources.yaml")))
    keys = set(sources) if isinstance(sources, dict) else {s["key"] for s in sources}
    for name, (value, prov, _note) in PARAMS.items():
        assert isinstance(value, float | int), name
        if prov == "structural":
            continue
        if prov.startswith("calibrated:"):
            assert len(prov) > len("calibrated:") + 10, f"{name}: say what it was calibrated to"
            continue
        assert prov in keys, f"{name}: unknown citation key {prov}"
