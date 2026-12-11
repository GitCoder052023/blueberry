"""Drug layer wiring: orders, Loewe additivity on shared targets, renal scaling, snapshot."""
import math

import pytest

from physio.drugs import DrugDef, Drugs, Effect, Target
from physio.drugs.pk import PKModel
from physio.fluid_renal import FluidRenal
from physio.patient import Patient

TARGETS = {"loop_block": Target("loop_block", "signal", emax=1.0, hill=1.0, provenance="structural")}
A = DrugDef("a", "mg", PKModel(v1=10.0, cl=10.0, fe=0.6), (Effect("loop_block", "urine", ec50=0.05),))
B = DrugDef("b", "mg", PKModel(v1=10.0, cl=10.0, fe=0.6), (Effect("loop_block", "urine", ec50=0.01),))


@pytest.fixture(scope="module")
def base():
    pt = Patient(seed=5).add(FluidRenal()).add(Drugs({"a": A, "b": B}, TARGETS)).initialise()
    return pt.snapshot()


def fresh(base):
    pt = Patient(seed=5).add(FluidRenal()).add(Drugs({"a": A, "b": B}, TARGETS))
    pt.restore(base)
    return pt


def test_loewe_additivity(base):
    """b is 5x as potent: 10 mg a + 2 mg b must equal 20 mg a."""
    p1, p2 = fresh(base), fresh(base)
    d1, d2 = p1.module("drugs"), p2.module("drugs")
    d1.give(p1, "a", 10.0)
    d1.give(p1, "b", 2.0)
    d2.give(p2, "a", 20.0)
    p1.advance(120, mode="fast")
    p2.advance(120, mode="fast")
    assert p1.signals["loop_block"] == pytest.approx(p2.signals["loop_block"], rel=1e-3)
    assert 0.0 < p1.signals["loop_block"] < 1.0


def test_signal_returns_to_zero_and_snapshot(base):
    pt = fresh(base)
    d = pt.module("drugs")
    d.infuse(pt, "a", 30.0)
    pt.advance(600, mode="fast")
    snap = pt.snapshot()
    on = pt.signals["loop_block"]
    d.stop(pt, "a")
    pt.advance(6 * 3600, mode="fast")
    assert pt.signals["loop_block"] < 0.01 * on                      # ~8.7 half-lives
    pt.restore(snap)
    assert pt.signals["loop_block"] == on
    assert pt.module("drugs").s["state"]["a"].infusion == 30.0


def test_renal_clearance_follows_gfr(base):
    pt = fresh(base)
    assert pt.module("fluid_renal").gfr_rel() == pytest.approx(
        pt.observe()["gfr_mlmin"] / (FluidRenal().P["gfr0_ml_min_173"] * FluidRenal().P["bsa_ref_m2"] / 1.73),
        rel=1e-6)
