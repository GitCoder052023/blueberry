"""The validation machinery itself: target files parse and follow the schema."""
from validation.loader import check_target, load_targets
from validation.scorecard import norm_err


def test_committed_targets_are_valid():
    targets, problems = load_targets(include_drafts=False)
    assert not problems, "\n".join(problems)


def test_schema_rejects_missing_source():
    bad = {"id": "cv.rest.x", "layer": "cardiovascular", "kind": "steady_state", "description": "x",
           "importance": 2, "variable": "map_mmhg", "expected": {"value": 90, "band": [80, 100]}}
    assert any("source" in p for p in check_target(bad))


def test_schema_rejects_inverted_band():
    bad = {"id": "cv.rest.x", "layer": "cardiovascular", "kind": "steady_state", "description": "x",
           "importance": 2, "variable": "map_mmhg", "expected": {"value": 90, "band": [100, 80]},
           "source": {"citation": "c", "url": "https://x", "evidence": "e", "confidence": "high"}}
    assert any("lo > hi" in p for p in check_target(bad))


def test_norm_err():
    assert norm_err(90, (80, 100), 90) == 0.0
    assert norm_err(110, (80, 100), 90) == 1.0
    assert norm_err(70, (80, 100), 90) == 1.0
    assert norm_err(1e9, (80, 100), 90) == 5.0


def test_fit_targets_are_bound_and_same_source():
    import validation.bindings  # noqa: F401  (registers every binding and applies the fit register)
    from validation.calibration import FIT_TARGETS
    from validation.registry import BINDINGS
    ids = {t.id for t in load_targets()[0]}
    for tid in FIT_TARGETS:
        assert tid in ids, tid
        assert tid in BINDINGS and BINDINGS[tid].same_source, tid


def test_phenotype_overrides_apply_on_top_of_defaults():
    import numpy as np
    import pytest

    import physio.cv_core as cv
    from physio import phenotypes
    from physio.params import default_params
    assert np.array_equal(phenotypes.phenotype_params(), default_params())
    phenotypes.PHENOTYPES["_test"] = {"lv_ees": (9.0, "structural", "test only")}
    try:
        p = phenotypes.phenotype_params("_test", a_ia=0.02)
        assert p[cv.PARAM_NAMES.index("lv_ees")] == 9.0 and p[cv.PARAM_NAMES.index("a_ia")] == 0.02
        with pytest.raises(KeyError):
            phenotypes.phenotype_params("no_such_phenotype")
    finally:
        del phenotypes.PHENOTYPES["_test"]
