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
