"""Guarantees of the laboratory layer (code-enforced, not realism targets)."""
import numpy as np

from physio.labs import ANALYTES, LabService, lab_params


def _no_analytical_error(**overrides):
    zero = {k: 0.0 for k in ("cva_na", "cva_k", "cva_cr", "cva_glu", "cva_hb")}
    return lab_params(**zero, **overrides)


def test_same_seed_same_results_and_snapshot_replays():
    a, b = LabService(seed=4, setting="ed"), LabService(seed=4, setting="ed")
    for lab in (a, b):
        for i in range(20):
            lab.order(i * 3600.0, {"k": 4.2, "na": 140.0, "hs_tni": 12.0})
    ra = a.collect(float("inf"))
    rb = b.collect(float("inf"))
    assert ra == rb
    snap = a.state()
    x = [a.order(1e6 + i, {"k": 4.0}) for i in range(5)]
    first = a.collect(float("inf"))
    a.set_state(snap)
    y = [a.order(1e6 + i, {"k": 4.0}) for i in range(5)]
    assert x == y and a.collect(float("inf")) == first


def test_results_wait_for_their_turnaround():
    lab = LabService(seed=1, setting="ed")
    lab.order(0.0, {"hs_tni": 30.0})
    assert lab.collect(60.0) == []                 # not back after one minute
    done = lab.collect(48 * 3600.0)
    assert len(done) == 1 and done[0]["t_release"] > 0.0


def test_each_test_group_is_released_on_its_own():
    lab = LabService(seed=6)
    oid = lab.order(0.0, {"k": 4.0, "na": 140.0, "hb": 13.0, "hs_tni": 10.0})
    done = lab.collect(1e9)
    assert sorted(r["group"] for r in done) == ["chem", "haem", "tni"]
    assert all(r["id"] == oid for r in done)
    assert [r["t_release"] for r in done] == sorted(r["t_release"] for r in done)
    chem = next(r for r in done if r["group"] == "chem")
    assert set(chem["results"]) == {"k", "na"}


def test_haemolysis_raises_potassium_only_and_is_commented():
    hz = LabService(seed=2, params=_no_analytical_error(fhb_ward_median_gl=0.8, fhb_ward_sd_ln=0.0))
    clean = LabService(seed=2, params=_no_analytical_error(fhb_ward_median_gl=1e-6, fhb_ward_sd_ln=0.0))
    for lab in (hz, clean):
        lab.order(0.0, {"k": 4.0, "na": 140.0})
    h = hz.collect(1e9)[0]
    c = clean.collect(1e9)[0]
    assert h["haemolysed"] and not c["haemolysed"]
    rise = lab_params()["haem_k_per_gl"] * 0.8
    assert abs((h["results"]["k"] - c["results"]["k"]) - rise) <= ANALYTES["k"].resolution + 1e-9
    assert h["results"]["na"] == c["results"]["na"]
    assert "falsely raised" in h["comments"]["k"] and "k" not in c["comments"]


def test_potassium_is_withheld_above_the_haemolysis_limit():
    lab = LabService(seed=5, params=lab_params(fhb_ward_median_gl=2.0, fhb_ward_sd_ln=0.0))
    lab.order(0.0, {"k": 4.0, "na": 140.0})
    r = lab.collect(1e9)[0]
    assert r["results"]["k"] is None and "not reported" in r["comments"]["k"]
    assert r["results"]["na"] is not None


def test_troponin_below_lod_is_reported_as_less_than():
    lab = LabService(seed=3)
    lab.order(0.0, {"hs_tni": 0.2})
    r = lab.collect(1e9)[0]
    assert r["results"]["hs_tni"] is None and r["comments"]["hs_tni"] == "<1.9"


def test_troponin_precision_profile_passes_through_the_published_points():
    p = lab_params()
    lab, a = LabService(params=p), ANALYTES["hs_tni"]
    assert abs(lab.analytical_sd(a, p["tni_p99"]) / p["tni_p99"] - p["cva_tni_p99"] / 100.0) < 1e-9
    assert abs(lab.analytical_sd(a, p["tni_c10"]) / p["tni_c10"] - 0.10) < 1e-9


def test_biological_variation_is_stationary():
    """Started from its stationary distribution, the log deviation keeps the same spread over time."""
    devs0, devs1 = [], []
    for i in range(400):
        lab = LabService(seed=100 + i)
        devs0.append(np.log(lab.biological_value("k", 4.0) / 4.0))
        lab.advance_to(30 * 86400.0)
        devs1.append(np.log(lab.biological_value("k", 4.0) / 4.0))
    sd = lab_params()["cvi_k"] / 100.0
    assert abs(np.std(devs0) - sd) < 0.15 * sd and abs(np.std(devs1) - sd) < 0.15 * sd


def test_every_lab_parameter_has_provenance():
    from validation.provenance import entries_of, problems
    assert not problems(entries_of("physio.labs"))
