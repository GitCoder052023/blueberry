import numpy as np

from physio.bedside import (BEDSIDE_DEFAULTS, bedside_params, cuff_offset, cuff_systolic, peripheral_temperature)


def test_no_pending_provenance():
    assert not [k for k, v in BEDSIDE_DEFAULTS.items() if v[1].startswith("pending")]


def test_seeded_readings_repeat():
    def readings(seed):
        rng = np.random.default_rng(seed)
        off = cuff_offset(rng)
        return [cuff_systolic(120.0, rng, offset=off) for _ in range(5)] + [peripheral_temperature(37.0, rng)]
    assert readings(7) == readings(7)
    assert readings(7) != readings(8)


def test_level_effect_crosses_at_pivot():
    p = bedside_params(nibp_patient_sd_mmhg=0.0, nibp_reading_sd_mmhg=0.0)
    rng = np.random.default_rng(0)
    assert cuff_systolic(80.0, rng, p) > 80.0
    assert cuff_systolic(160.0, rng, p) < 160.0
    assert cuff_systolic(p["nibp_pivot_mmhg"], rng, p) == p["nibp_pivot_mmhg"]


def test_patient_offset_persists_reading_noise_small():
    rng = np.random.default_rng(3)
    off = cuff_offset(rng)
    r = np.array([cuff_systolic(130.0, rng, offset=off) for _ in range(400)])
    assert abs(r.std(ddof=1) - BEDSIDE_DEFAULTS["nibp_reading_sd_mmhg"][0]) < 0.5
