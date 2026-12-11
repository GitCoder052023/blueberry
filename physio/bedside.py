"""Bedside measurements as the clinician receives them: cuff blood pressure and peripheral thermometers (later:
oximetry, counted respiratory rate, monitor alarms). Each reading is a function of the true value with published
error structure (verified values: validation/params/bedside.yaml).

Cuff systolic error has three parts:
- a level effect: the cuff reads high in hypotension and low in hypertension, crossing zero at nibp_pivot_mmhg;
- a persistent per-patient offset: most of the scatter between cuff and arterial line is stable within a patient
  (site, arm and vessel properties), so it is drawn once per patient with cuff_offset();
- reading-to-reading noise: the small scatter of repeated cuff readings within a visit.
Modelling choice (structural): a manual auscultatory reading shares the level effect and the patient offset with the
oscillometric cuff (both measure at the brachial artery under a cuff) and differs from it only by reading noise.
That is why validated devices agree with auscultation far better than either agrees with an arterial line.
"""
from __future__ import annotations

import numpy as np

# name: (value, provenance, note)
BEDSIDE_DEFAULTS: dict[str, tuple[float, str, str]] = {
    # oscillometric cuff vs intra-arterial systolic
    "nibp_pivot_mmhg": (111.0, "wax2011", "invasive systolic at which the mean cuff error changes sign (cuff reads "
                                          "high below it and low above it)"),
    "nibp_slope": (-0.26, "lehman2013", "mean cuff minus invasive systolic per mmHg of invasive systolic. The ICU "
                                        "regression is -0.30 per mmHg of the cuff-line average; on the invasive axis "
                                        "b = b_avg / (1 - b_avg / 2) = -0.26 (own arithmetic). Seidlerova 2019: -0.21 "
                                        "in cardiogenic shock; Wax 2011: -0.32 (table not verified)"),
    "nibp_patient_sd_mmhg": (13.0, "lehman2013", "SD of a patient's persistent cuff-vs-artery systolic offset: single-"
                                                 "pair residual SD 12.9-14.5 mmHg (limits of agreement / 3.92) less "
                                                 "the reading-to-reading part, sqrt(13.5^2 - 3.5^2) (own arithmetic)"),
    "nibp_reading_sd_mmhg": (3.47, "mamun2026", "reading-to-reading SD of repeated cuff systolic readings within a "
                                                "visit (within-subject SD, 9,275 adults)"),
    # peripheral thermometer vs core
    "temp_sd_c": (0.74, "niven2015", "SD of peripheral minus central temperature: pooled 95% limits -1.44 to 1.46 C "
                                     "in febrile adults, half-width / 1.96 (own arithmetic); pools all devices"),
}


def bedside_params(**overrides: float) -> dict[str, float]:
    p = {k: v[0] for k, v in BEDSIDE_DEFAULTS.items()}
    for k, v in overrides.items():
        if k not in p:
            raise KeyError(f"unknown bedside parameter {k!r}")
        p[k] = float(v)
    return p


def cuff_offset(rng: np.random.Generator, p: dict[str, float] | None = None) -> float:
    """A patient's persistent cuff-vs-artery systolic offset (mmHg); draw once per patient."""
    p = p or bedside_params()
    return p["nibp_patient_sd_mmhg"] * float(rng.standard_normal())


def cuff_systolic(true_sbp: float, rng: np.random.Generator, p: dict[str, float] | None = None,
                  offset: float = 0.0) -> float:
    """Oscillometric cuff systolic for a given intra-arterial systolic: level effect (reads high in hypotension and
    low in hypertension, zero at nibp_pivot_mmhg), the patient's offset (cuff_offset) and reading noise."""
    p = p or bedside_params()
    bias = p["nibp_slope"] * (true_sbp - p["nibp_pivot_mmhg"])
    return true_sbp + bias + offset + p["nibp_reading_sd_mmhg"] * float(rng.standard_normal())


def auscultatory_systolic(true_sbp: float, rng: np.random.Generator, p: dict[str, float] | None = None,
                          offset: float = 0.0) -> float:
    """Manual auscultatory systolic (the reference in device-validation studies): same level effect and patient
    offset as the cuff, independent reading noise (structural; see module docstring)."""
    return cuff_systolic(true_sbp, rng, p, offset)


def peripheral_temperature(core_c: float, rng: np.random.Generator, p: dict[str, float] | None = None) -> float:
    p = p or bedside_params()
    return core_c + p["temp_sd_c"] * float(rng.standard_normal())
