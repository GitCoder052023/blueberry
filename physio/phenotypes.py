"""Chronic patient phenotypes: named parameter sets applied on top of the reference patient (physio/params.py).

Each entry is (value, provenance, note) with the same provenance rule as `physio.params.DEFAULTS`: a key in
validation/sources.yaml, `calibrated:<what it was tuned against>`, or `structural`. `validation.provenance` checks
every phenotype entry.

A phenotype describes a settled chronic state (for example an older adult with long-standing aortic stenosis), so
the experiments re-reference the baroreflex to the phenotype's own resting pressure, as chronic resetting would
(`validation/experiments/cv.py` `reference_sim(seed, phenotype)`). Acute changes (an effusion, a drug, a bleed) are
not phenotypes: experiments and disease modules apply those to a settled patient.
"""
from __future__ import annotations

import numpy as np

from .params import default_params

# phenotype name -> {parameter name: (value, provenance, note)}
PHENOTYPES: dict[str, dict[str, tuple[float, str, str]]] = {}


def phenotype_values(name: str) -> dict[str, float]:
    """The parameter overrides of one phenotype."""
    if name not in PHENOTYPES:
        raise KeyError(f"unknown phenotype {name!r}; known: {sorted(PHENOTYPES)}")
    return {k: v for k, (v, _prov, _note) in PHENOTYPES[name].items()}


def phenotype_params(name: str | None = None, **overrides: float) -> np.ndarray:
    """Parameter vector of the reference patient with a phenotype's overrides, then any explicit overrides."""
    vals = phenotype_values(name) if name else {}
    vals.update(overrides)
    return default_params(**vals)
