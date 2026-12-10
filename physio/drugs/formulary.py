"""Formulary: drug definitions built from verified, cited parameters.

Provenance strings (checked by tests/test_provenance.py):
  "params:<file>:<drug>.<param>"   a parameter in validation/params/<file>.yaml that passed independent
                                   verification (tools/merge_verified_params.py)
  "<key>"                          a key of validation/sources.yaml
  "calibrated:<anchor>"            tuned; names what it was tuned against (target ids or a source key)

PK values are for a 70 kg adult (physio/drugs/pk.py scales them by weight).
"""
from __future__ import annotations

from . import DrugDef, Effect, Target
from .pk import PKModel

# ----------------------------------------------------------------------------- shared targets
TARGETS: dict[str, Target] = {
    # NKCC2 in the thick ascending limb, reached from the tubular lumen: the driver is the rate at which
    # unchanged loop diuretic enters the urine. One sigmoid for all loop diuretics (Loewe additivity).
    "loop_block": Target(
        "loop_block", "signal", emax=1.0, hill=3.0,
        provenance="calibrated:wakelkamp1997 sigmoid Emax of natriuresis on urinary furosemide excretion "
                   "(infusion slope 4.1, bolus 2.1); hill set between them"),
}

# ----------------------------------------------------------------------------- furosemide
# Total clearance 164 mL/min (9.84 L/h), 66% renal; Vss 109 mL/kg (7.63 L at 70 kg); terminal
# half-life about 2 h. A two-compartment split (V1 4.0 L, V2 3.63 L, Q 1.72 L/h) reproduces Vss and a
# terminal half-life of about 1.75 h with these clearances.
FUROSEMIDE = DrugDef(
    name="furosemide", unit="mg",
    pk=PKModel(v1=4.0, cl=9.84, fe=0.662, v2=3.63, q2=1.72, ka=1.6, f_oral=0.64),
    effects=(Effect("loop_block", "urine", ec50=0.090,
                    provenance="calibrated:wakelkamp1997 Table 3 natriuresis EC50 68 (infusion) to 137 (bolus) "
                               "ug/min urinary excretion"),),
    provenance={
        "cl": "params:drugs_renal:furosemide.total_plasma_clearance",
        "fe": "params:drugs_renal:furosemide.renal_fraction_of_clearance",
        "v1+v2": "params:drugs_renal:furosemide.volume_of_distribution_ss",
        "v1/v2/q2 split": "calibrated:terminal half-life 1.5-2 h (params:drugs_renal:furosemide.terminal_half_life)",
        "f_oral": "params:drugs_renal:furosemide.oral_bioavailability_label",
        "ka": "calibrated:fasted oral tmax 0.69 h (params:drugs_renal:furosemide.tmax_oral_fasted)",
    },
)

FORMULARY: dict[str, DrugDef] = {d.name: d for d in (FUROSEMIDE,)}
