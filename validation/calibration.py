"""Scorecard targets that the circulation fit is tuned to.

`tools/calibrate_cv.py` takes many of its goals straight from scorecard targets (each goal's comment names the
target). A pass on such a target shows the fit honours its goal, not independent realism, so the scorecard counts it
as same-source (§8.2). Two kinds are listed:
  - goal:      the target's own value is a fit goal;
  - algebraic: the target's value follows arithmetically from goal targets (same source or same model identity), so
               the fit fixes it as well.
`apply()` runs after every binding is registered (validation/bindings/__init__.py) and sets same_source on each
listed binding. Add an entry whenever a fit goal is taken from a target."""
from __future__ import annotations

from dataclasses import replace

_GOAL = "goal of the circulation fit (tools/calibrate_cv.py)"

FIT_TARGETS: dict[str, str] = {
    # resting haemodynamics (rounds 1-6)
    "cv.rest.hr": _GOAL, "cv.rest.sbp": _GOAL, "cv.rest.dbp": _GOAL, "cv.rest.ci": _GOAL, "cv.rest.svr": _GOAL,
    "cv.rest.rap": _GOAL, "cv.rest.pasp": _GOAL, "cv.rest.mpap": _GOAL, "cv.rest.pcwp": _GOAL,
    "cv.rest.lvedp": _GOAL, "cv.rest.pvr": _GOAL,
    "cv.rest.map": "algebraic: follows from the SBP and DBP goals (same survey)",
    "cv.rest.sv": "algebraic: follows from the CI and HR goals",
    # chamber volumes (CMR, men)
    "cv.cmr.lvedv_male": _GOAL, "cv.cmr.lvef_male": _GOAL, "cv.cmr.rvedv_male": _GOAL, "cv.cmr.rvef_male": _GOAL,
    "cv.cmr.rv_lv_edv_ratio_male": _GOAL,
    "cv.cmr.rvesv_male": "algebraic: follows from the RVEDV and RVEF goals (same cohort)",
    "cv.cmr.rvsv_male": "algebraic: follows from the RVEDV and RVEF goals (same cohort)",
    # volume, regional flows, ventricular mechanics, systolic time, pacing, Starling
    "cv.volume.stressed_fraction": _GOAL, "cv.volume.msfp": _GOAL,
    "cv.flow.cerebral": _GOAL, "cv.flow.renal": _GOAL, "cv.flow.splanchnic": _GOAL,
    "cv.pv.ees": _GOAL, "cv.pv.ea_ees_ratio": _GOAL, "cv.shock.cpo_normal": _GOAL,
    "cv.sti.lvet_index_male": _GOAL, "cv.pv.cardiac_function_curve": _GOAL, "cv.rate.atrial_pacing": _GOAL,
    # left-atrial waves and pulmonary-vein inflow (round 5)
    "cv.la.a_wave_normal": _GOAL, "cv.la.v_wave_normal": _GOAL,
    "cv.la.mean_normal": "algebraic: model LA mean is the PCWP goal",
    "cv.la.v_minus_mean_normal": "algebraic: follows from the v-wave and PCWP goals",
    "cv.pv_flow.sd_ratio_normal": _GOAL, "cv.pv_flow.ar_velocity_normal": _GOAL,
    "cv.pv_flow.ar_duration_normal": _GOAL, "cv.pv_flow.s_velocity_no_mr": _GOAL,
    "cv.pv_flow.d_velocity_no_mr": _GOAL,
    # normal aortic ejection pulse (round 5)
    "cv.flow.aortic_acceleration_time_normal": _GOAL, "cv.flow.aortic_peak_flow_per_sv_normal": _GOAL,
    "cv.flow.aortic_vti_first_third_normal": _GOAL, "cv.flow.aortic_peak_velocity_normal": _GOAL,
    # respiratory variation (rounds 4-6)
    **{f"cv.resp.{k}": _GOAL for k in (
        "rvedv_insp_change_pct", "rvsv_insp_change_pct", "lvedv_exp_change_pct", "lvsv_exp_change_pct",
        "mpa_flow_insp_change_pct", "ivc_flow_endinsp_change_pct", "svc_vti_insp_exp_ratio",
        "tricuspid_e_insp_change_pct", "tricuspid_vti_insp_change_pct", "mitral_e_insp_change_pct",
        "mitral_vti_insp_change_pct")},
    # left atrium and atrial timing (round 6; also marked in validation/bindings/la_phasic.py)
    "cv.la_phasic.max_volume_male": _GOAL,
    "cv.la_phasic.min_volume_male": "same pooled cohorts as the LA-max goal",
    "cv.la_phasic.timing_p_to_lateral_a_prime_onset": "same control groups as the P-to-contraction goal",
    "cv.la_phasic.timing_p_to_septal_a_prime_onset": "same control groups as the P-to-contraction goal",
    "cv.la_phasic.timing_p_to_tricuspid_a_prime_onset": "same control groups as the P-to-contraction goal",
}


def apply(bindings: dict) -> list[str]:
    """Mark every listed, bound target same-source. Returns the listed ids that have no binding."""
    missing = []
    for tid in FIT_TARGETS:
        b = bindings.get(tid)
        if b is None:
            missing.append(tid)
        elif not b.same_source:
            bindings[tid] = replace(b, same_source=True)
    return missing
