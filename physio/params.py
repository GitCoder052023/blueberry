"""Default parameters for the reference patient, with provenance.

Every entry is (value, provenance, note). Provenance is one of:
  * a source key in validation/sources.yaml (e.g. "ursino1998"),
  * "calibrated:<what it was tuned against>" for values fitted so the model hits
    cited realism targets (the targets themselves carry the citations),
  * "structural" for numerical/scaling choices with no physiological meaning.

Reference patient: healthy adult male, 40 y, 70 kg, 175 cm, supine, at rest.
Calibration targets (to be replaced by cited targets from validation/targets):
HR ~65-70, BP ~120/80 (MAP ~93), CO ~5.5 L/min, LVEDV ~140 mL, LVEF ~60%,
RAP ~4, PA ~25/10, PCWP ~8, blood volume ~70 mL/kg.
"""
from __future__ import annotations

import math

import numpy as np

from . import cv_core as cv

# name: (value, provenance, note)
DEFAULTS: dict[str, tuple[float, str, str]] = {
    # ---------------- chambers ----------------------------------------------
    "lv_ees": (1.46484, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", "end-systolic elastance; human normal ~2 mmHg/mL"),
    "lv_vd": (-8.91866, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", "ESPVR volume intercept"),
    "lv_p0": (1.9947, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", "EDPVR scale"),
    "lv_lam": (0.0193631, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", "EDPVR stiffness"),
    "lv_v0": (23.0817, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", "EDPVR zero-pressure volume"),
    "rv_ees": (0.99788, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", "RV end-systolic elastance"),
    "rv_vd": (24.0, "calibrated:RV end-systolic volume near adult CMR norms (no scorecard target yet)", ""),
    "rv_p0": (2.56366, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "rv_lam": (0.0154672, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "rv_v0": (40.0, "calibrated:RVEDP vs RVEDV", ""),
    "la_ees": (0.519194, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "la_vd": (10.0, "calibrated:LA end-systolic volume / atrial kick share of LV filling", ""),
    "la_p0": (0.2173, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "la_lam": (0.097938, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "la_v0": (20.0, "calibrated:LA minimum volume", ""),
    "ra_ees": (0.25, "calibrated:right-atrial a-wave and mean RA pressure (cv.rest.rap)", ""),
    "ra_vd": (10.0, "calibrated:RA end-systolic volume / RA a-wave", ""),
    "ra_p0": (0.5, "calibrated:RAP vs RA volume", ""),
    "ra_lam": (0.0779462, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "ra_v0": (20.0, "calibrated:RA minimum volume", ""),
    # ---------------- interventricular septum ------------------------------------
    "spt_ees": (48.754, "smith2004", "septal end-systolic elastance, mmHg/mL"),
    "spt_vd": (2.0, "smith2004", "mL"),
    "spt_p0": (0.555, "calibrated:smith2004 P0=1.1101 halved so the symmetric sinh passive curve keeps "
                      "the published small-deflection stiffness and allows septal inversion", "mmHg"),
    "spt_lam": (0.435, "smith2004", "1/mL"),
    "spt_v0": (2.0, "smith2004", "mL"),
    # ---------------- activation timing ----------------------------------------
    "tc_v": (0.28, "calibrated:LV ejection time vs HR", "s at RR=1 s; scales with sqrt(RR)"),
    "tr_v": (0.19143, "calibrated:cv fit r2 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, nagueh2009 E/A and DT", "s at RR=1 s; scales with sqrt(RR)"),
    "tc_a": (0.08, "calibrated:atrial systole duration", "s"),
    "tr_a": (0.08, "calibrated:atrial systole duration", "s"),
    "pr": (0.16, "calibrated:normal PR interval", "s from atrial to ventricular activation"),
    # ---------------- pericardium -------------------------------------------------
    "peri_p0": (0.5, "calibrated:normal pericardial pressure ~0", ""),
    "peri_lam": (0.01827, "calibrated:acute tamponade with ~150-200 mL effusion", ""),
    "peri_v0": (382.0, "calibrated:normal total heart volume", ""),
    "peri_veff": (0.0, "structural", "target effusion volume, mL (disease module sets this)"),
    "peri_rate": (10.0, "structural", "max effusion accumulation/drainage rate, mL/s (numerical "
                                      "safety; keeps abrupt changes physical)"),
    # ---------------- valves -------------------------------------------------------
    "mv_eoa": (4.5, "calibrated:normal mitral valve area 4-6 cm2", "cm2"),
    "mv_l": (0.000180939, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", "mmHg s2/mL"),
    "mv_r": (0.001, "structural", ""),
    "mv_reg": (0.0, "structural", "regurgitant orifice cm2 (0 = competent)"),
    "av_eoa": (3.5, "calibrated:normal aortic valve area 3-4 cm2", "cm2"),
    "av_l": (3.0e-4, "calibrated:aortic ejection flow profile (peak at ~1/3 of ejection)", ""),
    "av_r": (0.001, "structural", ""),
    "av_reg": (0.0, "structural", ""),
    "tv_eoa": (6.0, "calibrated:normal tricuspid area (larger than mitral)", ""),
    "tv_l": (0.000149454, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "tv_r": (0.001, "structural", ""),
    "tv_reg": (0.0, "structural", ""),
    "pv_eoa": (3.5, "calibrated:normal pulmonary valve area; no resting RV-PA gradient", ""),
    "pv_l": (1.5e-4, "calibrated:pulmonary ejection flow profile", ""),
    "pv_r": (0.001, "structural", ""),
    "pv_reg": (0.0, "structural", ""),
    # ---------------- systemic vasculature --------------------------------------------
    "ao_c": (0.538136, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", "mL/mmHg (thoracic aorta)"),
    "ao_v0": (51.0, "calibrated:blood volume distribution", "mL"),
    "r_ao_sa": (0.015, "calibrated:aortic root to arterial-tree pressure drop (small)", ""),
    "sa_c": (0.852258, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "sa_v0": (488.0, "calibrated:blood volume distribution", ""),
    "cer_ra": (5.99749, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "cer_c": (3.0, "calibrated:cerebral blood volume ~ 100 mL", ""),
    "cer_v0": (70.0, "calibrated:cerebral blood volume ~ 100 mL", ""),
    "cer_rv": (0.4, "calibrated:cerebral venous pressure a few mmHg above CVP", ""),
    "ren_ra": (4.14391, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "ren_c": (5.0, "calibrated:renal blood volume", ""),
    "ren_v0": (100.0, "calibrated:renal blood volume", ""),
    "ren_rv": (0.26, "calibrated:renal venous pressure a few mmHg above CVP", ""),
    "spl_ra": (3.4462, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "spl_c": (62.3632, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "spl_v0": (805.287, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "spl_rv": (0.207053, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "oth_ra": (2.06565, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "oth_c": (59.8417, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "oth_v0": (1346.9, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "oth_rv": (0.182733, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "cor_r": (16.8, "calibrated:resting coronary flow ~250 mL/min (~4-5% of CO)", "autoregulated by coronary module"),
    "cor_k": (4.0, "calibrated:systolic coronary flow impediment", ""),
    "vc_c": (15.0, "calibrated:great-vein compliance; CVP response to volume", "thoracic great veins"),
    "vc_v0": (103.0, "calibrated:great-vein volume at CVP ~ 3-4 mmHg", ""),
    "r_vc_ra": (0.0114, "calibrated:small great-vein to RA gradient", ""),
    # ---------------- pulmonary vasculature -----------------------------------------------
    "pa_c": (2.64837, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "pa_v0": (51.0, "calibrated:pulmonary arterial blood volume", ""),
    "r_pa_pc": (0.0484254, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "pc_c": (5.0, "calibrated:pulmonary capillary blood volume ~ 75-100 mL", ""),
    "pc_v0": (41.0, "calibrated:pulmonary capillary blood volume ~ 75-100 mL", ""),
    "r_pc_pv": (0.0346098, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "pv_c": (10.5558, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", ""),
    "pv_v0": (112.0, "calibrated:pulmonary blood volume ~ 450-500 mL", ""),
    "r_pv_la": (0.0109, "calibrated:small pulmonary-vein to LA gradient", ""),
    # ---------------- thorax ---------------------------------------------------------
    "pit0": (-3.7, "calibrated:end-expiratory pleural pressure ~-5 cmH2O", "mmHg"),
    "pit_amp": (2.2, "calibrated:quiet-breathing pleural swing", "mmHg"),
    "resp_rate": (14.0, "calibrated:normal respiratory rate", "breaths/min"),
    "k_abd": (0.0, "structural", "abdominal pressure rise per mmHg inspiratory fall in pleural pressure "
                                 "(splanchnic venous pump). Mechanism switch: 0 until calibrated against "
                                 "a cited abdominal-pressure-swing target"),
    # ---------------- baroreflex (Ursino 1998 structure and afferent/efferent constants) --------
    "br_on": (1.0, "structural", ""),
    "br_pn": (92.0, "ursino1998", "set-point of carotid sinus pressure"),
    "br_ka": (9.46098, "calibrated:baroreflex fit r1 (tools/calibrate_reflex.py) to auto.baro.young_men_cardiac_gain, auto.valsalva.ratio_young_men, auto.valsalva.strain_duration_response, auto.valsalva.phases, auto.hrv.sdnn_5min, auto.hrv.rmssd_5min, auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio, auto.baro.control_spontaneous_gain", ""),
    "br_fmin": (2.52, "ursino1998", "spikes/s"),
    "br_fmax": (47.78, "ursino1998", ""),
    "br_tauz": (6.37, "ursino1998", "s, derivative time constant"),
    "br_taup": (2.076, "ursino1998", "s"),
    "br_fes0": (16.11, "ursino1998", ""),
    "br_fesinf": (2.10, "ursino1998", ""),
    "br_kes": (0.0675, "ursino1998", ""),
    "br_fev0": (3.2, "ursino1998", ""),
    "br_fevinf": (6.3, "ursino1998", ""),
    "br_fcs0": (25.0, "ursino1998", ""),
    "br_kev": (7.06, "ursino1998", ""),
    "br_fesmin": (2.66, "ursino1998", ""),
    "br_sigref": (0.0, "structural", "computed: sympathetic sigma at the set-point"),
    "br_fevref": (0.0, "structural", "computed: vagal firing at the set-point"),
    # relative gains = Ursino absolute gain / Ursino resting effector value
    "g_elv": (0.19707, "calibrated:baroreflex fit r1 (tools/calibrate_reflex.py) to auto.baro.young_men_cardiac_gain, auto.valsalva.ratio_young_men, auto.valsalva.strain_duration_response, auto.valsalva.phases, auto.hrv.sdnn_5min, auto.hrv.rmssd_5min, auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio, auto.baro.control_spontaneous_gain", "0.475/2.915 relative change per unit sigma"),
    "tau_elv": (8.0, "ursino1998", "s"),
    "d_elv": (2.0, "ursino1998", "s"),
    "g_erv": (0.485439, "calibrated:baroreflex fit r1 (tools/calibrate_reflex.py) to auto.baro.young_men_cardiac_gain, auto.valsalva.ratio_young_men, auto.valsalva.strain_duration_response, auto.valsalva.phases, auto.hrv.sdnn_5min, auto.hrv.rmssd_5min, auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio, auto.baro.control_spontaneous_gain", "0.282/1.722"),
    "tau_erv": (8.0, "ursino1998", ""),
    "d_erv": (2.0, "ursino1998", ""),
    "g_rspl": (0.267391, "calibrated:baroreflex fit r1 (tools/calibrate_reflex.py) to auto.baro.young_men_cardiac_gain, auto.valsalva.ratio_young_men, auto.valsalva.strain_duration_response, auto.valsalva.phases, auto.hrv.sdnn_5min, auto.hrv.rmssd_5min, auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio, auto.baro.control_spontaneous_gain", "0.695/3.255"),
    "tau_rspl": (6.0, "ursino1998", ""),
    "d_rspl": (2.0, "ursino1998", ""),
    "g_roth": (1.38843, "calibrated:baroreflex fit r1 (tools/calibrate_reflex.py) to auto.baro.young_men_cardiac_gain, auto.valsalva.ratio_young_men, auto.valsalva.strain_duration_response, auto.valsalva.phases, auto.hrv.sdnn_5min, auto.hrv.rmssd_5min, auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio, auto.baro.control_spontaneous_gain", "0.53/1.3635"),
    "tau_roth": (6.0, "ursino1998", ""),
    "d_roth": (2.0, "ursino1998", ""),
    "g_vuspl": (-214.875, "calibrated:baroreflex fit r1 (tools/calibrate_reflex.py) to auto.baro.young_men_cardiac_gain, auto.valsalva.ratio_young_men, auto.valsalva.strain_duration_response, auto.valsalva.phases, auto.hrv.sdnn_5min, auto.hrv.rmssd_5min, auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio, auto.baro.control_spontaneous_gain", "-265.4 mL scaled by unstressed-volume ratio 750/1143"),
    "tau_vuspl": (20.0, "ursino1998", ""),
    "d_vuspl": (5.0, "ursino1998", ""),
    "g_vuoth": (-377.511, "calibrated:baroreflex fit r1 (tools/calibrate_reflex.py) to auto.baro.young_men_cardiac_gain, auto.valsalva.ratio_young_men, auto.valsalva.strain_duration_response, auto.valsalva.phases, auto.hrv.sdnn_5min, auto.hrv.rmssd_5min, auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio, auto.baro.control_spontaneous_gain", "-107.5 mL scaled by 1185/1418"),
    "tau_vuoth": (20.0, "ursino1998", ""),
    "d_vuoth": (5.0, "ursino1998", ""),
    "g_ts": (-0.0540068, "calibrated:baroreflex fit r1 (tools/calibrate_reflex.py) to auto.baro.young_men_cardiac_gain, auto.valsalva.ratio_young_men, auto.valsalva.strain_duration_response, auto.valsalva.phases, auto.hrv.sdnn_5min, auto.hrv.rmssd_5min, auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio, auto.baro.control_spontaneous_gain", "s per unit sigma (absolute)"),
    "tau_ts": (2.0, "ursino1998", ""),
    "d_ts": (2.0, "ursino1998", ""),
    "g_tv": (0.0977121, "calibrated:baroreflex fit r1 (tools/calibrate_reflex.py) to auto.baro.young_men_cardiac_gain, auto.valsalva.ratio_young_men, auto.valsalva.strain_duration_response, auto.valsalva.phases, auto.hrv.sdnn_5min, auto.hrv.rmssd_5min, auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio, auto.baro.control_spontaneous_gain", "s per spike/s (absolute)"),
    "tau_tv": (1.5, "ursino1998", ""),
    "d_tv": (0.2, "ursino1998", ""),
    "t0_heart": (0.573546, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT",
                 "intrinsic (denervated) heart period"),
    # ---------------- multipliers (drugs, disease, slow layers) -----------------------
    "m_elv": (1.0, "structural", ""),
    "m_erv": (1.0, "structural", ""),
    "m_ela": (1.0, "structural", ""),
    "m_era": (1.0, "structural", ""),
    "m_rspl": (1.0, "structural", ""),
    "m_roth": (1.0, "structural", ""),
    "m_rren": (1.0, "structural", ""),
    "m_rcer": (1.0, "structural", ""),
    "m_vu": (1.0, "structural", ""),
    "m_hp": (1.0, "structural", ""),
    # ---------------- rhythm ---------------------------------------------------------------
    "rhythm": (0.0, "structural", "0 sinus, 1 AF, 2 CHB, 3 VT, 4 arrest"),
    "af_rate": (7.0, "calibrated:AF ventricular rate untreated", "atrial impulses/s reaching AV node"),
    "avn_erp": (0.30, "calibrated:AF ventricular rate untreated", "s"),
    "avn_pcond": (0.6, "calibrated:AF ventricular rate untreated", ""),
    "avn_delay": (0.12, "calibrated:AV nodal conduction time in AF", "s"),
    "avn_conceal": (0.3, "calibrated:AF RR irregularity", ""),
    "esc_j_rate": (42.0, "msd_avblock", "bpm, junctional escape in complete heart block (midpoint of the quoted 35-50)"),
    "esc_v_rate": (30.0, "msd_avblock", "bpm, ventricular escape in complete heart block (midpoint of the quoted 20-40)"),
    "esc_site": (0.0, "structural", "complete heart block escape site: 0 junctional (AV-nodal block), 1 ventricular (block in or below the His bundle)"),
    "vt_rate": (180.0, "calibrated:typical monomorphic VT rate", "bpm"),
    "vt_eff": (0.6, "calibrated:BP during sustained VT", "contractile efficiency in VT"),
    "tilt": (0.0, "structural", "reserved"),
    "pace_rate": (0.0, "structural", "atrial pacing rate, bpm (0 = sinus node)"),
    "iap0": (1.87715, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", "intra-abdominal pressure, mmHg; placeholder that disables the waterfall until calibrated"),
    "ivc_oth_frac": (0.6, "calibrated:IVC carries about two-thirds of venous return together with splanchnic and renal flow", ""),
    "iap_ext": (0.0, "structural", "added intra-abdominal pressure (straining), mmHg; 0 at rest"),
    "rsa_k": (0.330957, "calibrated:baroreflex fit r1 (tools/calibrate_reflex.py) to auto.baro.young_men_cardiac_gain, auto.valsalva.ratio_young_men, auto.valsalva.strain_duration_response, auto.valsalva.phases, auto.hrv.sdnn_5min, auto.hrv.rmssd_5min, auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio, auto.baro.control_spontaneous_gain", "respiratory gating of cardiac vagal outflow; 0 (off) until fitted to auto.hrv.*"),
    "rsa_ref": (2.2, "structural", "normalising pleural swing, mmHg: the quiet-breathing pit_amp"),
    "n_sd_sym": (0.0860518, "calibrated:baroreflex fit r1 (tools/calibrate_reflex.py) to auto.baro.young_men_cardiac_gain, auto.valsalva.ratio_young_men, auto.valsalva.strain_duration_response, auto.valsalva.phases, auto.hrv.sdnn_5min, auto.hrv.rmssd_5min, auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio, auto.baro.control_spontaneous_gain", "relative SD of central sympathetic fluctuation; 0 (off) until fitted"),
    "n_sd_vag": (0.238649, "calibrated:baroreflex fit r1 (tools/calibrate_reflex.py) to auto.baro.young_men_cardiac_gain, auto.valsalva.ratio_young_men, auto.valsalva.strain_duration_response, auto.valsalva.phases, auto.hrv.sdnn_5min, auto.hrv.rmssd_5min, auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio, auto.baro.control_spontaneous_gain", "relative SD of central vagal fluctuation; 0 (off) until fitted"),
    "n_tau": (1.13971, "calibrated:baroreflex fit r1 (tools/calibrate_reflex.py) to auto.baro.young_men_cardiac_gain, auto.valsalva.ratio_young_men, auto.valsalva.strain_duration_response, auto.valsalva.phases, auto.hrv.sdnn_5min, auto.hrv.rmssd_5min, auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio, auto.baro.control_spontaneous_gain", "correlation time of central autonomic fluctuations, s; placeholder until fitted"),
    "act_shape": (1.0, "structural", "ventricular activation curve: 1 double Hill (kondiboyina2022 shape); 0 the earlier raised cosine (tc_v, tr_v), whose LV ejection time was about 40% short of cv.sti.lvet_index_male"),
    "v_tau1": (0.313421, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", "s at RR 1 s, scaled by sqrt(RR): LV contraction time constant 0.269 s at HR 75 (Table B1)"),
    "v_tau2": (0.464583, "calibrated:cv fit r3 (tools/calibrate_cv.py) to cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT", "s at RR 1 s, scaled by sqrt(RR): LV relaxation time constant 0.452 s at HR 75 (Table B1)"),
    "v_m1": (1.32, "kondiboyina2022", "LV contraction rate exponent (Table B1; double-Hill shape of Stergiopulos 1996)"),
    "v_m2": (21.9, "kondiboyina2022", "LV relaxation rate exponent (Table B1; double-Hill shape of Stergiopulos 1996)"),
}

# Reference compartment volumes (mL) used to build the initial state; organ venous
# pressures ~10 mmHg, great-vein ~5, RA ~4, PA ~15, PCWP ~8 (absolute).
INITIAL_VOLUMES = {
    "V_la": 55.0, "V_lv": 120.0, "V_ra": 55.0, "V_rv": 130.0,
    "V_ao": 100.0, "V_sa": 600.0,
    "V_cer": 100.0, "V_ren": 150.0, "V_spl": 1300.0, "V_oth": 1685.0,
    "V_vc": 250.0,
    "V_pa": 130.0, "V_pc": 120.0, "V_pv": 250.0,
}


def default_params(**overrides: float) -> np.ndarray:
    """Return the parameter vector for the reference patient (with overrides)."""
    p = np.zeros(cv.N_PARAM)
    for name, (val, _prov, _note) in DEFAULTS.items():
        p[cv.PARAM_NAMES.index(name)] = val
    for name, val in overrides.items():
        if name not in cv.PARAM_NAMES:
            raise KeyError(f"unknown parameter {name}")
        p[cv.PARAM_NAMES.index(name)] = val
    _derive_reflex_refs(p)
    return p


def _derive_reflex_refs(p: np.ndarray) -> None:
    """Sympathetic sigma and vagal firing at the baroreceptor set-point, so the relative
    effector states are zero at rest."""
    g = lambda n: p[cv.PARAM_NAMES.index(n)]  # noqa: E731
    fcs = 0.5 * (g("br_fmin") + g("br_fmax"))
    fes = g("br_fesinf") + (g("br_fes0") - g("br_fesinf")) * math.exp(-g("br_kes") * fcs)
    sig = math.log(max(fes - g("br_fesmin"), 0.0) + 1.0)
    zv = (fcs - g("br_fcs0")) / g("br_kev")
    fev = (g("br_fev0") + g("br_fevinf") * math.exp(zv)) / (1.0 + math.exp(zv))
    p[cv.PARAM_NAMES.index("br_sigref")] = sig
    p[cv.PARAM_NAMES.index("br_fevref")] = fev


def provenance_table() -> list[tuple[str, float, str, str]]:
    return [(n, v, prov, note) for n, (v, prov, note) in DEFAULTS.items()]
