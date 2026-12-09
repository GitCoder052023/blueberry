# Realism target schema (v1)

A target is one measurable, cited fact about human physiology or pharmacology. The simulated world must reproduce it. Targets live in `validation/targets/<layer>.yaml` as a YAML list.

## Fields

```yaml
- id: cv.rest.map                       # unique, dotted: <layer>.<group>.<name>
  layer: cardiovascular                 # cardiovascular | autonomic | renal_fluid | respiratory | metabolism |
                                        # pharmacology | rhythm_ecg | coronary | coagulation | labs_measurement | disease
  kind: steady_state                    # steady_state | response | relationship | population | invariant | qualitative
  description: Resting mean arterial pressure in a healthy supine adult
  population: healthy adult, 20-60 y, supine, rest     # who and under what conditions
  importance: 3                         # 1 nice-to-have, 2 relevant, 3 clinically critical for the ward
  # --- steady_state / relationship / population ---
  variable: map_mmhg                    # canonical observable (list below); new names get the prefix "new:"
  expected:
    value: 93                           # typical / central value (null if only a range is known)
    band: [80, 100]                     # acceptable range for a realistic simulation
    units: mmHg
  # --- response (an intervention, then observations at times) ---
  protocol:
    patient: healthy adult 70 kg        # or e.g. "HFrEF EF 25%, CrCl 30"
    intervention: furosemide 40 mg IV bolus at t=0
  observations:
    - variable: urine_output_ml_cumulative
      t_min: 360
      value: 1200
      band: [800, 1800]
      units: mL
  # --- qualitative (a rule an expert would check) ---
  rule: "In tamponade, inspiratory fall in systolic pressure (pulsus paradoxus) exceeds 10 mmHg"
  source:
    citation: "Author A, et al. Title. Journal. Year;Vol:Pages"
    url: https://doi.org/...            # a URL that was actually opened, never a guessed one
    evidence: "<= 25-word paraphrase of where the number comes from (table/figure/section)"
    confidence: high                    # high = primary data/review table seen; medium = secondary/derived; low = indirect
  notes: optional free text (derivations, unit conversions, caveats)
```

## Rules for authors (human or agent)
1. **Never invent a number or a URL.** Each target must come from a source you actually opened. If you can't verify it, leave it out.
2. Paraphrase. Never copy more than about 15 words from any source.
3. Bands are **realism bands**: the range a competent physiologist would accept for that population, usually the reported mean ± ~2 SD or the published normal range. Widen them only with a stated reason.
4. Prefer, in order: authoritative reviews and textbooks with tables; large normative studies; drug labels (DailyMed/FDA) for PK; original physiology experiments.
5. Convert units to the canonical ones below and show the conversion in `notes`.
6. One fact per target. Split compound facts.

## Canonical observables (v1)
**Hemodynamics:**
- hr_bpm, sbp_mmhg, dbp_mmhg, map_mmhg, pulse_pressure_mmhg
- cvp_mmhg, rap_mean_mmhg, rvsp_mmhg, rvedp_mmhg
- pasp_mmhg, padp_mmhg, mpap_mmhg, pcwp_mmhg, lap_mean_mmhg, lap_v_wave_mmhg
- lvsp_mmhg, lvedp_mmhg
- lvedv_ml, lvesv_ml, lvef_pct, rvedv_ml, rvesv_ml, rvef_pct, la_vol_max_ml
- sv_ml, co_lpm, ci_lpm_m2
- svr_dyn_s_cm5, pvr_wood
- cpo_w, lv_stroke_work_mmhg_ml
- coronary_flow_mlmin, renal_blood_flow_mlmin, cerebral_flow_mlmin, splanchnic_flow_mlmin, muscle_other_flow_mlmin
- blood_volume_ml, stressed_volume_ml, unstressed_volume_ml
- av_mean_gradient_mmhg, av_peak_velocity_ms, ava_cm2, mr_regurgitant_fraction
- pulsus_paradoxus_mmhg, pericardial_pressure_mmhg
- lv_ees_mmhg_ml, lv_edpvr_stiffness

**Autonomic:**
- baroreflex_gain_ms_per_mmhg, baroreflex_gain_bpm_per_mmhg
- hr_change_bpm, map_change_mmhg, svr_change_pct

**Renal / fluid / electrolytes:**
- gfr_mlmin, rpf_mlmin, filtration_fraction
- urine_output_mlh, urine_output_ml_cumulative, urine_na_mmol_cumulative, fena_pct, urine_k_mmol_cumulative
- serum_na_mmol, serum_k_mmol, serum_cl_mmol, serum_hco3_mmol, serum_mg_mmol, serum_ca_mmol
- bun_mgdl, serum_creatinine_mgdl, plasma_osm_mosm
- renin_activity, angiotensin2_pgml, aldosterone_ngdl, adh_pgml, bnp_pgml, ntprobnp_pgml
- plasma_volume_ml, interstitial_volume_ml, icf_volume_ml, tbw_ml, evlw_ml_kg, body_weight_kg
- plasma_oncotic_mmhg, lymph_flow_mlh

**Respiratory / acid-base:**
- rr_bpm, tidal_volume_ml, minute_ventilation_lpm, alveolar_ventilation_lpm
- pao2_mmhg, paco2_mmhg, sao2_pct, spo2_pct, ph, fio2, shunt_fraction, p50_mmhg

**Metabolism:**
- vo2_mlmin, vco2_mlmin, do2_mlmin, o2er, lactate_mmol
- glucose_mgdl, insulin_uUml, temperature_c, hb_gdl, hct_pct

**Coagulation:** aptt_s, inr, anti_xa_iuml, platelets_k_ul

**Cardiac markers:** hs_ctnt_ngl, hs_ctni_ngl, ckmb_ngml

**ECG / rhythm:** pr_ms, qrs_ms, qt_ms, qtc_ms, rhythm, ventricular_rate_bpm, st_deviation_mm, t_wave_amplitude_mv

**Drugs:** conc_<drug>_<unit> (e.g. conc_digoxin_ngml), effect variables as above

**Measurement:** assay_cv_pct, turnaround_min, false_alarm_fraction, nibp_bias_mmhg, nibp_sd_mmhg, spo2_bias_pct
