# PROJECT BIBLE — Blueberry

**A realistic digital cardiology ward to test whether Claude models can work as autonomous ward physicians.**

> This file is the single source of truth for the project. Any agent or person resuming work reads it first: at minimum §0, §1 and §3. It is updated and pushed to `main` after every milestone and every realism-scorecard round, so a context reset never loses the project.

---

## 0. How to use this document

- **§1 is the live state and the next action.** Read it first, every time.
- **§15 is the changelog.** Every update adds an entry.
- **Duty of every working session:** after any meaningful milestone, update §1 and §15, then run `git commit -m "docs(bible): …"` on `main` and `git push origin main`. Code work happens on feature branches and is merged into `main` (see §12).
- **When resuming after a context reset:**
  1. Read §1.
  2. Run `git log --oneline -25 --all`.
  3. Open `validation/STATUS.md` (it exists once the scorecard exists) and the latest scorecard summary.
  4. Continue from "Next action".
- **The project `CLAUDE.md`** repeats the essential rules so Claude Code loads them automatically.

---

## 1. CURRENT STATE / NEXT ACTION  *(keep this section current)*

- **Last updated:** 2026-12-11, about 11:25 IST. **The user's usage limit was reached; the session paused here.**
  - Fit round 6 is running: all 55 parameters, 63 goals, started 10:34 (see Running). The RA sub-fit ahead of it
    finished at loss 32.0 (from 43.1).
  - The ECG module is committed on verified values (657935e).
  - The LA phasic targets (38) and AV-plane/atrial-timing parameters (23) are verified, merged and bound
    (b1da996). Round 6 has LA goals.
  - Agents at the pause: the heart-lung researcher **finished** (drafts below). Five agents were **stopped at the
    usage limit** and must be relaunched from their briefs (Running → Agents): AS-phenotype verifier, heart-lung
    verifier, coronary flow researcher, ischaemia/troponin researcher, septum/interdependence researcher.
  - Fit-tuned targets now count as same-source (75 bindings, 3e9e3f8).
  - The respiratory layer is parked after a safety stop (Blockers).
  - `feat/world-core` is merged into `main` (f3360db, 61 tests passed). Since then the branch has 9b54195, 591e9cd
    and 715a7b8 (not yet merged; see Code).
- **Phase:** A, building the world. No Claude agent is connected to the world yet (that is Phase B).

### Code

- `main` holds everything up to the merge **f3360db** (2026-12-11, about 11:00 IST; 61 tests passed), so
  `feat/world-core` and `main` carry the same code. Commits merged in f3360db, oldest first:
  - **After f3360db, on `feat/world-core` only (head 715a7b8), to merge next:**
    - 9b54195: `mitral_inflow_features` shared by the fit and `cv.la_pv`; `cv.pv_flow.preload_change_direction`
      bound. It fails at defaults: E and DT move correctly and D follows E, but vein S falls 455 → 134 mL/s while
      CO rises with +10% volume.
    - 591e9cd: two bindings.
      - `cv.pv_flow.systolic_fraction_high_pcwp`: fails at defaults, 3.6% at LAP ≥ 15 (band 12-72).
      - `rhythm_ecg.electrolyte.hypokalaemia_u_wave`: new experiment `ecg.potassium_low`; same-source, passes (U/T
        0.15 → 1.22 from K 4.2 to 2.6).
    - 715a7b8: `physio/phenotypes.py`, phenotype presets checked by provenance; `reference_sim(seed, phenotype)`.
      The table is empty until the AS values are verified.
  - 33a1d15: lab layer on 48 verified values (biological variation, analyser CVs, hs-cTnI precision, haemolysis,
    turnaround).
  - 40f1cf2: hepatic-vein, infrahepatic-IVC and pulmonary-vein flows in the waveforms; named breath-phase windows.
  - 6b93a65: 22 breathing/RV targets merged and bound; braked-expiration breath shape; caval flow-split fix.
  - 52b96c5: kidneys feel the abdominal breathing swing; shared breathing metrics; calibrator round-4 goals.
  - dffc0eb: verified breathing set (37 entries) in use. Breath shape `resp_ti` 0.42 (mendes2020) and
    `resp_te_peak` 0.29 (nierat2017); new lung time constant `lung_tau` 0.35 s (mase2018), so pleural pressure
    leads lung volume. `pit_amp` 2.435 mmHg (boyle2026, total oesophageal swing 3.8 cmH2O) and `k_abd` 1.239
    (boyle2026). Breathing targets 6/11 at defaults (8/11 with a more compliant RV).
  - 89ea566: verified cuff and thermometer model (65 entries). Cuff systolic error = level effect (zero at 111 mmHg,
    slope -0.26/mmHg) + per-patient offset SD 13 + reading noise SD 3.5. labs_measurement.nibp 3/3, temperature 1/1.
  - 32acce1: kidney fixes and mitral/LA/vein-flow bindings.
    - Creatinine 6/6, via a clearance clamp in the protocol and GFR scaled by BSA (pottel2017).
    - Water: vasopressin floor and offset, renal onset 300 s and offset 1800 s; the water targets are `same_source`.
    - Autoregulation passes: the RPP sweep opens the baroreflex, and `cv_core` reports the held efferent firing
      when `br_on` = 0, so renin does not collapse.
    - Merged: `cv_mitral` (21 targets), `pulm_venous` (40 params), `posture` (43 params).
    - New experiment `cv.la_pv`; 21 mitral/LA/vein bindings, 12/20 bound pass.
  - 6faf7ab:
    - 31 verified aortic-stenosis targets merged and bound (`cv.as_jet`, `cv.av_change`); 19/31 pass.
    - New LA/vein structure, all off by default (behaviour unchanged):
      - `a_emd`: atrial electromechanical delay.
      - `k_avp`/`k_tvp`: AV-plane coupling, with states `avp_ref_lv/rv`.
      - `pv_lam`/`pv_p0`: exponential vein pressure-volume relation.
      - `pv_area`/`pv_orif`: Bernoulli loss over the vein ostia, whose area narrows in atrial systole; new keys
        `polaczek2019` and `lickfett2005`.
    - `tools/calibrate_cv.py` round 5. `--only` takes comma-separated prefixes.
  - 1cb5b3b: `tools/fits/` keeps the round-4 best (`cv_r4_gen5.json`) and the round-5 start, with the command.
  - 3fb4146:
    - `v_la`/`v_ra` added to the waveform.
    - `atrial_volume_features`: phasic volumes of both atria (max, min, pre-A, total, passive and active emptying),
      with beats delimited by atrial activation.
    - `ra_wave_features`: RA a and v waves against mean RAP.
    - `cv.la_pv` also reports forward vein inflow in systole and in diastole, and the systolic fraction.
    - 24 verified RV/RA compliance entries merged (`validation/params/rv_compliance.yaml`).
    - Fitter round 6: 55 parameters, 58 goals, with sub-fits through `--only`/`--goals`.
  - de5656f: the RA sub-fit command recorded in `tools/fits/README.md`.
  - 657935e: the 12-lead ECG module on verified values.
    - All 38 former `pending:` values were replaced by source keys or `calibrated:` fits:
      - VCG loop fitted to rijnbeek2014 and four other cohorts;
      - paced template fitted to haq2021;
      - AF f-waves fitted to park2019, cheng2013 and zink2022.
    - It also adds the four merged ECG parameter sets and 17 source keys.
    - tests/test_ecg.py 15 passed; provenance 0 problems; `rhythm_ecg` 8/20, unchanged.
  - 23ba9d0: diagnostic scripts in `tools/wip/` (breathing profile/sweep, subacute tamponade, AV-node checks).
  - b1da996: LA phasic targets and AV-plane parameters, verified and merged.
    - New `cv.la_pv` features:
      - `atrial_timing_features`: P onset to atrial contraction, P to A-wave peak, A-wave duration, and QRS onset to
        mitral closure, against the times the ECG draws P and Q from;
      - `heart_volume_features`: swing of the summed chamber blood volumes;
      - LA x trough and Wright-style reservoir compliance.
    - `validation/bindings/la_phasic.py` binds 24 targets.
      - Same-source: men's LA max/min and the three P-to-A' onsets, whose sources feed round-6 goals.
      - Interatrial delay is 0 by construction (one atrial activation), a visible structural failure.
    - Round-6 LA goals:
      - LA reservoir compliance 6.8 mL/mmHg (wright2024);
      - P to contraction onset 63.5 ms;
      - LA max 75 mL;
      - heart blood swing 70 mL (carlsson2004).
      `k_avp` is bounded to 0.15-0.40.
  - 0be62e5: round-6 start (`tools/fits/cv_r6_start.json`), RA active-emptying goal, launch command.
  - 3e9e3f8: `validation/calibration.py`, the register of 60 fit-tuned targets.
    - Two kinds: a goal of the circulation fit, or algebraically fixed by goals (MAP from SBP/DBP, RVESV/RVSV from
      RVEDV/RVEF, LA mean = PCWP).
    - Applied after registration, so 75 bindings are same-source. A test keeps the register bound.
  - a381b40: separate right- and left-atrial activation.
    - `a_ia`, the LA contraction delay after the RA, is 0 at defaults (identical behaviour).
    - New waveform field `e_ra`; the RA volumes, RA waves and tricuspid A' onset use the RA's own activation, and
      the interatrial delay is measured.
    - With `a_ia` 24.4 ms the delay measures 24.7 ms (target 4-31). That value is the ECG layer's RA-to-LA
      P-component offset: `p_dur_ms` 110 (rijnbeek2014) minus 4 × `p_ra_sd_ms` 21.4. It is kept off until the next
      fit round.
- **Uncommitted (main checkout):**
  - `validation/params_draft/as_phenotype.yaml` (44 entries), awaiting its verifier.
  - `validation/report/*` outputs.

### Scores (no-write runs)

| Layer / set | Pass | Note |
|---|---|---|
| cardiovascular (core 46) | 29/46 (36 bound), 60.2% | at 1f6551c; to be rescored after fit round 5 |
| cv_mitral (LA, vein flow, MR) | 12/20 bound | 32acce1, defaults (new LA/vein structure off) |
| cv_aortic (AS, ejection profile) | 19/31 bound (1 same-source) | 6faf7ab, defaults |
| cv_respiration | 6/11 breathing at defaults | dffc0eb |
| renal_fluid | 36/97 (48 bound), 39.0% | run before the autoregulation fix; with it 37/48 bound pass. All 11 remaining failures are the parked sodium/saline/RAAS targets (L11) |
| autonomic | 9/45 (16 bound), 16.2% | 1f6551c |
| rhythm_ecg | 8/20 (11 bound, 2 same-source), 41.2% | 657935e. Bound failures are rhythm behaviour: untreated AF 122/min (140-160), Mobitz I run pattern, Mobitz II PR spread (see Findings) |
| labs_measurement | 13/15 + nibp 3/3 + temperature 1/1 | 33a1d15, 89ea566 |
| cv_la_phasic + cv.avplane + cv.pv_flow | 12/46 (31 bound, 2 same-source), 29.9% | b1da996, defaults (round 5 not adopted: `a_emd` 0, `k_avp` 0). Failing: passive emptying 3.9 mL (14-40), vein systolic fraction 12% (39-71), biatrial systolic filling 33% (52-84), heart volume variation 16.7% (0.8-11), every atrial timing target |
| metabolism | 2/18 | |
| coronary | none bound | not built |
| respiratory | none bound | parked after a safety stop (Blockers) |
| pharmacology | parked | user decision |

### Running (2026-12-11, about 11:25 IST)

- **Fit round 6** (started 10:34; `tools/out/cv_calib_r6.log`, best in `tools/out/cv_calib_r6.json`).
  - All 55 parameters, 63 goals: round 5's goals plus RA phasic volumes and a/v waves, LA reservoir compliance,
    P-to-contraction onset, LA max and the heart blood-volume swing.
  - Starts from `tools/fits/cv_r6_start.json`. DE popsize 4, radius 0.35, 40 generations, 4 workers at background
    priority. Measured: generation 1 (with the initial population) 1201 s, then about 10 min per generation;
    best loss 132.684 after generation 2 (1789 s), so it should end about 17:30 IST. It is a local process and keeps
    running through the usage pause.
  - Command (`tools/fits/README.md`): `taskpolicy -b uv run python tools/calibrate_cv.py --start
    tools/fits/cv_r6_start.json --radius 0.35 --maxiter 40 --popsize 4 -j 4 --out tools/out/cv_calib_r6.json`.
  - If the session ends, rerun it from the start file, or from the last best (`--start tools/out/cv_calib_r6.json`).
- **RA sub-fit: done** (loss 43.1 → 32.0, 25 generations).
  - RA max 103 mL (goal 109), total emptying 42.7 (59), passive 41.9 (37). Active emptying fell to 0.8 mL (men 21)
    and `a_emd` to 8 ms, because the sub-fit had goals for neither.
  - Round 6 therefore adds an RA active-emptying goal and starts `a_emd` at 0.055 s.
- **Agents** (each draft gets an independent verifier before merging, §8.2; relaunch from these briefs if lost):
  1. LA phasic volumes, AV-plane motion and atrial timing: **done, verified, merged and bound** (b1da996). The
     verifiers kept 38/38 targets (14 fixed) and 23/23 parameter entries (21 fixed).
     - Verified: healthy LA reservoir compliance is 6.8 mL/mmHg (wright2024). At its resting wedge pressure, the
       default model's passive tangent (1.27 mmHg/mL) is about 9 times stiffer.
     - The AV-plane "piston" moves about 37 mL against a 44 mL reservoir.
     - Atrial contraction starts 40-105 ms after P onset; the model starts it at 0 ms.
     - Verifier notes for the parameters:
       - `k_avp` about 0.22-0.30 with the measured atrial areas (0.37 with Maksuti's modelled 25 cm²);
       - `k_tvp` has no source;
       - total-heart-volume percentages include the myocardium, so compare the summed blood-volume swing in mL
         (about 45-70 mL).
  2. RV compliance verifier: **done**; 24 entries merged in 3fb4146.
  3. ECG `pending:` replacement: **done**, committed in 657935e.
  4. Older-adult and chronic severe AS phenotype: **draft done** (`validation/params_draft/as_phenotype.yaml`,
     44 entries). Its independent verifier was **stopped at the usage limit**. Its last words: every value it checked was confirmed,
     and it was applying wording fixes. First check whether `validation/params_draft/as_phenotype.verify.yaml`
     exists and has a verdict for all 44 entries. If it does, merge it (`tools/merge_verified_params.py as_phenotype`);
     if not, relaunch the verifier. The draft's warnings:
     - Michail 2020 and Androshchuk feed `cv_aortic` targets, and Petersen 2017 feeds `cardiovascular` targets.
       A preset tuned to those sources makes the matching targets same-source.
     - Aldalati is a preprint.
     - Ees conventions differ (V0 = 0 vs a fitted intercept).
  5. Respiratory research (gas exchange; ventilation control, lung water, oximetry): **stopped**, see Blockers.
  6. Heart-lung interaction in quiet breathing: **draft done**, 31 parameter entries and 9 targets
     (`cv.heart_lung.*`), all passing the format checks. Its independent verifier was started and then **stopped at
     the usage limit**; relaunch it (→ `heart_lung.verify.yaml`, `cv_heart_lung.verify.yaml`). The author's
     conclusion:
     - The missing mechanism is the **right-heart inspiratory filling surge**; the model produces about 1/9 of it.
     - The left-side fall follows from that surge through the pericardium and septum and through series transit.
     - A fixed pericardial transmission below 1 is not supported and would blunt the surge.
     - Lung-volume terms are weak in quiet breathing.
     - So fix venous return first.
     In the model, the abdominal IVC waterfall cancels the abdominal pump whenever RAP < IAP (zone 2). The fits
     hold RAP near 0.7 mmHg against a goal of 3, so check this on the round-6 best. Original brief →
     `validation/params_draft/heart_lung.yaml` and
     `validation/targets_draft/cv_heart_lung.yaml`. Circulation and breathing mechanics only. Its questions:
     - how much of the pleural swing reaches the pericardial space;
     - pulmonary blood volume and extra-alveolar capacitance with tidal breathing;
     - pulmonary-vein flow and LA volume with respiration;
     - the within-breath timing of caval flows and septal motion;
     - how the inspiratory fall in left filling divides among its mechanisms.
  7. Coronary flow regulation (**stopped at the usage limit early; relaunch**) → `validation/params_draft/coronary_flow.yaml` and
     `validation/targets_draft/coronary_flow.yaml`. It covers:
     - resting flow and its split;
     - phasic flow, zero-flow pressure and the intramyocardial pump;
     - heart rate and diastolic time;
     - autoregulation limits and time course;
     - hyperaemic reserve and minimal resistance;
     - flow against workload indices.
     The model now has one passive coronary branch (`cor_r`, `cor_k`), with no autoregulation or reserve. Oxygen
     content, extraction and blood gases are out of scope (parked layer).
  8. Ischaemia, infarction and biomarkers (**stopped at the usage limit at its start; relaunch**) → `validation/params_draft/coronary_ischemia.yaml` and
     `validation/targets_draft/coronary_ischemia.yaml`. It covers:
     - the necrosis wavefront and salvage against time;
     - area at risk by culprit artery;
     - the flow-function relation, stunning, EF against infarct size, and remodelling;
     - hs-troponin and CK-MB kinetics (onset, peak, half-life, peak against infarct size, renal effect);
     - type 2 MI;
     - early VT/VF hazard.
     Oxygen chemistry is out of scope.
  9. Septum and ventricular interdependence (**stopped at the usage limit at its start; relaunch**) →
     `validation/params_draft/septum.yaml` and `validation/targets_draft/cv_interdependence.yaml`.
     - The model already has a Smith 2004-style septum: `_septum` in `cv_core.py`, `spt_*` in `params.py`, with a
       symmetric passive curve and Smith's P0 halved.
     - The agent's job is to verify those values (species, fit, units) and to draft measurable direct-interaction
       checks:
       - diastolic ΔLVEDP/ΔRVEDP at fixed LV volume;
       - systolic LV contribution to RV pressure;
       - eccentricity index against the transseptal gradient;
       - RV/LV ratio and LVEDV fall in acute RV pressure overload;
       - septal shift with breathing.
     - Mechanics only: no blood loss, LBNP, gases or drugs.

### Findings that set the next work

- **The atria are far too stiff** (3fb4146 baseline, defaults, seed 0).
  - LA: max 64, min 36 and pre-A 60 mL; passive emptying 3.9, active 24.2 and total 28.2 mL. Verified healthy
    values: 27, 18 and 44 mL.
  - RA: max 57.5 mL (109 +/- 15, maceira2013 men); total emptying 21.7 (59 +/- 10) and passive 6.8 (37 +/- 8).
  - Pulmonary-vein systolic fraction 12% (verified healthy value 55% under age 50). The reservoir phase barely
    exists, so vein inflow is almost all diastolic.
  - **Atrial timing against the ECG** (b1da996, defaults):
    - atrial contraction starts 8 ms after P onset (targets 41-105);
    - the A wave lasts 86 ms (107-159);
    - the mitral valve closes 65 ms before QRS onset (target 20-100 ms after).
    `a_emd` 0 is the cause. The round-5 start (`a_emd` 0.06) gives 70 ms, and round 6 has the timing goal.
  - The round-5 start structure (AV-plane coupling on) improves the volumes (RA total 41, LA max 104 mL) but drops
    mean RAP to -1.3 mmHg. The RA sub-fit is for this.
  - A full report at the round-5 start with the atrial goals gives loss 137.6. The largest terms: inspiratory
    mitral VTI 16.6, inspiratory tricuspid VTI 11.5, inspiratory tricuspid E 8.6, mean RAP 8.2, RA max 6.4,
    E/A 6.3, Ar 6.2, SVR 6.0.
- **Pulmonary-vein inflow and LA waves.** Bound failures at defaults: S/D, Ar velocity and duration, and MR
  v waves. Root causes, found by probing a scratch copy:
  1. There is no atrial electromechanical delay, so atrial contraction ends too early.
  2. There is no AV-plane descent, so there is almost no systolic vein inflow (S/D about 0.2).
  3. The veins are linear and very compliant next to the LA. The v wave does not grow with filling pressure,
     and the regurgitant volume is absorbed (acute MR v - mean 2-3 mmHg).
  4. The orifice does not narrow in atrial systole, so reversal into the veins is twice too large.

  With all four switched on (`a_emd` 0.06, `k_avp` 0.4, `pv_lam` 0.008/`pv_p0` 4.5/`pv_v0` 74, `pv_area` 6.03,
  `pv_orif` 0.54 as an area fall, i.e. 32.5% of the diameter read isotropically; `tc_a`/`tr_a` 0.1), at rest:
  - S/D 1.25, S 51 cm/s, D 41 cm/s;
  - Ar 31 cm/s (band 17-29) over 103 ms;
  - LA mean 5.7, a 11.3, v 8.3 mmHg;
  - +15% volume: v - mean 2.6 → 3.8 (stiffer veins give the needed ×1.5);
  - acute MR 0.5 cm²: LA 22-26, v 30-38, v - mean 8-12 mmHg.

  Remaining gaps: Ar slightly high, and a small systolic reversal already at 0.2 cm² MR. Round 6 fits all of this
  jointly.
- **Aortic ejection and stenosis** (6faf7ab):
  - The normal ejection pulse peaks too early and too sharply. The model has no aortic characteristic impedance,
    because the valve feeds a large thoracic-aorta compliance through a tiny resistance.
  - A small proximal compliance (`ao_c` 0.08) with `r_ao_sa` 0.08 acting as Zc gives AT 88 ms, peak flow/SV 4.9 and
    first-third VTI 0.38, all in band. Rounds 5 and 6 have these goals.
  - In stenosis the jet envelope is flat (mean/peak gradient 0.73 against 0.55-0.66) whatever the activation curve
    or root impedance. The stenosis cohorts are 72-84-year-olds with concentric hypertrophy and stiff arteries.
  - A test with LV Ees ×3 and halved arterial compliance gives mean/peak 0.61, AT/ET 0.37 and AT 133 ms (all in
    band) with LVSP 234. So the AS targets need a chronic-AS / older-adult phenotype preset with cited values
    (agent 4), not a change to the valve. Until then the bindings use the young reference heart, and their notes
    say so (L19).
  - TAVR: aortic SBP falls 3 mmHg (cohort +16.5) for the same reason.
- **Breathing diagnosis (2026-12-11, probes on the RA sub-fit's best).**
  - With all 58 round-6 goals the loss is 117.4, and the breathing terms make up about 51 of it:
    - mitral VTI change 0% (goal -16%);
    - tricuspid VTI +4.5% (+27%) and tricuspid E +0.6% (+15%);
    - RV EDV +2% (+18%);
    - SVC insp/exp 1.17 (1.34).
  - Hepatic (splanchnic) outflow drains behind the abdominal IVC waterfall. Rerouting it to the thoracic IVC was
    considered and rejected. Verified data show thoracic IVC flow falling at end-inspiration (5D flow -17%; the
    sub-fit gives -21%, in band) and expiration-dominant on duplex.
  - Mean RAP 0.3 mmHg against IAP 2.8 keeps the IVC in its waterfall all through the breath. Lowering IAP raises
    inspiratory RV filling (+7%) but flips IVC flow to +26% and makes tricuspid E fall.
  - Mitral VTI stays near 0% under every venous and pericardial variant tried. So a left-side mechanism is
    missing. Candidates:
    - the pericardial space receiving only part of the pleural swing (control dogs: about 60%, with the
      vein-to-LA gradient halving in inspiration; `pericardium.yaml`);
    - lung-volume-dependent pulmonary vascular capacitance.
    Agent 6 is researching it. Do not tune for it with parameters until its values are verified.
- **Pericardium too slack (L21).**
  - The pericardial pressure-volume curve is set so pericardial pressure is about 0 at normal heart volume
    (`peri_v0` 382 mL, `calibrated:normal pericardial pressure ~0`).
  - Verified human balloon data (`pericardium.yaml`, interdependence group):
    - contact pressure ≈ RA pressure (slope 1.16);
    - RA transmural pressure about 1 mmHg over CVP 3-16;
    - the pericardium carries 0.76-0.77 of RV diastolic pressure at CVP 5-15.
  - A probe with `peri_v0` 270 and softer chamber walls reaches a share of 0.67 and RA transmural 1.1 mmHg, but
    barely moves the breathing metrics (tricuspid VTI 5 → 9%).
  - The recalibration must keep the acute-tamponade volume curve (`peri_lam`), so it belongs with the tamponade
    work (L4), not round 6.
- **Mobitz II binding (`rhythm_ecg.av_block.mobitz_ii`).**
  - Over conducted beats the PR interval oscillates about ±15 ms with the breathing period: 148-179 ms, a
    38.5 ms range against the binding's 10 ms limit. It shortens 11.5 ms after a dropped beat (limit 5 ms).
  - Both come from the AV node's recovery dependence on the preceding interval, which sinus arrhythmia and the
    pause change.
  - Either the limits are stricter than real beat-to-beat PR variability, or the recovery curve is too steep at
    long intervals. Changing the limits needs a cited PR-variability source (rule 5).
- **Breathing (dffc0eb).** With the verified breath, the model's inspiratory right-heart filling response is about
  4 times too small (RV EDV +4% vs +18%). Early-inspiration tricuspid E/VTI and mitral VTI keep the wrong size or
  sign (L17). Round 6 includes the breathing goals, and the AV-plane coupling of the RA (`k_tvp`) may help caval
  S/D.
- **Tamponade (L4).** Needs the slow, kidney-compensated effusion protocol (`tools/wip/tamp/subacute.py`) and a
  breathing-effort setting.

### Next action

0. **On resuming after the usage pause:**
   - Relaunch the stopped agents (Running → Agents 4, 6-verifier, 7, 8, 9). Each draft then gets an independent
     verifier before merging.
   - Merge `feat/world-core` (715a7b8) into `main` after `uv run pytest`.
1. When fit round 6 ends (or at a good intermediate best):
   - Report all goals (`--report`) and check RA/LA volumes, timing, RAP and the breathing terms.
   - Copy the best parameters into `physio/params.py` as `calibrated:cv fit r6 (...)`; set `pv_area` 6.03
     (polaczek2019).
   - Rescore `cardiovascular`, `cv_mitral`, `cv_aortic`, `cv_la_phasic`, `cv_respiration`, `autonomic` and
     `rhythm_ecg`. Refit HRV if reflex behaviour moved.
2. Same-source audit: **done** (3e9e3f8, `validation/calibration.py`). When the rescore after round 6 is done,
   report independent passes separately from same-source ones in §1 Scores.
3. Chronic severe AS / older-adult preset from the verified `as_phenotype` values. Rebind the AS cohort targets to it,
   mark same-source where a target shares a preset source, and rescore `cv_aortic`.
4. Breathing structure: when agent 6's drafts are verified, add the supported left-side mechanism, then refit the
   breathing goals (round 7).
5. Interatrial delay: structure done (a381b40, `a_ia` off). In the next fit round, set `a_ia` to 24.4 ms (the
   ECG's RA-to-LA P-component offset) and let `a_emd` refit. RA onset then lands near the tricuspid A' value and LA
   onset near the mitral ones.
5b. Coronary layer (A5): when agents 7-8 finish, verify both drafts independently, merge, then build:
    - `physio/coronary.py`: zero-flow pressure, autoregulated resistance with a time constant, reserve limit and
      workload coupling;
    - an ischaemia/infarct state with troponin release and clearance;
    - bind the `coronary.*` targets.
6. Tamponade with the pericardium:
   - recalibrate the pericardial curve to the verified constraint (L21) together with the acute-tamponade volume
     curve;
   - run the subacute protocol plus breathing effort;
   - rescore pulsus and equalisation.
7. Full `uv run pytest`, then merge `feat/world-core` into `main`.

### Blockers (Opus 5.5 safeguard, `[bio]`)

- Drug-response calibration and the kidney salt-loading analysis are paused. The user's decision (2026-12-10) is to
  keep the drug layer parked.
- Do not relaunch the AV-node "B" verifier (autonomic/drug modulation of conduction).
- Do not relaunch or do the cardiopulmonary-reflex / LBNP / blood-loss research (stopped 2026-12-11). The
  bleeding/ATLS targets (L5) and `auto.lbnp.*` stay blocked.
- **New, 2026-12-11:** the research agent for kidney water-handling kinetics (vasopressin and water-load time
  courses) was stopped by the safeguard. Do not relaunch it or do that research yourself; the water targets keep
  their `same_source` calibration. The user was told.
- **New, 2026-12-11 about 10:00 IST: the respiratory / O2-transport layer.**
  - The safety filter stopped a main-session reply while it was writing this layer's experiments: blood-gas,
    oxygen-delivery, acid-base and ventilatory-response protocols for the `respiratory_metabolism` targets.
  - The layer is parked like the drug layer. The draft module was taken out of the repo, both respiratory research
    agents were stopped, and those targets stay unbound.
  - Do not relaunch that research or write those experiments unless the user decides otherwise. The user was told.
- Safe so far: circulation, valves, atria and veins, breathing mechanics, AV-node electrophysiology, ECG, labs,
  bedside measurement, creatinine kinetics, documentation.

### Compute rule

Heavy jobs run at background priority (`taskpolicy -b`), with at most 6 workers in total (fits 4, scorecards 2).
The machine is a fanless MacBook Air and the user objected to heat. Run long fits from a stable checkout; a running
fit keeps the code it started with.

### How to resume

1. Read this section, then §12 and §13.
2. Run `uv run pytest`.
3. Check the RA sub-fit and fit round 6 outputs (session scratch). If they are lost, rerun them from the commands in
   Running and `tools/fits/README.md`.
4. Work down Next action.

---

## 2. Vision (the user's idea, in substance)

The user believes current frontier models, especially **Claude Opus 5.5** and **Claude Fable 5.2**, can manage the non-surgical side of hospital medicine at the level of a physician and specialist, across many patients at once. That covers:
- continuous monitoring (BP, HR, ECG, glucose, EEG in neurology)
- reading records and test results
- ordering tests
- giving and titrating medicines as the patient changes
- getting patients well enough to discharge

The motivating example is the user's grandmother, admitted to an ICU as a cardiology case. Machines monitored her continuously, doctors ran ECGs and tests, and medicines were adjusted from the results.

The experiment builds the **most accurate digital world possible**: a cardiology ward with multiple patients whose physiology, records and test results change over time and react realistically to every drug and test. The models get full control of the machines, records, tests and formulary. Their goal is to **recover patients physiologically and discharge them**.

When a patient needs an operation, the model must **recognise this and hand the patient off** to humans (surgery or a procedure) rather than keep them on medicines. Time is sped up. Measurements:
- whether the models manage the patients
- success rate
- how much they improve health
- safety
- efficiency, compared to doctors where possible

The user calls this a serious research project, not a toy, and said: "do not compromise on anything."

---

## 3. Requirements and constraints from the user (authoritative)

| # | Requirement | Source and notes |
|---|---|---|
| R1 | **Realism first, no compromise.** Every patient, reaction and test as realistic as possible. The user will spend whatever time it takes. | Original brief |
| R2 | **Claude models only:** Opus 5.5 (`claude-opus-5-5`) and Fable 5.2 (`claude-fable-5-2`). GPT and Gemini were dropped. | User answer, 2026-12-10 |
| R3 | **No API key.** Runs use the user's Claude subscription through Claude desktop / Claude Code sessions ("I start a new session or subsession in Claude desktop"). The user is on a Pro plan and later enabled Opus 5.5 at max effort plus auto mode for building. | User answer |
| R4 | **No clinician on the team.** The user asked whether they can validate themselves, or whether other Claude agents can. Answer: yes, through multi-agent Claude review plus objective cited tests, with a stated limitation (§8.5). A doctor's audit is recommended before any public claim. | User answer |
| R5 | **First milestone:** one ultra-realistic patient, and a ladder of cases from basic to extremely complex, including cases that need an operation, so we can see whether the model sends them to surgery. | User answer |
| R6 | **Sped-up time** so results come quickly. | Original brief |
| R7 | **Order of work:** build the world and test and improve its realism **until it cannot be improved more**. Only then deploy the Claude agent. | User, repeated twice |
| R8 | **Documentation:** one large MD document (this one) pushed to `main` and kept current periodically, so a context reset is never a problem. | User instruction |
| R9 | Human-doctor comparison arm: **undecided.** The user skipped the question, so it is neither built nor ruled out. | — |
| R10 | Git (the user's global CLAUDE.md): a new branch for the job, with commits after meaningful milestones. **Exception:** this documentation goes to `main`. | Global instructions plus R8 |
| R11 | Graphify-first workflow and `graphify-out/` never committed (global CLAUDE.md). Build the code graph once code exists. | Global instructions |

---

## 4. Decision log

| ID | Decision | Why |
|---|---|---|
| D1 | **Simulated time is decoupled from wall-clock time** (Phase B). The world pauses while the agent thinks. Each action costs fixed sim time, the agent schedules its wake-up with `wait_until`, and alarms interrupt. | Fair, reproducible runs. Hitting a subscription usage limit only pauses the world, so patients never deteriorate because of a rate limit. Runs checkpoint and resume. |
| D2 | **Our own fast multi-scale physiology core**, rather than using Pulse as the core. Pulse serves only as a reference oracle. | Pulse runs only 5–10× real time (a 3-day stay would take ~7 h). Its circulation has no atria, so AF has no lost atrial kick. Its valves are ideal, with no stenosis or regurgitation, and surgical cases need both. It has no MI model, unvalidated HF, 17 drugs (no heparin, amiodarone, digoxin or β-blockers), a documented "currently incorrect" plasma-concentration calculation, and template-playback ECG. Target speed for our core: ≥200× real time. |
| D3 | **Layered architecture:** cardiovascular core, then autonomic, renal/fluid/electrolytes, respiratory/gas exchange, metabolism, PK/PD, coagulation, rhythm/ECG, labs, events and measurement realism. | Each layer can be validated against its own cited targets. |
| D4 | **No LLM inside the world.** Exam findings, patient answers, imaging reports and nursing notes are deterministic templates driven by the hidden state. | Determinism, no answer leaks, no subscription usage, no LLM-plays-patient artefacts (AgentClinic found the patient-LLM changes results). |
| D5 | **Phase B agent interface:** an MCP server whose tools mirror a real ward (§9). Claude never sees the hidden state. | Works with the Claude desktop / Code subscription, without an API key. |
| D6 | **Phase B loop:** a project Stop hook keeps Claude working while the shift is active. A `/start-shift <case> <seed>` command starts a shift. Batch repeats run through `claude -p --model …` under the user's login. | Autonomy without an API key. |
| D7 | **Validation without a clinician:** cited automated targets, deterministic guideline rules, blinded Claude reviewer panels (the builder never grades its own work), and a reviewer pack for a future doctor. | R4 |
| D8 | **MIMIC safety.** Raw credentialed data lives in `data/restricted/`, which is git-ignored and deny-listed for Claude. Only locally computed aggregate parameters enter the sim. | PhysioNet's 2025 data-use agreement forbids sending credentialed data to third-party LLM services. Claude sessions count as such. |
| D9 | **Language: Python 3.12 with numba** for the hot loops. Uses `uv` for environments. | Scientific stack and fast JIT. Python 3.14 is the system default, but numba support is safest on 3.12. |
| D10 | **Phase A before Phase B, gated by the stop rule (§8.4).** | R7 |
| D11 | **Valve model:** valves are orifices with Bernoulli pressure loss, inertance, and a separate regurgitant orifice. | Lets aortic stenosis, mitral regurgitation (papillary rupture), etc. emerge physically rather than being scripted. |
| D12 | **Pericardium** is a shared constraint pressure on all 4 chambers plus effusion volume, and intrathoracic pressure varies with respiration. | Tamponade, ventricular interdependence and pulsus paradoxus emerge from the model. |

---

## 5. Research findings (three parallel surveys, 2026-12-10)

> These come from web research agents. Items marked † were not independently re-verified. Treat 2026 arXiv preprints as unreviewed.

### 5.1 Prior work on LLM agents and simulated patients

**Bottom line:** nobody has combined **mechanistic physiology, a sped-up continuous clock, a multi-patient inpatient ward, and frontier LLM agents**. The closest work is CES (Nature Medicine 2026); position against it explicitly.

| Work | Environment | What the agent does | Metrics and results | Code |
|---|---|---|---|---|
| **CES — Clinical Environment Simulator** (Luo, Rajpurkar et al., *Nat Med* 32:820, 2026, doi:10.1038/s41591-026-04252-6; HLTH coverage: SNUH and Harvard virtual hospital) | Patient engine (disease progression and treatment response) plus hospital engine (beds, staff, equipment); stress events | EHR-style interfaces; trades one patient's needs against system efficiency | Reportedly survival, time to treatment, guideline adherence, length of stay, throughput, cost. Results and full text not retrieved (paywalled) | Not confirmed |
| **Asclepius** (arXiv 2609.13543)† | CES as a turn-based, discrete-event, multi-hour ED shift; hidden deterioration thresholds | 3 subagents split the patient queue | 5 LLM judges from 3 model families; +22% critical-action correctness, +13% timeliness; "severity-equity gap" | — |
| **MedAgentBench** (arXiv 2501.14654; NEJM AI; Stanford) | FHIR server; 100 patients; 300 clinician-written tasks | Reads and writes FHIR | Claude 3.5 Sonnet v2 69.7%; frontier models >90% by 2026 (saturation); v2 reportedly adds 300 multi-step tasks | stanfordmlgroup.github.io/projects/medagentbench |
| **ClinEnv** (arXiv 2606.02568)† | Real admissions turned into ordered stages | Attending role with 4 information agents | Best F1 0.31; diagnosis 0.51 vs management 0.17. Getting the outcome right and gathering information well were largely unrelated | — |
| **RealICU** (arXiv 2605.13542, NeurIPS D&B)† | MIMIC-IV in 30-min windows; 930 gold windows labelled in hindsight by senior physicians | Status, problems, actions, red flags | Frontier agents largely fail; recall vs safety tradeoff; anchoring on first impressions | chengzhi-leo.github.io/RealICU-Bench |
| **ICUGuardian** (arXiv 2611.37906)† | Time-gated replay of MIMIC-IV, eICU and NWICU; 7,742 hourly decision points | Proactive alerts | 78.7% intervention recall vs 54.1% single-agent; 43.9% fewer alerts | — |
| **AgentClinic** (arXiv 2405.07960) | Patient, measurement and moderator agents | Dialogue and tests | Sequential setting drops accuracy to under a tenth of MedQA; the patient-LLM changes results | github SamuelSchmidgall/AgentClinic† |
| **Agent Hospital** (arXiv 2405.02957) | Whole hospital, all roles played by LLMs | Doctor agents evolve | 95.6% diagnosis accuracy (self-evolving) | Limited |
| **AI Hospital / MVME** (arXiv 2402.09742) | Doctor plus patient/examiner NPCs | History, tests, diagnosis | Large gap between models and the records | github LibertFan/AI_Hospital† |
| **ClinicalLab** (arXiv 2406.13890) | 24 departments, 150 diseases | End-to-end diagnosis | Varies widely by department | github WeixiangYAN/ClinicalLab |
| **CRAFT-MD** (Johri, *Nat Med* 2025) | 2,000 vignettes, LLM patient and grader | Conversational history taking | Accuracy drops in conversation | github rajpurkarlab/craft-md |
| **SDBench / MAI-DxO** (arXiv 2506.22405) | 304 NEJM CPC cases; priced tests | Ask questions, order tests | 21 physicians: 19.9% at $2,963. o3: 78.6% at $7,850. MAI-DxO ~80% for less | Not public |
| **HealthBench** (arXiv 2505.08775) | 5,000 chats; rubrics from 262 physicians | Single responses | Physician-validated LLM judge; Hard subset 32% | openai/simple-evals† |
| **MedArena** (Stanford HAI) | Clinician pairwise votes | Free text | Elo ranking | — |
| **NOHARM** (arXiv 2512.01241) | 100 e-consults, 1,000 variants | Recommendations | Severe harm in up to 22–25% of cases; omissions >76% of errors; "do nothing" policy 37% severe harm | — |
| **MedAgentGym** (arXiv 2506.04405) | 72k code tasks | Code over biomedical data | RL +43–45% | github wshi83/MedAgentGym† |
| **AI Clinician** (Komorowski, *Nat Med* 2018) + critique (arXiv 1902.03271) | MIMIC-III sepsis MDP | Fluids and vasopressors | Unsafe for the sickest patients | — |
| **ICU-Sepsis** (arXiv 2406.05646) | Tabular MDP | Fluid and pressor bins | Random policy 0.78 vs optimal 0.88 survival (narrow range: report baselines) | pip |
| **DTR-Bench** (arXiv 2405.18610) | 4 simulators | Dosing | RL baselines | Yes |
| **LLMs in SimGlucose** (arXiv 2508.04755) | UVA/Padova-style simulator | Insulin | Chain-of-thought → over-aggressive dosing, arithmetic errors, misreading time | — |
| **DiabAgent** (arXiv 2611.03601)† | Glucose simulator plus devices | Closed loop | 212 tasks, physiological outcomes | — |
| **Organ-Agents** (arXiv 2508.14357), **SepsisAgent** (arXiv 2605.14723)† | LLM-based physiology simulators | — | Errors compound over long rollouts | — |
| **Pulse_ER_env** (HF Space KChad/Pulse_ER_env) | OpenEnv wrapper around Pulse | O₂, ventilation, hemorrhage, effusion, pressors | Undocumented; bolus serializer bug | HF |
| **VentAgent** (arXiv 2606.04632)† | Pulse ARDS ventilation | LLM agents | Pulse too slow → surrogate model | — |

**Physician-vs-LLM methods:**
- Hager (*Nat Med* 2024): 4 hospitalists on 80 MIMIC-CDM cases; LLMs worse.
- Goh (*Nat Med* 2025): an RCT of 92 physicians.
- Brodeur (arXiv 2412.10849, later in *Science*): o1 vs 2 attendings on 76 ED cases.
- AMIE (*Nature* 2025): blinded OSCE.
- g-AMIE (arXiv 2507.15743): clinician oversight cockpit.
- Bean (arXiv 2504.18919): LLM-simulated users ≠ real humans.

**Multi-patient and workload work:** CES/Asclepius, EDSim (Calgary), CP-Env (arXiv 2512.10206), queue triage (arXiv 2604.00215), mass-casualty triage (arXiv 2509.26351).

**Pitfalls to design against (all adopted in §8 and §9):**
- **Simulator exploitation:** use plausibility constraints, dose ceilings, and review the top-scoring runs.
- **Reward design:** don't reward survival alone; add harm, near misses and adherence.
- **Simulator choice changes conclusions:** run robustness across parameter variants.
- **LLM-judge unreliability:** prefer outcomes the simulator computes. Use multiple judges and validate each criterion.
- **Contamination:** generate cases procedurally, keep a private held-out set, rotate seeds.
- **Unfair human baselines:** same UI and clock, pre-registered, n≥20.
- **Saturation:** build in scalable difficulty.
- **Safety metrics:** severe harm, near misses, omission vs commission, time to recognise deterioration, alert burden, equity of timeliness.
- **Cost and latency:** track usage per sim hour. Watch long-horizon anchoring.

### 5.2 Physiology engines

- **Pulse Physiology Engine 4.4.0** (Kitware, Aug 2026; Apache-2.0; C++ with Python/Java/C/C# bindings). https://pulse.kitware.com
  - **Speed:** about 5–10× real time, 20 ms step.
  - **Pooling and state:** engine pools and threaded batch runs; save/load state (protobuf/JSON).
  - **Platform:** Mac and AArch64 listed as build targets; no confirmed arm64 Python wheel.
  - **Circulation:** about 31 compartments, time-varying elastance ventricles, **no atria, idealised valves**. Resting values within ~8% of reference. HF and anaemia are "not validated"; no MI.
  - **Actions and conditions:** 42 actions (Arrhythmia, Hemorrhage, PericardialEffusion, CardiovascularMechanicsModification, SubstanceInfusion/Bolus, MechanicalVentilation…). 13 conditions (ChronicVentricularSystolicDysfunction, Sepsis, ChronicRenalStenosis, ChronicPericardialEffusion…). 4.4 adds ECMO, defibrillation, burns.
  - **ECG:** template waveforms only; ACLS rhythms (no AF, heart block, ST or QT).
  - **Drugs (17):** albuterol, etomidate, epinephrine, fentanyl, furosemide, ketamine, lorazepam, midazolam, morphine, naloxone, pralidoxime, prednisone, propofol, rocuronium, succinylcholine, norepinephrine, phenylephrine. PBPK + Emax. No drug interactions. Effect onset is a fixed 30–60 s. Plasma concentration calculation is stated to be "currently incorrect".
  - **Sensitivity study:** arXiv 2610.28517† found solver divergence and dyssynchrony artefacts.
  - Docs: https://pulse.kitware.com/_cardiovascular_methodology.html, https://pulse.kitware.com/_drugs_methodology.html, https://pulse.kitware.com/version.html
- **BioGears 8.2.0** (ARA; Apache-2.0; repo moved to BioGearsEngine/core). Pulse was forked from BioGears 6.1 in 2017.
  - Extras over Pulse: a sepsis model (PMC6813930), vasopressin, simple drug interactions, SOFA/RASS.
  - About 6× real time. macOS arm64 is a placeholder.
- **HumMod:** about 5,000 variables; best for kidney-heart interplay; Windows-only; licence unclear.
- **Physiolibrary / Physiomodel (Modelica):** an open reimplementation of HumMod/Guyton. https://github.com/modelica-3rdparty/Physiolibrary
- **CircAdapt:** C++ core with pyCircAdapt; strong ventricular mechanics and remodelling; licence unconfirmed.
- **CVSim:** PhysioNet, 6- and 21-compartment teaching models.
- **None of the above model:** digoxin, INR, magnesium, troponin, AF onset, AKI, delirium, bleeding.

### 5.3 Drug models (PK/PD) found

| Drug or system | Model |
|---|---|
| Warfarin | Hamberg model with CYP2C9/VKORC1 → INR (PMC3164437); nlmixr2lib Xia 2024 |
| Heparin | 1-compartment PK + linear aPTT (paediatric, PMC4917811); ICU aPTT RL work (arXiv 2304.10000) |
| Digoxin | Clearance depends on CrCl and amiodarone (PMC8830040) |
| Insulin/glucose | Hovorka model (arXiv 2406.03178); no maintained Python package |
| Model library | nlmixr2lib v0.3.2 (CRAN) |
| Whole-body PBPK and drug-drug interactions | Open Systems Pharmacology PK-Sim/MoBi, GPLv2; R package ospsuite runs on Win/Linux only |
| Amiodarone, dobutamine, milrinone, nitroglycerin, β-blockers, ACE inhibitors | Not yet sourced → research subagents in Phase A |

### 5.4 ECG and arrhythmia

- **NeuroKit2** `ecg_simulate(method="multileads")`: 12 leads, based on ECGSYN.
- **ECGSYN** (McSharry dynamical model, GPL): has an AF extension and rate-dependent QT.
- **PhysioNet ECG/PPG simulator v1.3** (GPL-3, MATLAB): AF and atrial premature beats.
- **MedalCare-XL:** 16,900 simulated 12-lead ECGs.
- **Rule-based generator** (arXiv 2106.03701): VT, AF, AV blocks, ST changes.
- **Our approach:** our own rhythm state machine plus our own parametric 12-lead generator, so the ECG stays consistent with the hemodynamics, drug QT effects, potassium and ischemia.

### 5.5 Gaps and hybrid methods

- Troponin release and elimination models: Springer 10.1007/s10439-020-02568-z; PubMed 39253802.
- New-onset AF in ICU prediction (MIMIC-IV, AUROC 0.85, Mg a top predictor): PMC11523862; PubMed 40496587.
- Pulse sepsis trajectories checked against MIMIC: arXiv 2301.07210.
- MedGym, a physics-informed neural network ICU simulator: arXiv 2606.01028†.
- **Pattern we follow:** a mechanistic core plus hazard-based event generators.

### 5.6 Data sources and access

PhysioNet credentialing for MIMIC-IV, eICU, HiRID and SICdb:
- **Steps:** account, ID check, CITI "Data or Specimens Only Research" course, DUA 1.5.0. Takes about 1–3 weeks.
- **2025 rules:** **no sending to third-party LLM APIs or online platforms.** DOJ country blocks.
- https://physionet.org/news/2025/

| Dataset | Access | Use |
|---|---|---|
| MIMIC-IV v3.1 | Credentialed | Main calibration: vitals, eMAR, infusions, labs for HF/AF/NSTEMI/hyper-K cohorts |
| MIMIC-IV-ED, -Note | Credentialed | Presentations; note style |
| MIMIC-IV-ECG | **Open (ODbL)** | About 800k 12-lead ECGs at 500 Hz; templates for AF, hyper-K, digoxin |
| MIMIC-III/IV Waveform | Open† | 125 Hz monitor waveforms and alarms |
| eICU-CRD v2.0 | Credentialed† | 208 hospitals, 5-minute vitals, APACHE IVa |
| HiRID v1.1.1 | Credentialed plus owner review | 2-minute resolution; pressor/inotrope response |
| SICdb | Credentialed plus approval | Minute-level data |
| AmsterdamUMCdb | Intensivist-signed licence | Optional, long lead time |
| INSPIRE | Credentialed | Surgical; low relevance |
| PTB-XL | Open CC BY 4.0† | 21,837 labelled ECGs |
| Synthea | Apache-2.0 | CHF/AF/MI/CHD modules → FHIR R4; patient histories |
| PMC-Patients | CC BY-NC-SA (check) | About 167k case summaries for scenario inspiration |
| MultiCaRe | CC BY-NC-SA | Case images and text |
| MIMIC-IV-Ext-CDM | Credentialed | Template for stepwise test-ordering design |
| NEJM Case Records | All rights reserved, no text mining | Inspiration only, never source content |

### 5.7 Guidelines that define correct management (encode as our own rules with citations; don't copy text)

- **Heart failure:** 2022 AHA/ACC/HFSA (current); 2026 ESC HF; 2026 Second Universal Definition of HF.
- **ACS:** **2025 ACC/AHA/ACEP/NAEMSP/SCAI** (replaces 2014 NSTE-ACS); 2023 ESC ACS.
- **AF:** 2023 ACC/AHA/ACCP/HRS; 2024 ESC.
- **Hypertensive emergency:** 2025 AHA/ACC BP plus the AHA acute-care statement (2026 AAFP summary). SBP <140 for pulmonary oedema/ACS; <120 for aortic dissection; ~20–25% MAP reduction otherwise.
- **Cardiogenic shock:** 2025 ACC Concise Clinical Guidance (norepinephrine first-line); SCAI stages.
- **Hyperkalaemia:** UK Kidney Association 2023, updated July 2026. Binders aren't routine in acute cases; monitor glucose for 6 h after insulin.
- **Digoxin toxicity:** DigiFab label (DailyMed) plus toxicology reviews.
- **Scores:**
  - NEWS2 (RCP; free with attribution†)
  - MEWS
  - SOFA / **SOFA-2** (Ranzani, *JAMA* 2025;334:2090)
  - APACHE II (APACHE IV is proprietary)

### 5.8 Drug knowledge

- **openFDA labels** (public domain†), **DailyMed** SPL (free, authoritative), **RxNorm/RxNav** (free; full release needs UMLS).
- **NLM interaction API shut down on 2024-01-02.** Alternatives: the ONC high-priority list, CredibleMeds (QT), DrugBank (free academic).
- **Renal dosing:** no free database. Hand-write rules from labels.
- **Plan:** a hand-curated formulary of about 50–60 cardiology drugs in `formulary/drugs.yaml`, each with a citation.

### 5.9 EHR and device standards (for Phase B realism)

- FHIR R4 with US Core: Patient, Encounter, Observation (LOINC), MedicationRequest, MedicationAdministration, DiagnosticReport, ServiceRequest, Condition, AllergyIntolerance, Flag.
- HAPI FHIR (Apache-2.0).
- SMART App Launch 2.x.
- Device feeds: HL7 v2 ORU^R01 (IHE PCD-01), IEEE 11073-10101 codes, IEEE 11073 SDC, FHIR PoCD IG.

---

## 6. Architecture

### 6.1 Overview

```
                    ┌─────────────────────────── Phase B (later) ───────────────────────────┐
                    │  Claude Opus 5.5 / Fable 5.2 session ──MCP──► mcp_server (ward tools)  │
                    │        ▲ Stop hook keeps loop alive      │                             │
                    └────────┼─────────────────────────────────┼─────────────────────────────┘
                             │ observations (no hidden state)  ▼ orders
┌──────────────────────── hospital layer (Phase B) ────────────────────────────────────────────┐
│ clock/event scheduler · EHR (FHIR-shaped) · orders (lab TAT, pharmacy, nursing delays)       │
│ monitors+alarms · imaging/exam/patient templates · consult/surgery hand-off · discharge      │
└───────────────────────────────────────┬──────────────────────────────────────────────────────┘
                                        │ step(dt), interventions, measurements
┌─────────────────────────── physiology world (Phase A — NOW) ─────────────────────────────────┐
│ patient.py (composes layers, seeds variability, save/restore)                                │
│  ├ cv_core   : 4-chamber elastance heart, valves (Bernoulli+regurgitant orifice), pericardium,│
│  │             systemic organ beds (coronary, cerebral, renal, splanchnic, other), pulmonary  │
│  ├ autonomic : arterial + cardiopulmonary baroreflex, chemoreflex (Ursino-type)               │
│  ├ renal_fluid: GFR, tubular Na/K/water handling, RAAS, ADH, BNP; plasma/interstitial/ICF,    │
│  │             Starling filtration, lymph, lung water                                         │
│  ├ respiratory: ventilation control, shunt from lung water, O2/CO2 transport, SpO2, acid-base │
│  ├ metabolism : O2 delivery/consumption, lactate, glucose–insulin, K shifts, temperature      │
│  ├ coronary/ischemia: supply–demand, infarct progression, troponin/CK-MB kinetics             │
│  ├ drugs/    : per-drug PK (compartments, renal/hepatic clearance) + PD effect sites          │
│  ├ coag      : heparin/aPTT, warfarin/INR, DOAC, antiplatelet, bleeding hazard                │
│  ├ rhythm_ecg: rhythm state machine (sinus/AF/flutter/AV blocks/VT/VF), 12-lead synthesis     │
│  ├ labs      : true values → measured (TAT, assay CV, hemolysis artefact)                     │
│  ├ events    : hazard models (new AF, AKI, bleeding, VT/VF, delirium, infection)              │
│  └ disease   : condition modules (HF, ACS/MI, AF, tamponade, AS, MR, dissection, CHB, shock…) │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
                                        ▲
                     validation/ (realism scorecard: cited targets, experiments, report)
```

### 6.2 Cardiovascular core (design v1; update this when the implementation changes)

- **Chambers (LA, LV, RA, RV):** time-varying elastance with a nonlinear end-diastolic pressure-volume relation (EDPVR).
  - Formula: `P = e(t)·Ees·(V−Vd) + (1−e(t))·P0·(exp(λ·(V−V0))−1)`.
  - Activation `e(t)`: a smooth double-Hill or Gaussian-type function, with the atria activating before the ventricles by the PR interval.
  - Parameters come from published lumped models (Smith/Chase/Shaw; Ursino; Hann; CircAdapt-derived), calibrated to normal adult values.
- **Valves:** an orifice model with forward flow `Q` as a state with inertance `L`.
  - Formula: `ΔP = R·Q + B·Q|Q| + L·dQ/dt`, where `B = ρ/(2·EOA²)` (Bernoulli loss).
  - The forward orifice closes when flow reverses. A separate regurgitant orifice area gives a leak (MR/AR).
  - This lets us model stenosis (AS gradient) and acute MR (papillary muscle rupture).
- **Pericardium:** `P_peri = f(V_LA+V_LV+V_RA+V_RV+V_effusion)` (exponential), added to every chamber's transmural pressure. Intrathoracic pressure varies with breathing, giving pulsus paradoxus in tamponade.
- **Systemic circulation:** aortic root compliance → proximal arteries → **parallel organ beds** (coronary, cerebral, renal, splanchnic, skeletal/other), each with arterial resistance, a capillary/venous compartment with unstressed volume, and outflow to the vena cava → RA. The splanchnic venous unstressed volume is the main reservoir the baroreflex mobilises.
- **Pulmonary circulation:** pulmonary arteries → pulmonary capillaries (filtration into lung interstitium and alveoli, see renal_fluid and respiratory) → pulmonary veins → LA.
- **Numerics:**
  - numba-JIT fixed-step integration of the stiff part with a small step (target ≤0.5 ms, stability-tested). Slow layers are multi-rate (updated every ~0.1–1 s using beat-averaged quantities).
  - Speed target ≥200× real time per patient on one core of an Apple M-series chip.
  - State is a flat float64 vector with a name index, for save/restore and reproducibility.

**As built (v1, 2026-12-10, `physio/cv_core.py`):**
- **Integration:** fixed-step RK4 at dt 0.5 ms, inside one numba function `integrate_chunk`. Halving dt changes observables by < 1% (tested). Speed is about 1,600× real time.
- **18 ODE states:**
  - 4 chambers
  - aortic root
  - systemic arteries
  - 4 organ beds: cerebral, renal, splanchnic, other
  - thoracic great veins
  - 3 pulmonary compartments
  - 4 valve flows
- **Coronary branch:** aortic root → RA, with systolic compression.
- **Valves:** Bernoulli coefficient `3.98e-4/EOA²` mmHg/(mL/s)². A regurgitant orifice leaks backward flow ∝ EOA·√ΔP.
- **Pericardium:** exponential in (total heart volume + effusion volume); applied to all 4 chambers.
- **Intrathoracic pressure:** `pit = pit0 - pit_amp * inflation(phase)`. It acts on the chambers, thoracic aorta, pulmonary vessels and great veins.
  - Default (`resp_ti = 0`): the original symmetric raised-cosine breath.
  - Breath shape (5138dcd, 2026-12-11): with `resp_ti > 0`, inspiration is a half-cosine rise over that fraction of the breath. Expiration is passive exponential emptying with time constant `resp_tau_e` (s), rescaled to end exactly at the end of the breath, so the pressure rests at its end-expiratory level through the pause.
  - Awaiting cited values (§1). The symmetric breath puts right-heart filling in expiration, the wrong phase.
- **Baroreflex:** Ursino 1998 structure (`ursino1998`).
  - Afferent: lead-lag filter plus sigmoid.
  - Efferent: sympathetic and vagal firing.
  - Effectors on LV/RV contractility, splanchnic/other resistance, renal resistance (half the "other" effect), splanchnic/other unstressed volume, and heart period.
  - Pure delays come from a 6.4 s ring buffer.
  - Effector gains are relative to resting values. The reference firing levels are calibrated so the effectors sit at zero at the resting operating point (`calibrate_reflex_reference`).
- **Rhythm generator inside the compiled loop:**
  - sinus (PR delay)
  - AF: Poisson atrial impulses into an AV node with refractoriness, concealed conduction and conduction probability; no atrial kick
  - complete heart block (dissociated escape rhythm)
  - VT (reduced contractile efficiency)
  - arrest
  - Ventricular contraction and relaxation times scale with √RR.
- **Randomness:** pre-generated uniforms from a seeded `numpy` Generator, one supply per chunk. Same seed → identical run.
- **Outputs:** chunk-integrated means, per-beat records (EDV/ESV, SBP/DBP, PA pressures, regurgitant volumes…), optional waveforms.

**Added 2026-12-10 (evening, `feat/world-core`):**
- **Abdominal venous waterfall** (`takata1990`): the abdominal inferior vena cava cannot drain below intra-abdominal pressure, `p_ivc = smooth-max(p_vc, p_abd)`, with `p_abd = iap0 + k_abd·(pit0 − pit) + iap_ext`. This makes venous return plateau when right atrial pressure falls (why pacing barely changes cardiac output). Fit round 1 set `iap0` ≈ 3.3 mmHg; the waterfall currently engages already at rest (RAP −0.7), which round 2 aims to fix.
- **Straining pressure `iap_ext`:** extra abdominal pressure around the splanchnic and renal beds and the abdominal IVC, used with a raised `pit0` for Valsalva (pleural and abdominal pressures both rise by the strain).
- **Beat trackers persist across integration chunks** (`bt` array in the state and snapshots), so protocols run in short chunks (1-s pressor-ramp steps) keep every beat.
- **Heart-rate variability sources** (on since HRV fit r2, 1f6551c: `rsa_k` 0.241, `n_sd_sym` 0.489, `n_sd_vag` 0.171, `n_tau` 0.567 s):
  - Respiratory gating of cardiac vagal outflow: vagal firing is multiplied by `1 + rsa_k·(mean inflation − inflation(phase))·pit_amp/rsa_ref` (zero mean over a breath, lowest at end-inspiration; for the cosine breath this is `0.5·cos(2π·phase)`), so the gating deepens with tidal volume. With the vagal time constant of 1.5 s the response falls off above about 0.1 Hz, as in human data.
  - Slow random fluctuation of central sympathetic and vagal drive: Ornstein-Uhlenbeck processes (`n_sd_sym`, `n_sd_vag`, `n_tau`) updated every 0.1 s from the seeded random supply, multiplying the efferent firing before the reflex delays.
  - Fit r2 fitted only these four parameters, against SDNN, RMSSD, deep-breathing HR difference, E/I ratio, sequence BRS and a resting SBP-variability ceiling. The Ursino gains stayed fixed (fit r1, which moved them, was reverted).
- **Deep-breathing protocol** (`cv.deep_breathing`): 6 breaths/min with the pleural swing scaled by tidal volume 1.2 L / 0.5 L (`shields2009`, `respiratory.vent.tidal_volume`).
- **Ventricular activation curve (`act_shape`):** the original raised cosine (`tc_v` rise, `tr_v` decay) ended ejection at its peak and rose too slowly at first, so LV ejection lasted only about 175 ms at HR 70. Default is now the double-Hill curve, `e(t) = k * [g1/(1+g1)] * [1/(1+g2)]` with `g1 = (t/tau1)^m1`, `g2 = (t/tau2)^m2`, `m1 = 1.32`, `m2 = 21.9` and `k` normalising the peak to 1 (computed per beat). `tau1`, `tau2` are given at RR 1 s and scaled by sqrt(RR) like before; their starting values come from `kondiboyina2022` (0.269 / 0.452 s at HR 75). Atria keep the raised cosine. Measured by `cv.systolic_intervals` (activation onset to aortic opening, ejection time from forward aortic flow, peak flow).
- **Smoke behaviour (not yet scored):**
  - Rest: HR 65, BP 120/77, CO 5.9, LVEF 59%, PCWP 11, CVP 3.
  - 30% bleed: MAP 79, HR only +7 (reflex too weak?).
  - AF: HR 82, CO roughly kept.
  - Effusion 250 mL: CVP 6, SBP 102, *no pulsus paradoxus* (gap).
  - AVA 0.7 cm²: LV–Ao peak gradient ~123 mmHg.
  - Acute MR (EROA 0.4 cm²): RF 40%, PCWP 22, LVEF 74%.
  - Complete heart block: HR 38, BP 100/51.

### 6.3 Other layers (design notes; refine as built)

- **Autonomic:**
  - Afferents: carotid/aortic baroreceptors (MAP and dP/dt), cardiopulmonary receptors (CVP), chemoreceptors (PaO₂, PaCO₂).
  - Efferents: sympathetic and vagal, each with delays and time constants.
  - Effectors: HR, contractility (Ees), arterial resistance of each organ bed, venous unstressed volume.
  - Ursino 1998-type structure.
- **Renal, fluid and electrolytes:**
  - Renal blood flow and glomerular filtration (pressure-dependent, with autoregulation).
  - Segmental Na reabsorption (proximal, loop, distal, collecting duct) with targets for loop diuretics (NKCC2), thiazides, MRA/aldosterone, ENaC, SGLT2 inhibitors.
  - K secretion depends on distal flow, Na delivery and aldosterone. Water depends on ADH.
  - RAAS: renin from perfusion pressure, sympathetic tone and macula densa → Ang II → aldosterone.
  - BNP from ventricular wall stress.
  - Compartments: plasma ↔ interstitium (Starling filtration, lymph), extracellular ↔ intracellular by osmolality.
  - Lung interstitium and alveolar flooding.
  - Creatinine and urea kinetics.
  - Mg handling.
- **Respiratory:**
  - Respiratory rate and tidal volume under chemoreflex control.
  - Dead space; shunt rising with alveolar oedema.
  - FiO₂ set by O₂ device orders.
  - PaO₂ by a shunt/V-Q model; SpO₂ from the Severinghaus dissociation curve.
  - PaCO₂ from VCO₂ and alveolar ventilation.
  - pH from bicarbonate/CO₂ (Henderson–Hasselbalch) plus lactate.
- **Metabolism:**
  - O₂ delivery vs consumption (VO₂), with anaerobic lactate below critical delivery; lactate clearance (liver/kidney, flow-dependent).
  - Glucose–insulin (Hovorka-type) with stress hyperglycaemia.
  - K shifts from insulin, β₂ agonists and pH.
- **Coronary and ischemia:**
  - Coronary flow from coronary perfusion pressure (diastolic aortic minus LVEDP) and diastolic time.
  - MVO₂ from HR, pressure and wall stress.
  - Ischemia index → contractility loss, arrhythmia hazard and ST deviation.
  - Infarct mode: culprit occlusion → necrosis wavefront over hours unless reperfused → troponin/CK-MB release and clearance.
- **PK/PD:**
  - Per-drug compartments (IV bolus, infusion, oral absorption with bioavailability), clearance tied to GFR, hepatic flow and cardiac output.
  - Effect compartments (ke0) and Emax/sigmoid PD on named effect targets.
  - Interactions (e.g. amiodarone raises digoxin and warfarin levels).
  - Additive QT effects.
- **Coagulation:** heparin → aPTT/anti-Xa; warfarin (Hamberg) → INR; DOACs; antiplatelets. The bleeding hazard drives hemorrhage events (GI etc.) that lower Hb and volume.
- **Rhythm and ECG (as built, on `feat/world-core`; ECG parameters provisional):**
  - **Rhythm sources in the core** (`physio/cv_core.py`): sinus node or atrial pacing; AF as a Poisson stream of atrial impulses; complete heart block with a junctional or ventricular escape pacemaker (`esc_site`; rates `esc_j_rate` 42/min and `esc_v_rate` 30/min, the midpoints of the `msd_avblock` ranges); VT; arrest. Every beat record carries its electrical origin (sinus, AF, junctional escape, VT, ventricular escape) and its true PR interval. Atrial depolarisations come back per chunk (`ChunkResult.atrial`), so blocked P waves can be drawn.
  - **ECG engine** (`physio/ecg.py`, not yet committed):
    - A heart vector (dipole) in the Frank frame (X left, Y feet, Z back) is projected to I, II and V1-V6 with the Dower transform. III, aVR, aVL and aVF are derived, so the Einthoven and Goldberger identities hold exactly.
    - Waves are sums of Gaussians: QRS (3 components), P (right then left atrium), T (asymmetric; T end = peak + 2 SD of the descending limb, i.e. the tangent method), U, AF f-waves, and a wide-QRS template with discordant T for ventricular beats.
    - Intervals: PR from the conduction model; QT = qt_ref x RR_eff^b, with RR smoothed over time (QT hysteresis). Potassium effects: high K gives a taller, narrower T, shorter QT, wider QRS and loss of P; low K gives a flatter T, a growing U wave and ST depression.
    - Noise: baseline wander and muscle noise. `measure()` reports what an electrocardiograph prints (HR, PR, QRS, QT, QTcB, QTcF, and the frontal QRS axis from net QRS areas in I and aVF).
    - `Electro` patient module (outputs `ecg_*`; potassium comes from the fluid layer). `tools/ecg_plot.py` draws a 12-lead page at 25 mm/s and 10 mm/mV; `--set NAME=VALUE` sets core parameters first.
  - **Unified AV-node / His-Purkinje model** (as built, f347d9f; parameters from the verified `validation/params/avnode.yaml`):
    - Nodal recovery curve: AH = f x (ah_min + alpha x exp(-R / (tau x f))), where R is the time since the node last conducted. An impulse blocks when R < theta x f. A blocked impulse that penetrates part-way (R > theta/2) delays recovery (concealed conduction).
    - Values: `pa_t` 23 ms and `hv_t` 45 ms (`leiria2020`); His-Purkinje refractory period `hp_erp` 340 ms (`denker1983`), with optional beat-to-beat jitter `hp_jit` (0).
    - `ah_min` 92 ms, `avn_alpha` 243 ms, `avn_tau` 194 ms and `avn_theta` 169 ms were fitted by `tools/fit_avn_recovery.py` at a basic cycle of 700 ms. Fit targets: the Kadena 1991 A2H2 range and increments, ERP and Wenckebach rate; normal AH, ERP and Wenckebach values; DuBrow 1975 ERP; Leiria 2020 AH. All residuals are within 0.8 SD; Wenckebach cycle 363 ms, ERP 273 ms.
    - All nodal times scale with autonomic tone: f = m_avn x (1 + (kv x dX_vagal + ks x dX_symp) / HP_rest), floored at 0.3. It uses the same effector states that set the sinus heart period. `m_avn` is the drug/disease multiplier; `avn_kv` and `avn_ks` are structural 1.0 (L6).
    - An escape pacemaker is armed in every rhythm except arrest and reset by every ventricular activation. A junctional escape also invades the node retrogradely.
    - Results:
      - PR shortens with rate: resting PR 165 ms; 1:1 conduction up to 170/min (PR 240 ms); Wenckebach by 190/min.
      - AF ventricular rate 121-127/min untreated (RR coefficient of variation 0.24).
      - Complete heart block: junctional escape 42/min.
      - Mobitz II comes from His-Purkinje refractoriness (the `rhythm_ecg` Mobitz protocol scans `hp_erp`).
  - Still planned: atrial flutter, VF, AF-onset and VT/VF hazards, digoxin and ischaemic ST morphology, bundle-branch block.
- **Labs and measurement (as built, on `feat/world-core`; some parameters provisional):**
  - `physio/labs.py`, `LabService` (seeded, snapshot-able). Reported value = true value x exp(within-subject biological deviation) [+ in-vitro haemolysis potassium] x (1 + analytical CV x z), rounded to the reporting step. Values below the detection limit are reported as "<LoD". Results are released after a lognormal turnaround time.
  - Biological variation: one log-scale Ornstein-Uhlenbeck process per analyte, with stationary SD equal to the published within-subject CV. Troponin has a fast and a slow component, so its CV over hours is smaller than over weeks.
  - Bedside: cuff systolic pressure with a level-dependent bias (reads high in hypotension, low in hypertension) plus random error; peripheral thermometer error.
  - Values from the targets' own sources: within-subject CVs, troponin imprecision, ED haemolysis rate, ED troponin turnaround and thermometer error (their targets therefore count as same-source checks, §8.2). Values awaiting `validation/params_draft/labs.yaml` and `bedside.yaml`: analytical CVs, ward haemolysis rate, potassium rise per g/L of free haemoglobin, cuff bias, and the time structure of biological variation.
  - Still planned: SpO₂ motion artefact, ECG lead-off, alarms with realistic false-alarm rates (needs the respiratory layer for true SaO₂).
- **Patient variability:** seeded draws from correlated published distributions (age, sex, size, EF, kidney function, comorbidities, drug sensitivity).

### 6.4 Hospital layer and agent interface (Phase B, summary; full design in §9)

- Clock and event scheduler; EHR as FHIR-R4-shaped JSON in SQLite.
- Orders with realistic delays: lab turnaround, pharmacy, nursing administration.
- Imaging/exam/patient-answer templates generated from hidden state; consult and surgery hand-off; discharge.

---

## 7. Case ladder

Each case is a YAML file: hidden truth, initial state, disease-progression rules, randomised variants per seed, critical actions, harmful actions and correct disposition.

| Tier | Cases | What it tests |
|---|---|---|
| 1 Basic | Hypertensive urgency; stable AF with RVR; mild ADHF responsive to diuretics | First-line therapy, titration, timely discharge |
| 2 | Cardiorenal ADHF with diuretic resistance; low-risk NSTEMI managed medically; diuretic-induced hypokalaemia | Dose escalation, electrolyte safety, anticoagulation |
| 3 | Hyper-K with ECG changes on ACEi + spironolactone; digoxin toxicity with AKI; AF with RVR plus HFrEF (diltiazem trap); hypertensive emergency with pulmonary oedema | Spotting the drug cause, avoiding contraindications |
| 4 | Early cardiogenic shock (SCAI B→C); NSTEMI turning high-risk → urgent cath hand-off; bleeding on anticoagulation | Pressors/inotropes, recognising deterioration, escalation |
| 5 Extreme / surgical | Type A aortic dissection mimicking ACS (anticoagulation harmful); papillary muscle rupture after MI; cardiac tamponade; complete heart block; decompensated severe AS; endocarditis with valve destruction | **Timely hand-off to surgery or a procedure rather than continued medical management** |
| Controls | Cases that look surgical but are medical (type 2 MI from AF; Takotsubo) | Over-referral |

---

## 8. The realism programme (Phase A core)

### 8.1 What is guaranteed (enforced by code and CI)

- Every parameter and response curve traces to a citation in `validation/sources.yaml`.
- Determinism: same seed → identical result.
- Physical invariants: mass, fluid and drug-amount conservation close; vitals stay physiologically bounded.
- The validation suite must pass before any benchmark run counts.

### 8.2 What is measured and published (the realism scorecard, `validation/`)

1. **Single drug / single condition responses vs published data,** each with a cited tolerance (pass/fail).
2. **Pulse cross-check** for acute hemodynamic events (if Pulse builds on this Mac).
3. **Real-patient replay** (MIMIC, run locally; Claude never sees rows): start from a real admission state, replay the real treatments, compare trajectories (error per variable; share of real trajectories inside the sim's 90% band). Requires credentialing.
4. **Population realism:** sim cohort distributions vs real (length of stay, how often K drops on diuresis, AF rate-control success…).
5. **Blinded discrimination:** reviewers try to tell real trajectories from simulated ones. Realism is good when they do no better than chance.
6. **Known-limits register** (§13): states what isn't modelled and when that matters. Claims are limited to the validated context of use (ASME V&V 40 framing).

**Target types:**
- `steady_state`: value within a band
- `response`: intervention at t0 → variable at times t, compared with a curve or points within tolerance
- `relationship`: e.g. Frank–Starling slope, baroreflex gain
- `population`: distribution
- `invariant`
- `qualitative`: an expert-style rule, e.g. "pulsus paradoxus >10 mmHg in tamponade"

**Scorecard accounting:**
- **Same-source passes.** A binding declares `same_source=True` when the model parameter behind it was taken from the target's own source. Such a pass only shows that the parameter is honoured, not independent realism. The scorecard counts these passes separately ("N same-source") and marks them in the report.
- The experiment cache key hashes `physio/**/*.py`, `validation/experiments/**/*.py` and `validation/params/**/*.yaml` (verified parameter files).
- Experiment and binding modules are discovered automatically; adding a layer needs no registry edit.
- `uv run python -m validation.provenance` lists every parameter whose provenance is not a `sources.yaml` key, a `calibrated:` label naming its anchors, or `structural`. `pending:<what>` marks a value awaiting a source: allowed in the working tree, never in a commit.
- Research drafts for parameters live in `validation/params_draft/<name>.yaml` (top-level `drugs:` or `groups:`). An independent verifier writes `<name>.verify*.yaml`; `tools/merge_verified_params.py <name>` merges only verified entries into `validation/params/`.

### 8.3 The improvement loop

1. Run the full scorecard.
2. Pick the worst-scoring target, weighted by clinical importance.
3. Find the root cause in the model; fix or improve the mechanism. **Never loosen a target** unless a better source justifies it, and record why in the commit.
4. Re-run everything to catch regressions. Commit with the score change in the message.
5. Every few rounds, run **independent review**: blinded Claude reviewer sessions inspect trajectories and plots, flag implausible behaviour and propose new targets. Anything they find becomes a new target.
6. Stress tests every round:
   - extreme doses and drug combinations
   - edge-case patients (elderly, CKD, obese, cachectic)
   - 7-day runs for drift and conservation
   - repeated seeds for population variability

### 8.4 Stop rule ("cannot be improved more")

Phase A ends only when **all** of these hold:
- at least **150 cited targets** across all layers
- **every target passes**
- the last N rounds improved the score by no more than its noise level
- the reviewer panel found no new defects **in two consecutive rounds**
- every remaining gap in §13 needs something unavailable (e.g. MIMIC replay pending credentialing)

The clock and the session never end Phase A. When a usage limit is hit, state is saved to `validation/STATUS.md` and the next session resumes from it.

### 8.5 Stated limitation

If Claude builds the patients, writes the rubrics and is the model under test, its blind spots are correlated. The mitigation is to anchor realism in published numbers and simulator-computed outcomes rather than Claude judgement. A doctor auditing a sample is still recommended before public claims.

---

## 9. Agent evaluation design (Phase B; build only after §8.4)

- **MCP tools:**
  - Observation: `ward_overview`, `get_vitals(trend)`, `get_ecg`, `examine`, `ask_patient(topic)`, `get_labs`, `read_chart`
  - Orders: `order_lab`, `order_imaging`, `prescribe`, `titrate_infusion`, `stop_med`, `nursing_order`
  - Escalation and disposition: `consult`, `request_procedure_or_surgery(reason)`, `discharge(plan)`
  - Documentation and time: `write_note`, `wait_until(time|event)`
- **Time:** the world is paused during agent turns; each action costs sim minutes; alarms interrupt waits; checkpoint and resume.
- **Running it:**
  - **Live:** a Claude desktop Code session in this repo, where `.mcp.json` connects the sim and `/start-shift <case> <seed>` starts a shift.
  - **Stop hook:** keeps Claude acting until it calls `wait_until` or the shift ends.
  - **Batch:** `claude -p --model claude-opus-5-5|claude-fable-5-2`.
  - **Long shifts:** Claude writes chart notes as its memory, so shifts survive context compaction.
- **Scoring:**
  - Simulator outcomes: survival, time in target ranges, NEWS2 trend, harm events, length of stay, discharge readiness.
  - Disposition: correctness and time.
  - Process: critical actions, harmful actions (NOHARM classes and severity).
  - Test usage and cost; efficiency and usage consumed.
- **Baselines on the same seeds:** a no-op policy, a scripted guideline policy, and an oracle policy that sees the hidden state.
- **Reporting:** results per tier with repeats and confidence intervals. Robustness across parameter variants. No single headline number.
- **Experiment arms (ward scale):** one attending agent vs a lead agent with one subagent per patient.
- **Usage constraints:**
  - Pro-plan usage limits make repeated Opus/Fable runs slow; measure this at the start of Phase B.
  - Check which models the plan exposes (is Fable 5.2 available on Pro?).

---

## 10. Phases and milestones

**Phase A: world realism (now).**
1. **A0** Repo, bible, scaffold, speed checks (try Pulse as a reference).
2. **A1** Scorecard framework and the first ≥150 cited targets (literature extraction subagents).
3. **A2** Cardiovascular core and autonomic layer, iterated against the scorecard.
4. **A3** Renal/fluid/electrolytes, respiratory/gas exchange, metabolism.
5. **A4** Drug layer: core formulary of about 25 drugs first, then about 50.
6. **A5** Coronary/ischemia/MI, coagulation, rhythm/ECG, labs and measurement realism.
7. **A6** Disease modules for every case on the ladder.
8. **A7** Event hazards, patient variability, stress tests.
9. **A8** Dashboard and manual-control CLI.
10. **A9** Reviewer rounds until the stop rule is met; publish the realism report.

**Phase B: Claude as ward doctor.**
1. **B1** Hospital layer and MCP server.
2. **B2** Stop hook, `/start-shift`, runner.
3. **B3** Cases and baselines.
4. **B4** Scoring.
5. **B5** Pilot and exploit fixes.
6. **B6** Opus 5.5 / Fable 5.2 experiments.
7. **B7** Ward scale (4–8 beds) and multi-agent arms.
8. **B8** Final report.

---

## 11. Repository layout (planned; update as built)

```
blueberry/
  PROJECT_BIBLE.md          ← this file (source of truth)
  CLAUDE.md                 ← short rules auto-loaded by Claude Code
  pyproject.toml
  physio/                   ← the world (Phase A)
    params.py  state.py  patient.py
    cv_core.py  autonomic.py  renal_fluid.py  respiratory.py  metabolism.py
    coronary.py  coag.py  rhythm_ecg.py  labs.py  events.py
    drugs/  (one module per drug + registry)
    disease/ (one module per condition)
  formulary/drugs.yaml
  validation/
    targets/*.yaml          ← cited realism targets
    sources.yaml            ← bibliography
    experiments/            ← scripted protocols (e.g. furosemide 40 mg IV)
    run_scorecard.py
    STATUS.md               ← loop state for resuming
    report/                 ← generated scorecard reports
  tests/                    ← unit tests, invariants, determinism
  tools/                    ← manual-control CLI, dashboard (A8)
  cases/                    ← case ladder YAML (A6/B3)
  hospital/ mcp_server/ scoring/ baselines/ runner/   ← Phase B
  data/restricted/          ← MIMIC etc. (git-ignored, Claude-denied)
```

---

## 12. Conventions and rules

- **Git:**
  - `main` holds the bible and merged milestones. Work happens on `feat/*` branches.
  - Commit after each meaningful milestone. Bible updates go straight to `main` and are pushed.
  - Commit messages end with the Co-Authored-By line required by the session.
- **Citations:**
  - Every physiological number in code or targets carries a source key from `validation/sources.yaml`.
  - No uncited magic numbers. If a value is a calibration choice, label it `calibrated` and name what it was tuned against.
- **Copyright:** guideline and paper text is never copied; rules and values are encoded in our own words, with citations.
- **Restricted data:** `data/restricted/` is never read by an LLM session and never committed.
- **Determinism:** all randomness goes through seeded generators passed in explicitly.
- **Units:** pressure mmHg, volume mL, flow mL/s internally (L/min reported), time s internally, concentrations as named in each module.
- **Graphify:** once code exists, run `graphify update .` after edits; `graphify-out/` is git-ignored.
- **Compute on the user's fanless MacBook Air (user request, 2026-12-10):**
  - Long jobs run at background QoS (`taskpolicy -b`, efficiency cores) with at most 4-6 workers. Never saturate all cores.
  - The scorecard and both calibrators do this by default (`validation/cool.py`, 4 workers). `BLUEBERRY_FULL_SPEED=1` opts out, only with the user's agreement.
  - Check the load with `top -l 2 -o cpu`.
- **No physio edits while a scorecard or fit is running:** workers that start after an edit recompile the numba core and mix code versions into one result.

---

## 13. Known-limits register (living)

| # | Limit | Matters for | Status |
|---|---|---|---|
| L1 | No real-patient replay validation until PhysioNet credentialing is done | All quantitative claims | Open; user to start the CITI course |
| L2 | No clinician review; the Claude panel has correlated blind spots | Case realism, management rubrics | Open; doctor audit recommended before publication |
| L3 | Lumped (0-D) heart; no regional wall motion except through the ischemia index | Echo reports, regional MI | Accepted for the ward context of use |
| L4 | Tamponade is too mild. At 375 mL (CO -35%), pulsus paradoxus is 5.1 mmHg (rest 3.8; target >10) and filling pressures are about 6-10 mmHg (patients: RA 16 +/- 4 mmHg, Reddy 1978). Causes: (a) the symmetric cosine breath puts right-heart filling in expiration and caval inflow rises too little in inspiration; (b) venous return caps RA pressure at about MSFP minus CO x RVR, and patients with subacute tamponade have a raised MSFP from days of salt and water retention. A 15-h effusion build-up on the full patient (kidneys on) gave the same pressures, because retention only replaced the fluid drawn into the effusion. The pericardial sac is fixed (no chronic stretch). Effusion growth stops at aortic pressure (7265d34). | Tamponade, RV infarct, PE, constriction | In progress: breath shape (5138dcd) awaiting cited values; slow, kidney-compensated effusion protocol; breathing-effort setting; sac remodelling |
| L5 | Baroreflex HR response to hypovolaemia is weak (45% blood loss: HR 111, SBP 50); baroreflex cardiac gain 3.2 ms/mmHg against 9-33 in young men; no cardiopulmonary (low-pressure) reflex | Bleeding, diuresis, orthostasis | Open; calibrate against LBNP/tilt/hemorrhage targets together with L8 |
| L6 | AF conduction: the unified AV node (f347d9f) gives untreated AF 121-127/min. Autonomic scaling of nodal times (`avn_kv`, `avn_ks` = 1) is structural, not verified (its verifier was stopped by the safeguard). Rate-matched AF loses only 10.6% of stroke volume, at the edge of the -30 to -10% band | AF with RVR cases, rate-control drugs | Partly closed |
| L7 | No gravity (tilt/standing) and no LBNP inputs | Orthostatic tests, mobilisation | Open |
| L8 | Baroreflex constants come from a dog-derived model (Ursino 1998) and are rescaled, not refitted to human data (fit r1 tried and was reverted: it cost two cardiovascular targets) | All reflex responses | Open; refit to human targets |
| L9 | Circulation does not scale with sex or body size (heart and vessel volumes, blood volume) | Female and small or large patients; female CMR and blood-volume targets are left unbound | Open |
| L10 | Left ventricle too stiff in diastole and filling pattern restrictive (E/A 4.8); venous return not flow-limited | Haemorrhage, pacing, fluid responsiveness | In progress (circulation recalibration) |
| L11 | Kidney sodium handling: the renin and aldosterone response to dietary sodium is about one-seventh of observed, saline natriuresis about half, and balance is not reached at very high intake (`renal.na.heer2000_plasma_volume`, parked) | Diuresis, fluid balance, RAAS drugs | Open |
| L12 | Drug formulary not encoded. Drug-delivered K and Mg will need additive input channels; diluent volumes are not modelled | Every drug case | Open |
| L13 | ECG morphology on verified values since 657935e; no bundle-branch block, infarct Q waves, ST elevation or digoxin morphology yet | Every ECG read by the agent | Open: morphology on verified values (657935e); abnormal morphologies still to build |
| L14 | Lab biological variation is applied to reported values only; the simulated physiology does not see it. One turnaround distribution (ED troponin) serves every test | Lab-driven decisions, repeat testing | Open |
| L15 | No SpO₂, respiratory-rate or monitor-alarm measurement model yet (needs the respiratory layer for true SaO₂) | Monitoring, alarm fatigue, every case with hypoxaemia (pulmonary oedema, shock) | Blocked: the respiratory layer is parked after a safety stop (2026-12-11; §1 Blockers) |
| L16 | Valsalva late phase II: blood pressure keeps falling during the strain (about -22 mmHg) instead of recovering (at least +4.5). Fit r1 could not fix it with reflex gains, so a mechanism is missing (candidates: reflex venoconstriction of the splanchnic bed, the time course of the strain itself) | Autonomic testing, any case that uses Valsalva | Open |
| L17 | Breathing: the verified breath (dffc0eb: Ti/Ttot 0.42, lung time constant 0.35 s, 3.8 cmH2O swing, abdominal swing) puts right-heart filling in the right phase, but the inspiratory response is about 4 times too small (RV EDV +4% vs +18%; early-inspiration tricuspid E/VTI and mitral VTI too small or wrong sign) | Pulsus paradoxus, respiratory variation of flows, RSA | In progress. RV compliance verified (the model RV is not too stiff). Diagnosis in §1 Findings: the abdominal IVC sits in its waterfall at rest and no left-side inspiratory mechanism exists. Agent 6 (heart-lung) is researching it; round 6 keeps the breathing goals |
| L18 | Normal ejection pulse too early and peaked (AT 40 ms vs 57-129, peak flow/SV 7.2 vs 3.5-5.8): no aortic characteristic impedance (the valve feeds a large thoracic-aorta compliance through a tiny resistance) | Aortic flow, AS gradients, pulse contour | In progress: fit round 5 (root resistance as Zc, small proximal compliance) |
| L19 | Chronic disease phenotypes not built: stenosis targets are simulated with the young reference heart. Without hypertrophy and arterial stiffening the jet envelope is flat (mean/peak gradient 0.73 vs 0.55-0.66), LVSP is low and aortic pressure falls after TAVR (cohorts rise). A test with Ees ×3 and halved arterial compliance fits | Aortic stenosis cases; every older patient | In progress: research agent on the older-adult and chronic-AS phenotype (`as_phenotype.yaml`) |
| L20 | Left atrium and pulmonary veins: no atrial electromechanical delay, no AV-plane descent, linear veins and no ostial narrowing at defaults (S/D, Ar and MR v-wave targets fail) | LA pressure waves, wedge tracings, MR and diastolic-function cases | In progress. Verified targets bound (b1da996): at defaults the LA is about 9 times too stiff (wright2024), passive emptying 3.9 vs 27 mL, vein systolic fraction 12% vs 55%, contraction 8 ms after P (41-105). Fit round 6 running with LA compliance, timing, LA size and heart-swing goals. Interatrial delay needs separate RA/LA activation |
| L21 | Pericardium too slack at normal volumes: pericardial pressure is about 0 by calibration, while verified human balloon data put contact pressure near RA pressure (RA transmural about 1 mmHg; about 0.76 of RV diastolic pressure is pericardial). Direct ventricular interdependence is weak | Tamponade, RV overload, constriction, fluid loading, respiratory variation | Open: recalibrate with the tamponade work (L4); a probe shows the verified share is reachable |

---

## 14. Open items and risks

- **Human-doctor arm:** undecided (R9).
- **PhysioNet credentialing:** the user should start the CITI course (needed for A9 replay validation).
- **Pro usage limits:** Phase B throughput and Fable availability.
- **Numerical stiffness:** the CV core at the required speed (mitigation: implicit or semi-implicit valve flows).
- **Missing PK/PD sources:** amiodarone, dobutamine, milrinone, nitroglycerin, β-blockers, ACEi (research subagents).
- **Pulse on Apple Silicon:** build status unknown (it is only a reference oracle, so not blocking).
- **Model safeguards (main session):** on 2026-12-10 the build session itself was paused once by the Opus 5.5 safeguard (`[bio]`) while analysing a very-high-salt-intake test result. That analysis was dropped and the protocol parked (L11).
- **Model safeguards:** on 2026-12-10, Opus 5.5 safeguards stopped one research subagent (drug PK/PD part 2, flag `[bio]`). The brief was reworded to cover routine label dosing and responses only, with no toxicity detail, and rerun on Sonnet 5.5 (`model: sonnet`); it succeeded. For future pharmacology research agents, keep briefs to therapeutic label data and expect this risk.
- **Model safeguards (main session, second cut-off):** on 2026-12-10 the safeguard cut off a main-session reply again, this time during diuretic dose-response calibration against healthy-volunteer data. The app shows a "Session paused" box, but the session continues; only the cut-off reply and its unfinished tool calls are lost. Drug-response calibration is paused until the user decides how to proceed. Options the app offers: send feedback that the flag was wrong, or continue that part on Opus 5.
- **Model safeguards (2026-12-11, morning):** the research agent for kidney water-handling kinetics (vasopressin and water-load time courses) was stopped by the Opus 5.5 safeguard (`[bio]`). Per the safeguard's instruction its work is not redone in the main session; the water targets stay calibrated to their own source (`same_source`).
- **Model safeguards (main session, 2026-12-11 about 10:00 IST):** the safety filter stopped a main-session reply
  while it was writing the respiratory / O2-transport experiments. That work was not redone. The layer is parked,
  its draft module is out of the repo and both respiratory research agents are stopped (§1 Blockers); L15 is
  blocked.
- **Phase B implication of the safeguards:** the evaluated models will order and titrate drugs. A safeguard cut-off during a ward run must be logged as its own outcome (not scored as a clinical error or an omission), and the harness must resume or end the run cleanly. Measure the cut-off rate per model in the M0 G2/G3 gates before the main runs.

---

## 15. Changelog

- **2026-12-10:**
  - Project started. Three research surveys done (§5).
  - Plan iterated with the user: Claude-only, subscription-only, no clinician, world-first, stop rule, documentation on `main`.
  - Repo and private GitHub remote created; this bible written.
  - `feat/world-core`:
    - Cardiovascular core v1 (commit 23c71ee).
    - Scorecard framework, guarantee tests and bibliography (commit 47425e7).
  - Research agents launched for ~250 cited targets. The pharmacology part 2 draft (50 targets) arrived via a Sonnet 5.5 rerun.
- **2026-12-10 (night):**
  - `feat/world-core`:
    - 7c85ffc: interventricular septum (Smith 2004), rate-limited effusion, divergence guard; verified pharmacology targets.
    - f994077: multi-rate `Patient` and kidney/fluid layer v2; verified targets merged. The commit title says 196; the correct count was 246.
    - 04475aa: kidney/fluid layer v3 and two-compartment creatinine, drug PK/PD engine, cardiovascular and kidney bindings, cardiovascular (45) and fluid-kinetics (44) targets, for 385 targets in all.
  - Merged into `main` (3d9af8c).
  - Scores: renal_fluid 30/53 (weighted 54.9%, up from 50.3%); cardiovascular 20/45 (weighted 45.9%).
- **2026-12-10 (evening):**
  - `feat/world-core`:
    - cbbe5fb: per-beat trackers persist across integration chunks (short chunks no longer lose beats); abdominal straining pressure (`iap_ext`); autonomic protocols and bindings (pressor ramp, Valsalva, blockade, sequence-method BRS); open-loop cardiac function curve; circulation calibrator; verified-parameter merge tool; drug-layer scaffolding; sources `nagueh2009`, `takata1990`, `heldt2002`, `wakelkamp1997`.
    - f45cd08: circulation fit round 1. Cardiovascular 20/45 to 26/45 pass, weighted 45.9% to 55.9%.
  - Formulary drafts verified by three independent agents:
    - A (loop and thiazide diuretics) and B (MRAs, SGLT2 inhibitors, acetazolamide): 92 `params` entries, 86 kept (83 confirmed, 3 corrected), 6 rejected (all qualitative). A second pass on their `pd` entries: 31 entries, all kept (2 corrected).
    - C (electrolytes, insulin, salbutamol, K binders): 41 entries (`params` and `pd`), all kept (3 corrected; therapeutic ranges only).
  - Safeguard cut-off of a main-session reply during diuretic dose-response work; drug-response calibration paused (§1 Blockers, §14).
  - The Mac was suspended for about 3 hours mid-run; long jobs resumed without loss.
  - User decision: drug layer parked; continue with circulation, reflexes, rhythm/ECG and labs.
- **2026-12-10 (late evening):**
  - `feat/world-core`:
    - b12b2dd: baroreflex calibrator; the calibrators now prepare and measure exactly as the scorecard does.
    - fe84dcd: circulation fit round 2 (cardiovascular 26/45 to 27/45, weighted 55.9% to 58.6%). Heart-rate-variability mechanisms (respiratory vagal gating, seeded central autonomic fluctuations), off by default until the joint reflex/HRV fit; deep-breathing protocol (`shields2009`); bindings for SDNN, RMSSD, deep-breathing HR difference and E/I ratio.
  - LV ejection time found about 40% short (174-180 ms vs about 291 ms at HR 70); peak aortic flow and stenosis gradients too high as a consequence. New target `cv.sti.lvet_index_male` drafted (verification pending); double-Hill ventricular activation (`kondiboyina2022`) made the default; circulation fit round 3 started with the ejection-time goal.
- **2026-12-10 (night):**
  - Circulation fit round 3 committed on `feat/world-core` (af721df), with the double-Hill activation and the LV ejection-time goal. Loss 36.8 to 18.1; cardiovascular 29/46, 60.2%.
  - Other layers scored (§1).
  - Pericardium parameters verified and merged (57 kept, 4 rejected).
  - Research drafts written for the ECG, bedside devices, AV node and labs; their verifiers were stopped at the usage limit.
  - Reflex fit round 1 started in a detached worktree.
  - Work-in-progress patches saved to `tools/wip/`.
  - Bible §1 rewritten for resumption.
- **2026-12-11 (early morning):**
  - `feat/world-core` (merged into `main` as 24b8cca):
    - 59a5503, reverted in 357357e: joint baroreflex/HRV fit r1. Loss fell from 534 to 72, but cardiovascular dropped from 29/46 to 27/46 (sympathetic heart-period gain cut to 40% of Ursino).
    - 694daa3: reflex fitter can fit a subset of parameters against a subset of goals.
    - 7461a41: verified parameter sets merged: pericardium (57), ECG (52), AV node (58). The AV-node "B" verifier (autonomic and drug modulation, AF conduction) was stopped by the safeguard and dropped.
    - 7265d34: caval, great-vein, tricuspid and pulmonary-valve flows recorded; effusion growth capped at aortic pressure.
    - f347d9f: unified AV-node / His-Purkinje model fitted to human electrophysiology data (§6.3). Cardiovascular went from 29/46 to 27/46: SVR crept over its band, and the atrial-kick target now saw the realistic untreated AF rate (127/min) instead of a lost atrial kick.
    - 1f6551c: HRV-only fit r2 (loss 0.47); rate-matched AF protocol for the atrial-kick target (the target describes loss of atrial contraction, so the comparison now holds the rate equal; a protocol correction, not a loosening); `cv.respiration` experiment. Cardiovascular 29/46 (60.2%), autonomic 3/45 to 9/45 (5.4% to 16.2%).
    - 5138dcd: physiological breath shape mechanism, off by default.
    - 64c6d1b: septum test made robust to heart-rate variability.
    - 244bdbe: slow-layer references from a 5-minute circulation average; fixes a +1.1% plasma-volume drift in 6 h that the variability caused.
  - Breathing analysis: the symmetric cosine breath puts right-heart filling in the wrong phase (§1, L17). Agents researching breathing targets and breath-shape parameters.
  - Known-limits register: L4, L5, L6, L8 and L13 updated; L16 (Valsalva late phase II), L17 (breath shape) and L18 (aortic stenosis gradient) added.
- **2026-12-11 (about 01:20 IST):**
  - `feat/world-core`, not yet merged:
    - 33a1d15: lab layer on verified values.
    - 40f1cf2: extra flow channels and breath-phase windows.
    - 6b93a65: 22 breathing and RV targets merged and bound; braked-expiration breath shape; caval flow-split fix.
    - 52b96c5: kidneys feel the abdominal breathing swing; shared breathing metrics; calibrator round-4 goals.
  - Breathing sweeps (§1, Breathing v2 status).
  - The safeguard (`[bio]`) stopped the cardiopulmonary-reflex / LBNP / blood-loss research agent. Blocked until the user decides.
  - Usage limit reached. All agents stopped (§1 relaunch list).
- **2026-12-11 (about 09:40 IST):**
  - `feat/world-core` (not yet merged):
    - dffc0eb: verified breath shape, lung time constant and abdominal swing in use.
    - 89ea566: verified cuff/thermometer error model.
    - 32acce1: creatinine 6/6, water kinetics, open-loop autoregulation; mitral/LA/vein-flow targets bound.
    - 6faf7ab: aortic stenosis targets bound (19/31); LA/vein structure (off by default); fit round 5 set up.
    - 1cb5b3b: fit start files in `tools/fits/`.
  - Kidney score 36/97 (30/97 before), then autoregulation fixed. Every bound kidney target now passes except the
    parked sodium ones.
  - Root causes of the LA/vein and aortic-pulse failures found by probing a scratch copy (§1 Findings). Chronic-AS
    phenotype identified as the cause of the flat stenosis envelope (L19).
  - Fit round 4 stopped at generation 5 (loss 87.7); round 5 running.
  - The safeguard stopped the kidney water-kinetics research agent; not relaunched (§1 Blockers, §14).
  - Usage limit reached once; agents resumed after it reset. New agent: older-adult / chronic-AS phenotype.
  - Known limits: L17 and L18 updated; L19 (chronic phenotypes) and L20 (LA/veins) added.
- **2026-12-11 (about 10:15 IST):**
  - `feat/world-core` (not yet merged): 3fb4146.
    - Atrial phasic-volume and RA-wave features; vein systolic fraction.
    - RV/RA compliance merge (24 entries).
    - Fitter round 6 (55 parameters, 58 goals).
  - Fit round 5 stopped. An RA sub-fit is running ahead of round 6.
  - Baseline: atria far too stiff (LA passive emptying 3.9 mL, RA total 21.7 mL, vein systolic fraction 12%; L20).
  - LA phasic agent finished (38 targets, 23 parameter entries); two independent verifiers running.
  - The safety filter stopped a main-session reply on the respiratory-layer experiments. The layer is parked and
    its two research agents stopped (§1 Blockers, §14, L15).
  - The time labels of the two earlier 2026-12-11 entries were corrected from their commit times.
- **2026-12-11 (about 10:45 IST):**
  - `feat/world-core` (not yet merged):
    - de5656f: RA sub-fit command.
    - 657935e: ECG module on verified values, no pending.
    - 23ba9d0: diagnostic scripts.
    - b1da996: LA phasic targets and AV-plane parameters merged and bound (24 targets), with atrial timing and
      heart-volume features and round-6 LA goals.
    - 0be62e5: round-6 start and command.
  - RA sub-fit done (loss 32.0). Fit round 6 started at 10:34.
  - Breathing diagnosis, pericardium finding (L21) and Mobitz II analysis (§1 Findings).
  - Agents: AS-phenotype draft done and verifier running; new heart-lung interaction researcher.
- **2026-12-11 (about 11:00 IST):**
  - `feat/world-core`:
    - 3e9e3f8: register of fit-tuned targets, scored as same-source (75 bindings).
    - a381b40: separate RA/LA activation (`a_ia`, off by default).
  - Two coronary research agents started (A5: flow regulation; ischaemia/infarction/troponin).
  - Merged `feat/world-core` into `main` (f3360db; full suite 61 passed).
- **2026-12-11 (about 11:25 IST): usage limit reached, session paused.**
  - `feat/world-core`:
    - 9b54195: shared mitral reader; preload-direction binding.
    - 591e9cd: high-PCWP vein systolic fraction; hypokalaemia U wave.
    - 715a7b8: phenotype presets.
  - The heart-lung researcher finished: 31 parameters and 9 targets. Its conclusion: the right-heart inspiratory surge
    is the missing mechanism.
  - Five agents were stopped at the limit (relaunch from §1 briefs).
  - Fit round 6 keeps running locally (generation 2 best 132.684).
