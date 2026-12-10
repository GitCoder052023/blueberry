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

- **Last updated:** 2026-12-11, late morning, when the usage limit was reached. Four commits on `feat/world-core` (33a1d15, 40f1cf2, 6b93a65, 52b96c5) are not yet merged into `main`. The breathing and RV targets are verified, merged and bound. Breathing v2 is half done (see Breathing v2 status). All research and verifier agents were stopped at the limit; relaunch list below. A safeguard stop blocks the cardiopulmonary-reflex and blood-loss work (see Blockers).
- **Phase:** A, building the world. No Claude agent is connected to the world yet (that is Phase B).
- **Code:**
  - `feat/world-core` head is 244bdbe, merged into `main` (24b8cca) after the full test run passed (32 tests). `tests/test_ecg.py` and `tests/test_labs.py` belong to the uncommitted modules and were not run.
  - Commits since the previous merge (af721df), oldest first:
    - 59a5503, reverted in 357357e: joint baroreflex/HRV fit r1. It moved the Ursino gains (sympathetic heart-period gain down to 40%) and cost two cardiovascular targets (29/46 to 27/46).
    - 694daa3: `tools/calibrate_reflex.py --only/--goals`, to fit a subset of parameters against a subset of goals.
    - 7461a41: verified parameter sets merged: pericardium (57 kept), ECG (52), AV node (58).
    - 7265d34: caval (SVC, IVC), great-vein and tricuspid/pulmonary-valve flows recorded in the waveforms. An effusion stops growing once pericardial pressure reaches aortic pressure.
    - f347d9f: unified AV-node and His-Purkinje conduction (§6.3), fitted to human electrophysiology data (`tools/fit_avn_recovery.py`).
    - 1f6551c: HRV-only fit r2. It fits `rsa_k`, `n_sd_sym`, `n_sd_vag` and `n_tau`, with the Ursino gains fixed. Also adds the rate-matched AF protocol for the atrial-kick target and the `cv.respiration` experiment. Its commit message guessed the rate-matched AF result at about -9%; the measured value is -10.6% (below).
    - 5138dcd: physiological breath shape (`resp_ti`, `resp_tau_e`). It is off by default (`resp_ti = 0` keeps the old symmetric cosine breath) until cited values arrive.
    - 64c6d1b: the septum test now compares time-averaged septal positions. With heart-rate variability on, end-of-run snapshots land at a different point of the beat in each run.
    - 244bdbe: `Patient.initialise()` sets the slow layers' resting references from a 5-minute circulation average (`init_window`), not one 20-s sample. With the new variability (6-s MAP means vary with SD about 3 mmHg), the 20-s sample miscalibrated the kidneys: plasma volume drifted +1.1% in 6 h. Now within +0.4%.
  - **On `feat/world-core` after the merge, not yet in `main`:**
    - 33a1d15: lab layer on verified values (48 checked; 14 new source keys).
      - EFLM biological variation, with the two correlation times calibrated to the hs-cTnI within-day 4.3% and long-term 15.1% (now 4.36% and 15.04%).
      - Routine between-day analyser CVs (sodium 1.6%, not the 0.25% "desirable" rule).
      - hs-cTnI precision profile through the IFCC points.
      - Lognormal free haemoglobin per sample, fitted to Natali (ward) and DiToro (ED). The ED fit independently gives Fenn's 7.25% above 1.25 g/L.
      - Potassium is commented on or withheld by free haemoglobin.
      - Order-to-result turnaround per test group and setting.
      - labs_measurement 13/15 (13 bound).
    - 40f1cf2: hepatic-vein, infrahepatic-IVC and pulmonary-vein flows in the waveforms; named breath-phase windows in `resp_variation`, and `resp_change`.
    - 6b93a65:
      - 22 breathing and RV targets merged (`validation/targets/cv_respiration.yaml`: 13 ok, 9 fixed, 1 rejected) and bound (`validation/bindings/cv_respiration.py`).
      - Braked-expiration breath shape: `resp_te_peak` replaces `resp_tau_e`; still off by default.
      - Fix (reporting only): SVC/IVC flow channels now split the 'other' venous outflow by its two parallel paths.
    - 52b96c5:
      - The kidney compartment feels the abdominal breathing swing (`k_abd`), as the splanchnic bed does.
      - `resp_target_metrics` holds each paper's comparison in one place.
      - `tools/calibrate_cv.py` round-4 goals and parameters; not run yet.
  - **Uncommitted (main checkout):**
    - `physio/bedside.py` with its experiments and bindings (cuff blood pressure, thermometer). It keeps `pending:` values until the bedside verifier finishes.
    - The rhythm/ECG module.
    - Files: `physio/ecg.py`, `physio/labs.py`, `validation/experiments/{ecg,labs}.py`, `validation/bindings/{rhythm_ecg,labs_measurement}.py`, `tests/test_{ecg,labs}.py`, `tools/ecg_plot.py`.
    - They still hold `pending:` values. The Mobitz protocol fixes (`tools/wip/ecg_protocol.diff`) are applied to `validation/experiments/ecg.py`.
    - The committed `validation/provenance.py` already lists `physio.ecg` and `physio.labs`; it skips modules that are absent.
  - **Work in progress** (`tools/wip/`, untracked):
    - `tamp/`: breathing and tamponade diagnostics (`resp_sweep.py`, `resp_phase.py`, `rv_sweep.py`, `lam_sweep.py`) and the slow-effusion protocol prototype `subacute.py`.
    - `avn_check.py`.
    - The AV-node, effusion-cap and ECG-protocol patches kept there are already applied.
- **Built so far:** circulation core, multi-rate `Patient`, kidney and body-fluid layer v3, AV-node conduction, heart-rate variability, drug PK/PD engine (parked), 385+ verified targets, scorecard with cache and provenance checker. Details in §6 and §15.
- **Scores** (no-write runs, cool defaults):

  | Layer | Pass | Weighted pass | Note |
  |---|---|---|---|
  | cardiovascular | 29/46 (36 bound) | 60.2% | at 1f6551c. The AV-node commit dropped it to 27/46; the rate-matched AF protocol and fit r2 restored it |
  | autonomic | 9/45 (16 bound) | 16.2% | at 1f6551c (HRV fit r2); was 3/45, 5.4% |
  | renal_fluid | 31/97 (48 bound) | 33.0% | unchanged since af721df |
  | rhythm_ecg | 8/20 (11 bound, 2 same-source) | 41.2% | uncommitted module; not rescored since the AV-node model |
  | labs_measurement | 13/15 (13 bound, 9 same-source) | 87.9% | 33a1d15; SpO2 and alarms not modelled |
  | metabolism | 2/18 (2 bound) | 12.5% | |
  | coronary, respiratory | none bound | | not built |
  | pharmacology | parked | | |

- **HRV fit r2 result** (goal in brackets):
  - SDNN 47.8 ms (50), RMSSD 37.0 ms (42).
  - Deep-breathing HR difference 21.8 bpm (21.1), E/I ratio 1.34 (1.35).
  - Sequence BRS 10.6 ms/mmHg (9.4).
- **Cardiovascular failures (7 of 36 bound) and what is known about each:**
  1. **Pulsus paradoxus and pressure equalisation** (`cv.pericardium.pulsus_paradoxus`, `cv.pericardium.tamponade_equalization`). Pulsus is 3.8 mmHg at rest and 5.1 mmHg in tamponade (need >10). In tamponade: RA 6, PAD 9.5, PCWP 7 mmHg (need 10-30). Causes: the breath shape and the missing slow, kidney-compensated effusion; see the breathing finding and Next action.
  2. **Severe aortic stenosis grading** (`cv.valve.severe_as_grading`).
     - AVA 0.8 cm² gives mean gradient 35 mmHg and Vmax 3.5 m/s (need at least 40 and 4.0). AVA 1.25 and 1.75 cm² pass.
     - Stroke volume stays about 72 mL, but ejection is flat-topped: peak/mean aortic flow is 1.26.
     - 1.5x LV contractility (a stand-in for hypertrophy) reaches 42 mmHg and 4.0 m/s.
     - Needs a cited mechanism (chronic LV adaptation or ejection flow profile), not a tweak. Minners 2008 (Eur Heart J) reports that the guideline area, gradient and velocity cut-offs disagree at normal flow, so the target's probe at 0.8 cm² may itself be inconsistent. A research agent is drafting `validation/targets_draft/cv_aortic.yaml` to settle this: the real area-gradient-velocity relation, Doppler envelope shape and normal ejection profile.
  3. **Acute MR v wave** (`cv.valve.acute_mr_v_wave`).
     - LA mean pressure goes from 8 to 22.5 mmHg with a v wave of 29.5 mmHg, 7 above the mean (need more than 10). One catheter series, not yet verified, gives acute-MR patients a mean of about 24 and a v wave of about 41 mmHg.
     - Cause: the pulmonary venous compliance (10.6 mL/mmHg, linear) sits next to the LA with almost no resistance and no inertance, so it absorbs the regurgitant volume. LA stiffness hardly matters (1.5x stiffer: no change).
     - Halving the venous compliance gives v − mean 10 mmHg; tripling the vein-LA resistance gives 11.5.
     - A research agent is drafting `validation/targets_draft/cv_mitral.yaml` and `validation/params_draft/pulm_venous.yaml` (venous compliance and its pressure dependence, compliance split, vein dimensions) to choose the structure.
  4. **Cardiac function curve** (`cv.pv.cardiac_function_curve`): slope 0.29 L/min/mmHg.
  5. **Bleeding** (`cv.hemorrhage.blood_loss_1l`, `cv.hemorrhage.atls_compensation`). 15% loss gives SBP 94, HR 85; 45% gives SBP 50, HR 111. The heart-rate response is too small (L5).
- **Autonomic failures (7 of 16 bound):**
  - Baroreflex cardiac gain 3.2 ms/mmHg (target 9-33, L5/L8).
  - Valsalva: late phase II keeps falling (-22 mmHg). This is a mechanism limit (L16).
  - Strain-duration responses.
  - Three blood-donation targets.
  - Intrinsic heart rate 105 bpm (target 80-102).
- **Breathing finding (2026-12-11), which sets the next work:**
  - With the symmetric cosine breath, right-heart filling peaks in expiration. RV stroke volume and tricuspid E fall 1-4% in inspiration instead of rising. Caval inflow rises only 6-9% (SVC) and 6-8% (IVC) at the current 2.2 mmHg swing.
  - This holds at the verified 4.5 mmHg swing (`quiet_pleural_swing_pool`) too. Great-vein compliance, abdominal pressure transmission and unstressed volume did not change the phase.
  - Real quiet breathing: active inspiration over about 40% of the breath, then passive exponential expiration and an end-expiratory pause.
  - The breath-shape mechanism (5138dcd) with provisional values (40% inspiration, 0.5 s expiratory time constant) at 4.5 mmHg already corrects the direction:
    - RV stroke volume +2.4% in inspiration, or +4 to +6% with stiffer great veins.
    - Mitral E -1 to -2%.
    - SVC +15 to +28%, IVC +8 to +18%.
  - Measured with each drafted target's own definition (`resp_variation` breath-phase windows), with the provisional breath (model vs draft target):
    - End-inspiration vs end-expiration: RV EDV +4% (Claessen +18%) and RV stroke volume +6% (+21%). Both are too small.
    - Pulmonary-artery net flow +2% (Weiss +8.4%).
    - IVC flow at end-inspiration +20% (Weiss -18.7%): the opposite sign, because the abdomen is not yet compressed in inspiration (`k_abd` = 0).
    - SVC forward flow, inspiration/expiration 1.29 (Appleton 1.34): close. Hepatic vein 1.15 (Hsia 1.7): too small.
    - Early inspiration vs early expiration: tricuspid E -6% and VTI -3% (Zoghbi +15% and +27%); mitral E +0.3% and VTI +1.7% (Zoghbi -5% and -16%). Wrong sign: right-heart filling lags the fall in pleural pressure by about 0.2 of a breath.
    - So breathing v2 needs the abdominal pump and a faster right-heart filling response, not only the breath shape.
  - Tamponade with 375 mL at 4.5 mmHg gives pulsus 3.5-5.4 mmHg and a transpericardial swing of 0.8-1.3 mmHg. Targets: Shabetai, pulsus about 13.6 mmHg with a 6 mmHg swing and +4.5 mmHg transpericardial; ASE, mitral E variation >30% and tricuspid >60%.
  - A stiffer sac reaches CO -35% at 275-375 mL, but sac pressure stays about 10 mmHg and RA about 6 mmHg. Equalisation at 10-30 mmHg needs the slow, kidney-compensated protocol.
- **AV-node model results (f347d9f):**
  - Resting PR 165 ms. 1:1 conduction up to 170/min (PR 240 ms); Wenckebach by 190/min.
  - Untreated AF 121-127/min (RR coefficient of variation 0.24). Complete heart block: 42/min junctional escape.
  - Rate-matched AF (`cv.af_rate_matched`: nodal times x1.8, HR 75 vs sinus 73) loses 10.6% of stroke volume. That passes the -30 to -10% band only at its edge, so atrial transport may be weak.
  - `avn_kv` and `avn_ks` (autonomic scaling of nodal times) are structural 1.0. Their verifier was cut off by the safeguard (Blockers) and is not relaunched.
  - **AF rate target, still open:** `rhythm_ecg.af.rapid_ventricular_rate` (140-160 bpm) describes symptomatic patients selected for fast rates, but the binding tests a resting patient. Horjen 2016 (resting AF about 95 +/- 15 bpm) needs checking for rate-control drugs before any rebinding.
- **Blood-pressure cuff model:** pending verification of `bedside.yaml`. Wax 2011 gives a cuff-minus-arterial systolic slope of -0.32 per mmHg (pivot 111) with SD 16; ours uses -0.15 and SD 6.
- **Breathing targets drafted:** 23 entries in `validation/targets_draft/cv_respiration.yaml`.
  - RV CMR volumes: Petersen 2017.
  - Respiratory changes: Claessen 2014 (RV and LV volumes), Weiss 2024 (pulmonary artery and IVC flow), Appleton 1987 (SVC), Hsia 2000 (hepatic vein, low confidence) and Zoghbi 1990 (tricuspid and mitral E and VTI).
  - Two qualitative IVC entries: Joseph 2020 and Raju 2026.
- **Agents:** none running. All were stopped when the usage limit was reached (2026-12-11), and their partial work was not written. Relaunch each one from its brief; every draft gets an independent verifier before merging (§8.2):
  - Verify `validation/params_draft/breathing.yaml` (37 entries) → `breathing.verify.yaml`, then `uv run python tools/merge_verified_params.py breathing`. **This blocks breathing v2.**
  - Verify `validation/params_draft/bedside.yaml` → `bedside.verify.yaml`. It blocks committing `physio/bedside.py`, which still holds `pending:` values.
  - Aortic stenosis and ejection-profile targets → `validation/targets_draft/cv_aortic.yaml`.
  - Acute MR and pulmonary venous system → `validation/targets_draft/cv_mitral.yaml` and `validation/params_draft/pulm_venous.yaml`.
  - Replace the ECG placeholder values (edits `physio/ecg.py`). It had reached the rhythm_ecg baseline scorecard; check `git diff physio/ecg.py` before relaunching.
  - Posture and gravity parameters → `validation/params_draft/posture.yaml` (16 unbound `auto.tilt.*` / `auto.stand.*` targets). Never written.
  - Do not relaunch the cardiopulmonary-reflex / lower-body-suction / blood-loss research (Blockers).
- **Breathing v2 status (2026-12-11):**
  - Scored at defaults (legacy breath, `k_abd` 0):
    - RV CMR targets: 4/5 bound pass (RVEDV 122 mL, RVEF 64%). The RV/LV EDV ratio 0.84 fails (0.91-1.27).
    - Breathing targets: 3/12 bound pass.
  - Sweeps (`tools/wip/breath/sweep.py`, untracked) with the candidate breath: `resp_ti` 0.42, `resp_te_peak` 0.3, `pit_amp` 4.5, `rsa_ref` 4.5. Best so far, after the kidney fix:
    - `k_abd` 1.1, `rv_lam` 0.007 (more compliant RV) and `vc_c` 4 pass 6/11: RV EDV +3.4%, RV SV +5.2%, MPA +3.6%, IVC -18.6% (target -17.2).
    - `k_abd` 0.5 with `rv_lam` 0.007 passes 7/11 (IVC -9.7%).
  - Still failing in every case:
    - Early-inspiration tricuspid E and VTI (model -7 to +3%; targets +15 and +27%) and mitral E and VTI (model +0.2 to +1.6%; targets -5 and -16%).
    - SVC ratio 1.10-1.18 (target 1.17-1.51). Weiss's own SVC rise is smaller (+14%).
    - Likely missing mechanisms:
      - Lung inflation does not raise pulmonary blood volume, so there is no inspiratory LV-filling fall.
      - Thoracic great veins (`vc_c` 15 mL/mmHg, about 150 mL) probably lump extrathoracic veins, which buffers and delays right-heart filling.
      - No abdominal IVC compartment (waterfall node only).
  - A more compliant RV is also what the RV CMR targets ask for (model RVEDV 122 vs 182 mL).
  - Next:
    1. Merge the verified breathing values (`resp_ti`, `resp_te_peak`, `pit_amp`, `k_abd`; the draft says `k_abd` about 1.1 supine, Ti/Ttot about 0.40).
    2. Try the lung-volume effect on pulmonary blood volume.
    3. Run calibrator round 4: `taskpolicy -b uv run python tools/calibrate_cv.py --radius 0.3 --maxiter 40 --popsize 4 -j 4`, from a detached worktree (`--no-breathing` for a cheaper pass). It frees RV diastolic and great-vein parameters against RV and breathing goals.
    4. Refit HRV.
- **Parameter research and verification:**
  - Merged: pericardium (57 kept, 4 rejected), ECG (52), AV node (58).
  - Merged since: `labs` (48 entries, 33a1d15), breathing/RV targets (22, 6b93a65).
  - Verifiers stopped unfinished: `bedside` (65 entries) and `breathing` (37 entries).
- **Next action:**
  1. **Breathing model v2** (see Breathing v2 status). First relaunch the breathing-parameter verifier, then:
     - Verify both drafts independently and merge them.
     - Set `resp_ti`, `resp_tau_e`, `pit_amp` 4.5 mmHg with `rsa_ref` 4.5, and `k_abd` from the cited abdominal/pleural swing ratio.
     - Bind the respiratory targets and add them as goals to `tools/calibrate_cv.py` (`vc_c`, `vc_v0`, `r_vc_ra`, possibly `k_abd`).
     - Refit the circulation, then refit HRV (r3).
  2. **Tamponade:**
     - Add the slow, kidney-compensated effusion protocol (`tools/wip/tamp/subacute.py`, effusion fluid drawn from plasma).
     - Add a breathing-effort setting for breathlessness (swing about 10-11 mmHg, Naughton 1995, Lenique 1997).
     - Rescore pulsus and equalisation.
  3. **Severe AS grading and acute MR v wave:** find cited mechanisms (chronic LV adaptation to pressure load; ejection flow profile; acute LA compliance).
  4. **Bleeding/ATLS and baroreflex cardiac gain: BLOCKED (see Blockers).** The cardiopulmonary-reflex part (L5) and the lower-body-suction targets wait for the user's decision. Posture (tilt and standing, 16 unbound targets) is being researched separately: `validation/params_draft/posture.yaml`.
  5. **ECG and labs:** when their agents finish:
     - Verify, merge and replace the `pending:` values.
     - Commit the modules.
     - Rescore `rhythm_ecg` (the Mobitz bindings should now run) and `labs_measurement`.
  6. **Kidney/fluid failures that do not involve salt loading:** water-load ADH, creatinine timing, 12-h water deprivation.
  7. **Drug formulary:** parked by the user.
- **Blockers:**
  - **Drug-response calibration is paused.** On 2026-12-10 the Opus 5.5 safeguard (`[bio]`) cut off two main-session replies: one during a kidney salt-loading analysis, one during diuretic dose-response calibration. A cut-off reply is discarded with its unfinished tool calls; the session itself continues.
  - **User decision (2026-12-10): keep the drug layer parked.** Work continues on the circulation, reflexes, rhythm/ECG and labs.
  - Do not resume drug-response calibration (or the kidney salt-loading analysis) unless the user reopens it.
  - The same safeguard stopped the AV-node "B" verifier (autonomic and drug modulation of conduction, AF conduction); do not relaunch it.
  - **2026-12-11:** the safeguard (`[bio]`, request req_011Chtc9CNAi71b77LYvsZYe) stopped the research agent drafting cardiopulmonary-reflex, lower-body-negative-pressure and blood-loss-response parameters (`cardiopulmonary.yaml`, never written). Do not relaunch it or do that research in this setup. The bleeding/ATLS targets (L5) and `auto.lbnp.*` stay blocked until the user decides. The user was told.
  - Work that has not triggered the safeguard so far: circulation, reflexes, AV-node conduction from electrophysiology studies, documentation.
- **Compute rule:** run heavy jobs at background priority (`taskpolicy -b`) with at most 4-6 workers (`validation/cool.py` DEFAULT_JOBS = 4). Run long jobs from a detached worktree (`git worktree add --detach`, `PYTHONPATH=<worktree>`). Full speed only with the user's agreement.
- **How to resume:**
  1. Read this section, then §12 and §13.
  2. Run `uv run pytest`.
  3. Run `uv run python -m validation.scorecard --layer cardiovascular --no-write`.
  4. Work down the Next action list.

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
| L13 | ECG morphology parameters are provisional (`pending:`, not committed); no bundle-branch block, infarct Q waves, ST elevation or digoxin morphology yet | Every ECG read by the agent | In progress: verified `ecg.yaml` merged (7461a41); an agent is replacing the placeholders |
| L14 | Lab biological variation is applied to reported values only; the simulated physiology does not see it. One turnaround distribution (ED troponin) serves every test | Lab-driven decisions, repeat testing | Open |
| L15 | No SpO₂, respiratory-rate or monitor-alarm measurement model yet (needs the respiratory layer for true SaO₂) | Monitoring, alarm fatigue | Open |
| L16 | Valsalva late phase II: blood pressure keeps falling during the strain (about -22 mmHg) instead of recovering (at least +4.5). Fit r1 could not fix it with reflex gains, so a mechanism is missing (candidates: reflex venoconstriction of the splanchnic bed, the time course of the strain itself) | Autonomic testing, any case that uses Valsalva | Open |
| L17 | The default breath is a symmetric cosine at a 2.2 mmHg swing. RV stroke volume and tricuspid E fall in inspiration instead of rising, and the swing is half the verified healthy value (`quiet_pleural_swing_pool`, about 4.5 mmHg) | Pulsus paradoxus, respiratory variation of flows, RSA | In progress: breath shape built (5138dcd), off until cited values arrive |
| L18 | Severe aortic stenosis at normal flow: AVA 0.8 cm² gives a mean gradient of 35 mmHg and Vmax 3.5 m/s (guideline classes need at least 40 mmHg and 4.0 m/s). Ejection is flat-topped (peak/mean flow 1.26) and the LV does not adapt to the pressure load | Aortic stenosis cases | Open |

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
- **2026-12-11 (late morning):**
  - `feat/world-core`, not yet merged:
    - 33a1d15: lab layer on verified values.
    - 40f1cf2: extra flow channels and breath-phase windows.
    - 6b93a65: 22 breathing and RV targets merged and bound; braked-expiration breath shape; caval flow-split fix.
    - 52b96c5: kidneys feel the abdominal breathing swing; shared breathing metrics; calibrator round-4 goals.
  - Breathing sweeps (§1, Breathing v2 status).
  - The safeguard (`[bio]`) stopped the cardiopulmonary-reflex / LBNP / blood-loss research agent. Blocked until the user decides.
  - Usage limit reached. All agents stopped (§1 relaunch list).
