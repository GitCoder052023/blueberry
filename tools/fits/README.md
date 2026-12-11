# Calibration start and result files

Parameter sets for `tools/calibrate_cv.py --start <file>`, kept in the repository so a fit can be resumed or
reproduced from a fresh checkout (`tools/out/` holds the working outputs).

- `cv_r4_gen5.json`: circulation fit round 4, best of generation 5 (loss 87.66 on the round-4 goals); the run was
  stopped there when round 5 was set up.
- `cv_r5_start.json`: round-5 start = `cv_r4_gen5.json` (pv_c dropped) plus prototype values for the new structure:
  a_emd 0.06, tc_a/tr_a 0.10, k_avp 0.4, k_tvp 0.3, pv_lam 0.008, pv_p0 4.5, pv_v0 74, pv_orif 0.4,
  r_ao_sa 0.08, av_l 3e-4, ao_c 0.08 (sa_c raised to keep total arterial compliance). Loss 122.9 on the round-5 goals.
  Command: `taskpolicy -b uv run python tools/calibrate_cv.py --start tools/fits/cv_r5_start.json --radius 0.35
  --maxiter 40 --popsize 4 -j 4 --out tools/out/cv_calib_r5.json`
- RA sub-fit (2026-12-11, ahead of round 6): starts from `cv_r5_start.json` and frees 12 right-atrial, caval and
  atrial-timing parameters against 24 goals, with no breathing runs. Its output holds the full parameter set and
  becomes the round-6 start (`cv_r6_start.json`, added when it ends). Command:
  `taskpolicy -b uv run python tools/calibrate_cv.py --start tools/fits/cv_r5_start.json --only ra_p0,ra_lam,ra_v0,ra_ees,ra_vd,k_tvp,vc_v0,vc_c,r_vc_ra,tc_a,tr_a,a_emd --goals rap_mean_mmhg,ra_max_ml,ra_total_ml,ra_passive_ml,rap_a_minus_mean,rap_v_minus_mean,rvedv_ml,rvef_pct,rv_lv_edv_ratio,lap_a_wave_mmhg,lap_v_wave_mmhg,pv_ar_cms,pv_ar_duration_ms,pv_sd_ratio,e_a,dt_ms,ci,sbp_mmhg,dbp_mmhg,msfp_mmhg,stressed_fraction,lvedp_mmhg,pcwp_mmhg,hr_bpm --no-breathing --radius 1.0 --maxiter 25 --popsize 8 -j 3 --out tools/out/ra_prefit.json`
- `cv_r6_start.json`: the RA sub-fit's best (25 generations, loss 43.1 to 32.01 on its 24 goals): RA max 103 mL,
  total emptying 43, mean RAP 0.7 mmHg. `a_emd` is reset from the sub-fit's 0.008 to 0.055 s, since the sub-fit
  had no timing goal and round 6 adds one (P to contraction onset, 63.5 ms).
- Round 6 (started 2026-12-11 10:34 IST): all 55 parameters, 63 goals. Beyond round 5 it adds:
  - RA phasic volumes and a/v waves, with RA active emptying added after the sub-fit dropped it to 0.8 mL;
  - LA reservoir compliance, P to contraction onset, LA max and the summed heart blood-volume swing;
  - `k_avp` bounded to 0.15-0.40.
  Command: `taskpolicy -b uv run python tools/calibrate_cv.py --start tools/fits/cv_r6_start.json --radius 0.35
  --maxiter 40 --popsize 4 -j 4 --out tools/out/cv_calib_r6.json` (log: `tools/out/cv_calib_r6.log`).
