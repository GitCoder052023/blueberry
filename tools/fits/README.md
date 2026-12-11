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
