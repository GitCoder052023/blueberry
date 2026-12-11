"""Breathing v2 exploration: the verified breathing targets under candidate breath settings and venous
structure. Each case builds the circulation with its overrides, calibrates the reflex reference, settles,
then measures 240 s of quiet breathing with the same comparisons as validation/bindings/cv_respiration.py.

    taskpolicy -b uv run python tools/wip/breath/sweep.py [case ...]
"""
from __future__ import annotations

import sys
import time

from physio.cvsim import CVSim, calibrate_reflex_reference
from physio.params import default_params
from validation.experiments.cv import resp_change, resp_variation

# target id suffix: (band lo, band hi)
BANDS = {"rvedv": (2, 34), "rvsv": (1, 41), "lvedv_e": (-9, 19), "lvsv_e": (-16, 24), "mpa": (1.5, 11.5),
         "ivc": (-28, -9), "svc": (1.17, 1.51), "tv_e": (5, 25), "tv_vti": (14, 40), "mv_e": (-15, 0),
         "mv_vti": (-24, -8)}


def metrics(o: dict) -> dict:
    m = {"rvedv": resp_change(o, "rv_edv", "end_insp", "end_exp", "mean"),
         "rvsv": resp_change(o, "rv_sv", "end_insp", "end_exp", "mean"),
         "lvedv_e": resp_change(o, "lv_edv", "end_exp", "end_insp", "mean"),
         "lvsv_e": resp_change(o, "lv_sv", "end_exp", "end_insp", "mean"),
         "mpa": resp_change(o, "mpa_net", "insp", "end_exp"),
         "ivc": resp_change(o, "ivc", "end_insp", "end_exp"),
         "svc": o["svc_fwd"]["win"]["insp"] / o["svc_fwd"]["win"]["exp"],
         "tv_e": resp_change(o, "tv_e", "early_insp", "early_exp"),
         "tv_vti": resp_change(o, "tv_vti", "early_insp", "early_exp"),
         "mv_e": resp_change(o, "mv_e", "early_insp", "early_exp"),
         "mv_vti": resp_change(o, "mv_vti", "early_insp", "early_exp")}
    return m


V2 = dict(resp_ti=0.42, resp_te_peak=0.30, pit_amp=4.5, rsa_ref=4.5)
CASES = {
    "default": {},
    "v2_kabd0": dict(V2, k_abd=0.0),
    "v2_kabd1.1": dict(V2, k_abd=1.1),
    "v2_kabd1.1_vc8": dict(V2, k_abd=1.1, vc_c=8.0),
    "v2_kabd1.1_vc4": dict(V2, k_abd=1.1, vc_c=4.0),
    "v2_kabd1.1_vc4_rvcra.5": dict(V2, k_abd=1.1, vc_c=4.0, r_vc_ra=0.0057),
    "v2_amp2.8_kabd1.1_vc4": dict(V2, pit_amp=2.8, rsa_ref=2.8, k_abd=1.1, vc_c=4.0),
    # more compliant RV (flatter end-diastolic pressure-volume relation)
    "v2k_rvlam.010": dict(V2, k_abd=1.1, rv_lam=0.010),
    "v2k_rvlam.007": dict(V2, k_abd=1.1, rv_lam=0.007),
    "v2k_rvlam.005": dict(V2, k_abd=1.1, rv_lam=0.005),
    "v2k_vc8_rvlam.007": dict(V2, k_abd=1.1, vc_c=8.0, rv_lam=0.007),
    "v2k_vc4_rvlam.007": dict(V2, k_abd=1.1, vc_c=4.0, rv_lam=0.007),
    "v2k0_vc8_rvlam.007": dict(V2, k_abd=0.0, vc_c=8.0, rv_lam=0.007),
    "v2k_vc8_rvlam.007_p0.1": dict(V2, k_abd=1.1, vc_c=8.0, rv_lam=0.007, rv_p0=1.0),
    # after exposing the kidneys to the abdominal swing (renal-abdominal fix)
    "v2k.5_rvlam.007": dict(V2, k_abd=0.5, rv_lam=0.007),
    "v2k.5_vc4_rvlam.007": dict(V2, k_abd=0.5, vc_c=4.0, rv_lam=0.007),
    "v2k_vc4_rvlam.007_v0+": dict(V2, k_abd=1.1, vc_c=4.0, rv_lam=0.007, rv_v0=70.0),
    "v2k.5_vc4_rvlam.007_v0+": dict(V2, k_abd=0.5, vc_c=4.0, rv_lam=0.007, rv_v0=70.0),
    "v2k.5_vc2_rvlam.007_v0+": dict(V2, k_abd=0.5, vc_c=2.0, rv_lam=0.007, rv_v0=70.0),
    # verified breathing (defaults since the breathing merge): resp_ti 0.42, te_peak 0.29, lung_tau 0.35,
    # pit_amp 2.435 (total swing 3.8 cmH2O), k_abd 1.239
    "D_tau0": dict(lung_tau=0.0),
    "D_k1.58": dict(k_abd=1.58),
    "D_rvlam.007": dict(rv_lam=0.007),
    "D_rvlam.007_vc4": dict(rv_lam=0.007, vc_c=4.0),
    "D_rvlam.007_vc4_iap3": dict(rv_lam=0.007, vc_c=4.0, iap0=3.0),
    "D_rvlam.007_vc4_iap4": dict(rv_lam=0.007, vc_c=4.0, iap0=4.0),
    "D_rvlam.007_vc4_iap5": dict(rv_lam=0.007, vc_c=4.0, iap0=5.0),
    "D_rvlam.007_vc3_iap4": dict(rv_lam=0.007, vc_c=3.0, iap0=4.0),
    "D_rvlam.007_iap4": dict(rv_lam=0.007, iap0=4.0),
    "D_rvlam.007_vc4_iap4_rvc.006": dict(rv_lam=0.007, vc_c=4.0, iap0=4.0, r_vc_ra=0.006),
    "D_rvlam.006_vc4_iap4_rv0+": dict(rv_lam=0.006, vc_c=4.0, iap0=4.0, rv_v0=60.0),
}


def run_case(name: str, ov: dict) -> dict:
    s = CVSim(params=default_params(**ov), seed=0)
    calibrate_reflex_reference(s)
    s.settle(60.0)
    o = resp_variation(s, 240.0)
    m = metrics(o)
    m["rvedv_ml"] = o["rv_edv"]["mean"]
    m["lvedv_ml"] = o["lv_edv"]["mean"]
    m["rv_phase"] = o["rv_edv"]["phase_max"]
    m["tv_phase"] = o["tv_e"]["phase_max"]
    return m


def main(names: list[str]) -> None:
    keys = list(BANDS)
    print(f"{'case':28s} " + " ".join(f"{k:>8s}" for k in keys) + "  in-band")
    print(f"{'band':28s} " + " ".join(f"{str(BANDS[k][0]) + '..' + str(BANDS[k][1]):>8s}" for k in keys))
    for n in names or list(CASES):
        t0 = time.time()
        m = run_case(n, CASES[n])
        ok = sum(BANDS[k][0] <= m[k] <= BANDS[k][1] for k in keys)
        print(f"{n:28s} " + " ".join(f"{m[k]:8.2f}" for k in keys) + f"  {ok}/{len(keys)}  "
              f"RVEDV {m['rvedv_ml']:.0f} LVEDV {m['lvedv_ml']:.0f} RV max@{m['rv_phase']:.2f} "
              f"TV-E max@{m['tv_phase']:.2f} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
