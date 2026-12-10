"""Write a circulation fit (tools/calibrate_cv.py) or a baroreflex fit (tools/calibrate_reflex.py) into
physio/params.py.

Each fitted parameter gets its new value and a provenance label naming what it was tuned against
(the calibrate_cv.py GOALS). The free-text note of each entry is kept.

    uv run python tools/apply_cv_calib.py [--kind cv|reflex] [--fit tools/out/cv_calib.json] [--tag r1] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ANCHORS_CV = ("cv.rest.*, cv.cmr.lvedv_male, cv.cmr.lvef_male, cv.volume.stressed_fraction, cv.volume.msfp, "
           "cv.flow.*, cv.pv.ees, cv.pv.ea_ees_ratio, cv.pv.cardiac_function_curve, cv.shock.cpo_normal, "
           "cv.rate.atrial_pacing, cv.sti.lvet_index_male, nagueh2009 E/A and DT")
ANCHORS_REFLEX = ("auto.baro.young_men_cardiac_gain, auto.valsalva.ratio_young_men, "
                  "auto.valsalva.strain_duration_response, auto.valsalva.phases, auto.hrv.sdnn_5min, "
                  "auto.hrv.rmssd_5min, auto.hrv.rsa_deep_breathing_hr_difference, auto.hrv.rsa_ei_ratio, "
                  "auto.baro.control_spontaneous_gain")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("cv", "reflex"), default="cv")
    ap.add_argument("--fit", default=None)
    ap.add_argument("--tag", default="r1")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.kind == "cv":
        from tools.calibrate_cv import PARAMS
        anchors, what, default_fit = ANCHORS_CV, "cv fit", "cv_calib.json"
    else:
        from tools.calibrate_reflex import PARAMS
        anchors, what, default_fit = ANCHORS_REFLEX, "baroreflex fit", "reflex_calib.json"
    fit = json.loads(Path(a.fit or ROOT / "tools" / "out" / default_fit).read_text())["params"]
    path = ROOT / "physio" / "params.py"
    src = path.read_text()
    label = f"calibrated:{what} {a.tag} (tools/calibrate_{a.kind}.py) to {anchors}"
    bounds = {n: (lo, hi) for n, lo, hi, _ in PARAMS}
    for name, val in fit.items():
        pat = re.compile(r'^(\s*"' + re.escape(name) + r'":\s*\()([^,]+),\s*"([^"]*)"', re.M)
        m = pat.search(src)
        if m is None:
            raise SystemExit(f"{name}: entry not found in params.py")
        lo, hi = bounds[name]
        edge = " (AT BOUND)" if min(val - lo, hi - val) <= 0.01 * (hi - lo) else ""
        print(f"  {name:10s} {m.group(2).strip():>10s} -> {val:.6g}{edge}")
        src = src[:m.start()] + f'{m.group(1)}{val:.6g}, "{label}"' + src[m.end():]
    if not a.dry_run:
        path.write_text(src)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
