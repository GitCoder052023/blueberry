"""Render a simulated 12-lead ECG the way an electrocardiograph prints it (25 mm/s, 10 mm/mV, 3 x 4 layout
plus a lead II rhythm strip), for visual review.

    uv run python tools/ecg_plot.py --rhythm sinus --out /tmp/ecg.png
    uv run python tools/ecg_plot.py --rhythm af --k 7.2 --out /tmp/ecg_af_hyperk.png
    uv run python tools/ecg_plot.py --set m_avn=2.4 --out /tmp/ecg_wenckebach.png     # any core parameter
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import physio.cv_core as cv  # noqa: E402
from physio.cvsim import CVSim, calibrate_reflex_reference  # noqa: E402
from physio.ecg import LEAD_INDEX, EcgRecorder  # noqa: E402
from physio.params import default_params  # noqa: E402

RHYTHMS = {"sinus": cv.RHYTHM_SINUS, "af": cv.RHYTHM_AF, "chb": cv.RHYTHM_CHB, "vt": cv.RHYTHM_VT}
LAYOUT = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]


def render(t: np.ndarray, x: np.ndarray, title: str, out: str) -> None:
    fs = 1.0 / (t[1] - t[0])
    seg = int(round(2.5 * fs))
    fig, ax = plt.subplots(figsize=(11.0, 8.5))
    # grid: 1 mm = 0.04 s horizontally, 0.1 mV vertically; the plot works in seconds and mV
    w, rows = 10.0, 4
    row_h = 3.0
    ax.set_xlim(0, w)
    ax.set_ylim(-row_h * rows + 1.0, 1.5)
    for xm in np.arange(0, w + 1e-9, 0.04):
        ax.axvline(xm, color="#f4c7c7", lw=0.3 if round(xm / 0.04) % 5 else 0.8, zorder=0)
    for ym in np.arange(-row_h * rows + 1.0, 1.5 + 1e-9, 0.1):
        ax.axhline(ym, color="#f4c7c7", lw=0.3 if round(ym / 0.1) % 5 else 0.8, zorder=0)
    for r, names in enumerate(LAYOUT):
        base = -r * row_h
        for c, name in enumerate(names):
            j = LEAD_INDEX[name]
            s = x[c * seg:(c + 1) * seg, j]
            tt = c * 2.5 + np.arange(s.size) / fs
            ax.plot(tt, base + s, color="black", lw=0.7)
            ax.text(c * 2.5 + 0.05, base + 0.9, name, fontsize=9)
    base = -3 * row_h
    ax.plot(np.arange(x.shape[0]) / fs, base + x[:, LEAD_INDEX["II"]], color="black", lw=0.7)
    ax.text(0.05, base + 0.9, "II", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect(0.4)          # 0.04 s per mm horizontally, 0.1 mV per mm vertically
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rhythm", default="sinus", choices=sorted(RHYTHMS))
    ap.add_argument("--k", type=float, default=4.2, help="serum potassium, mmol/L")
    ap.add_argument("--sex", default="M")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="set a circulation-core parameter after the rhythm (repeatable)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = CVSim(params=default_params(), seed=a.seed)
    calibrate_reflex_reference(s)
    s.settle(30.0)
    s.set_param("rhythm", RHYTHMS[a.rhythm])
    for kv in a.set:
        name, val = kv.split("=", 1)
        s.set_param(name.strip(), float(val))
    if a.set:
        s.settle(30.0)
    rec = EcgRecorder(sex=a.sex, seed=a.seed)
    for _ in range(4):
        rec.add(s.run(10.0), k_mmol=a.k)
    t, x = rec.strip(10.0)
    m = rec.measure()
    title = (f"{a.rhythm}, K {a.k:.1f} mmol/L | HR {m.get('hr_bpm', float('nan')):.0f}  PR {m.get('pr_ms', float('nan')):.0f}"
             f"  QRS {m.get('qrs_ms', float('nan')):.0f}  QT/QTcB/QTcF {m.get('qt_ms', float('nan')):.0f}/"
             f"{m.get('qtc_bazett_ms', float('nan')):.0f}/{m.get('qtc_fridericia_ms', float('nan')):.0f} ms"
             f"  axis {m.get('qrs_axis_deg', float('nan')):.0f} deg")
    render(t - t[0], x, title, a.out)
    print(title)


if __name__ == "__main__":
    main()
