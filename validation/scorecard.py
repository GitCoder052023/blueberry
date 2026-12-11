"""Score every realism target against the simulator and write the report.

Usage:
    uv run python -m validation.scorecard [--drafts] [--layer cardiovascular] [--only cv.rest]
                                          [--seed 0] [--no-write]

Outputs (validation/report/):
    scorecard.md    human-readable summary, worst targets first
    scorecard.json  full machine-readable results
    history.csv     one line per run (append-only), for tracking improvement
"""
from __future__ import annotations

import argparse
from pathlib import Path
import csv
import datetime as dt
import json
import math
import os
import subprocess
import time
import traceback
from dataclasses import asdict, dataclass, field

import numpy as np

from .loader import ROOT, Target, load_targets
from .cool import DEFAULT_JOBS, background_self
from .registry import BINDINGS, Ctx, code_version

REPORT_DIR = os.path.join(ROOT, "report")
ERR_CAP = 5.0  # normalised error cap per observation (keeps one wild miss from dominating)


@dataclass
class Result:
    id: str
    layer: str
    kind: str
    importance: int
    description: str
    status: str                     # pass | fail | unbound | error
    measured: list = field(default_factory=list)
    expected: list = field(default_factory=list)   # list of (variable, t_min, value, band, units)
    err: float = 0.0                # mean normalised distance outside the band(s)
    message: str = ""
    citation: str = ""
    binding_note: str = ""
    same_source: bool = False       # parameter taken from the target's own source (see registry.Binding)


def norm_err(v: float, band: tuple[float, float], central: float | None) -> float:
    """0 inside the band; otherwise distance outside the band in units of band half-width."""
    lo, hi = band
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ERR_CAP
    if lo <= v <= hi:
        return 0.0
    half = (hi - lo) / 2.0
    if half <= 0:
        half = max(abs(central or lo) * 0.05, 1e-9)
    d = (lo - v) if v < lo else (v - hi)
    return min(d / half, ERR_CAP)


def score_target(t: Target, ctx: Ctx) -> Result:
    r = Result(id=t.id, layer=t.layer, kind=t.kind, importance=t.importance,
               description=t.description, status="unbound", citation=t.citation)
    b = BINDINGS.get(t.id)
    if t.band is not None:
        r.expected = [(t.variable, None, t.value, list(t.band), t.units)]
    elif t.observations:
        r.expected = [(o.variable, o.t_min, o.value, list(o.band), o.units) for o in t.observations]
    else:
        r.expected = [("rule", None, None, None, t.rule)]
    if b is None:
        r.err = ERR_CAP
        r.message = "no binding yet (mechanism or protocol not implemented)"
        return r
    r.binding_note = b.note
    r.same_source = b.same_source
    try:
        out = b.fn(ctx, t)
    except NotImplementedError as e:
        r.status, r.err, r.message = "unbound", ERR_CAP, f"not implemented: {e}"
        return r
    except Exception as e:  # noqa: BLE001 - a crashing protocol is itself a finding
        r.status, r.err = "error", ERR_CAP
        r.message = f"{type(e).__name__}: {e}"
        r.measured = [traceback.format_exc(limit=3)]
        return r
    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], (bool, np.bool_)):
        out = (bool(out[0]), out[1])
        ok, desc = out
        r.measured = [desc]
        r.status = "pass" if ok else "fail"
        r.err = 0.0 if ok else 1.0
        return r
    if t.band is not None:
        v = float(out)
        r.measured = [v]
        r.err = norm_err(v, t.band, t.value)
    elif t.observations:
        vals = list(out)
        if len(vals) != len(t.observations):
            r.status, r.err = "error", ERR_CAP
            r.message = f"binding returned {len(vals)} values for {len(t.observations)} observations"
            return r
        r.measured = [float(v) if v is not None else float("nan") for v in vals]
        errs = [norm_err(v, o.band, o.value) for v, o in zip(r.measured, t.observations)]
        r.err = sum(errs) / len(errs)
    else:
        r.status, r.err = "error", ERR_CAP
        r.message = "rule target binding must return (bool, str)"
        return r
    r.status = "pass" if r.err == 0.0 else "fail"
    return r


def summarise(results: list[Result]) -> dict:
    def agg(rs: list[Result]) -> dict:
        w = sum(r.importance for r in rs) or 1
        return {
            "n": len(rs),
            "bound": sum(r.status != "unbound" for r in rs),
            "pass": sum(r.status == "pass" for r in rs),
            "pass_same_source": sum(r.status == "pass" and r.same_source for r in rs),
            "fail": sum(r.status == "fail" for r in rs),
            "error": sum(r.status == "error" for r in rs),
            "weighted_pass": sum(r.importance * (r.status == "pass") for r in rs) / w,
            "weighted_err": sum(r.importance * r.err for r in rs) / w,
        }
    layers = sorted({r.layer for r in results})
    return {"all": agg(results), "layers": {L: agg([r for r in results if r.layer == L]) for L in layers}}


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return "nogit"


def _fmt(x) -> str:
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def write_report(results: list[Result], summary: dict, problems: list[str], meta: dict) -> None:
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "scorecard.json"), "w") as f:
        json.dump({"meta": meta, "summary": summary, "problems": problems,
                   "results": [asdict(r) for r in results]}, f, indent=1, default=str)
    a = summary["all"]
    lines = [
        "# Realism scorecard",
        "",
        f"Run {meta['time']} · commit `{meta['sha']}` · seed {meta['seed']} · "
        f"{meta['wall_s']:.0f} s wall · drafts included: {meta['drafts']}",
        "",
        f"**{a['pass']}/{a['n']} targets pass** ({a['bound']} bound, {a['n'] - a['bound']} unbound, "
        f"{a['error']} errors; {a['pass_same_source']} of the passes only confirm a parameter taken from the "
        f"target's own source). Importance-weighted pass rate **{100 * a['weighted_pass']:.1f}%**, "
        f"weighted error {a['weighted_err']:.3f} (0 = all inside their bands).",
        "",
        "| Layer | Targets | Bound | Pass | Fail | Error | Weighted pass |",
        "|---|---|---|---|---|---|---|",
    ]
    for L, s in summary["layers"].items():
        lines.append(f"| {L} | {s['n']} | {s['bound']} | {s['pass']} | {s['fail']} | {s['error']} | "
                     f"{100 * s['weighted_pass']:.0f}% |")
    bad = sorted([r for r in results if r.status in ("fail", "error")],
                 key=lambda r: -(r.importance * r.err))
    lines += ["", "## Failing targets (worst first: importance × error)", "",
              "| # | Target | Imp | Measured | Expected (band) | Err | Note |", "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(bad, 1):
        meas = ", ".join(_fmt(m) for m in r.measured)[:80]
        exp = "; ".join(f"{e[0]}{'@' + _fmt(e[1]) + 'min' if e[1] is not None else ''} "
                        f"{_fmt(e[2]) if e[2] is not None else ''} {e[3]}" for e in r.expected)[:110]
        lines.append(f"| {i} | `{r.id}` | {r.importance} | {meas} | {exp} | {r.err:.2f} | "
                     f"{r.message[:60]} |")
    good = [r for r in results if r.status == "pass"]
    lines += ["", f"## Passing targets ({len(good)})", ""]
    for r in good:
        lines.append(f"- `{r.id}`: {', '.join(_fmt(m) for m in r.measured)[:60]} "
                     f"(band {r.expected[0][3] if r.expected else ''})"
                     + (" — same source as the parameter (implementation check only)" if r.same_source else ""))
    unb = [r for r in results if r.status == "unbound"]
    lines += ["", f"## Unbound targets ({len(unb)}): mechanism or protocol not yet built", ""]
    for L in sorted({r.layer for r in unb}):
        ids = [r.id for r in unb if r.layer == L]
        lines.append(f"- **{L}** ({len(ids)}): " + ", ".join(f"`{i}`" for i in ids))
    if problems:
        lines += ["", f"## Target file problems ({len(problems)})", ""] + [f"- {p}" for p in problems]
    lines += ["", "## Experiment timings (s)", ""]
    for k, v in sorted(meta.get("timings", {}).items(), key=lambda kv: -kv[1])[:30]:
        lines.append(f"- {k}: {v:.1f}")
    with open(os.path.join(REPORT_DIR, "scorecard.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    hist = os.path.join(REPORT_DIR, "history.csv")
    new = not os.path.exists(hist)
    with open(hist, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "sha", "drafts", "n", "bound", "pass", "fail", "error",
                        "weighted_pass", "weighted_err"])
        w.writerow([meta["time"], meta["sha"], meta["drafts"], a["n"], a["bound"], a["pass"],
                    a["fail"], a["error"], f"{a['weighted_pass']:.4f}", f"{a['weighted_err']:.4f}"])


CACHE_DIR = Path(__file__).resolve().parent / ".expcache"
_WCTX: Ctx | None = None


def _worker_init(seed: int, cache_dir: str, version: str) -> None:
    global _WCTX
    background_self()
    from . import bindings  # noqa: F401
    from . import registry
    registry._CODE_VERSION = version      # the parent's hash: source edits during a run can't mislabel results
    _WCTX = Ctx(seed=seed, cache_dir=cache_dir)


def _worker_score(t: Target) -> tuple[Result, dict]:
    r = score_target(t, _WCTX)
    return r, dict(_WCTX.timings)


def _prune_cache(days: float = 3.0) -> None:
    if not CACHE_DIR.exists():
        return
    cutoff = time.time() - days * 86400
    for p in CACHE_DIR.iterdir():
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
        except FileNotFoundError:
            pass


def run(drafts: bool = False, layer: str | None = None, only: str | None = None, seed: int = 0,
        write: bool = True, verbose: bool = True, jobs: int = 1,
        cache: bool = True) -> tuple[list[Result], dict]:
    from . import bindings  # noqa: F401  (registers all bindings and experiments)
    t0 = time.time()
    targets, problems = load_targets(include_drafts=drafts)
    if layer:
        targets = [t for t in targets if t.layer == layer]
    if only:
        targets = [t for t in targets if t.id.startswith(tuple(only.split(",")))]
    cache_dir = str(CACHE_DIR) if cache else None
    code_version()                                    # hash the sources now, before any long run
    if cache:
        _prune_cache()
    timings: dict[str, float] = {}
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        cache_dir = cache_dir or str(CACHE_DIR)          # workers share results through the disk cache
        with ProcessPoolExecutor(max_workers=jobs, initializer=_worker_init,
                                 initargs=(seed, cache_dir, code_version())) as ex:
            pairs = list(ex.map(_worker_score, targets))
        results = [r for r, _ in pairs]
        for _, tm in pairs:
            timings.update(tm)
    else:
        ctx = Ctx(seed=seed, cache_dir=cache_dir)
        results = [score_target(t, ctx) for t in targets]
        timings = ctx.timings
    if verbose:
        for r in results:
            if r.status in ("fail", "error"):
                print(f"  {r.status.upper():5s} {r.id}: measured {[_fmt(m) for m in r.measured][:4]} "
                      f"expected {[e[3] for e in r.expected][:4]} {r.message[:80]}")
    summary = summarise(results)
    meta = {"time": dt.datetime.now().isoformat(timespec="seconds"), "sha": _git_sha(), "seed": seed,
            "drafts": drafts, "wall_s": time.time() - t0, "timings": timings,
            "filter": {"layer": layer, "only": only}}
    if write and not layer and not only:
        write_report(results, summary, problems, meta)
    if verbose:
        a = summary["all"]
        print(f"{a['pass']}/{a['n']} pass ({a['bound']} bound, {a['pass_same_source']} same-source); weighted pass "
              f"{100 * a['weighted_pass']:.1f}%; weighted err {a['weighted_err']:.3f}; "
              f"{len(problems)} file problems; {meta['wall_s']:.0f} s")
    return results, summary


def main() -> None:
    background_self()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drafts", action="store_true", help="include validation/targets_draft")
    ap.add_argument("--layer")
    ap.add_argument("--only", help="target id prefix (several: comma-separated)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--jobs", "-j", type=int, default=DEFAULT_JOBS,
                    help="parallel worker processes (default: cores - 2)")
    ap.add_argument("--no-cache", action="store_true", help="do not reuse cached experiment results")
    a = ap.parse_args()
    run(drafts=a.drafts, layer=a.layer, only=a.only, seed=a.seed, write=not a.no_write, jobs=a.jobs,
        cache=not a.no_cache)


if __name__ == "__main__":
    main()
