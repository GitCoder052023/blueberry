"""Merge a verified draft target file into validation/targets/.

    uv run python tools/merge_verified.py <name>      # e.g. pharmacology_2

Reads  validation/targets_draft/<name>.yaml         (author agent's draft)
       validation/targets_draft/<name>.verify.yaml  (independent verifier's verdicts)
Writes validation/targets/<name>.yaml

Rules (mechanical; the builder does not re-judge the verifier):
  ok     -> kept as is
  fix    -> verifier's field corrections applied (dotted paths, e.g. expected.band,
            source.citation, observations.0.band), then kept
  reject -> dropped (listed in the summary)
  missing verdict -> dropped (unverified targets never enter the scorecard)
Each kept target gets a `verification` block (verdict, finding, date).
"""
from __future__ import annotations

import datetime as dt
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from validation.loader import check_target  # noqa: E402


def set_path(d: dict, path: str, value) -> None:
    """Set a dotted path; a null value deletes the key from a mapping (a verifier removing a field)."""
    parts = path.split(".")
    cur = d
    for k in parts[:-1]:
        if isinstance(cur, list):
            cur = cur[int(k)]
        else:
            cur = cur.setdefault(k, {})
    last = parts[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    elif value is None:
        cur.pop(last, None)
    else:
        cur[last] = value


def main(name: str) -> None:
    draft_p = os.path.join(ROOT, "validation", "targets_draft", f"{name}.yaml")
    ver_p = os.path.join(ROOT, "validation", "targets_draft", f"{name}.verify.yaml")
    out_p = os.path.join(ROOT, "validation", "targets", f"{name}.yaml")
    draft = yaml.safe_load(open(draft_p))
    if isinstance(draft, dict) and "targets" in draft:
        draft = draft["targets"]
    verdicts = {v["id"]: v for v in yaml.safe_load(open(ver_p))}
    today = dt.date.today().isoformat()
    kept, dropped = [], []
    for t in draft:
        v = verdicts.get(t.get("id"))
        if v is None:
            dropped.append((t.get("id"), "no verdict"))
            continue
        verdict = v.get("verdict")
        if verdict == "reject":
            dropped.append((t["id"], "rejected: " + str(v.get("finding", ""))[:80]))
            continue
        if verdict == "fix":
            for path, val in (v.get("fixes") or {}).items():
                set_path(t, path, val)
        elif verdict != "ok":
            dropped.append((t["id"], f"unknown verdict {verdict!r}"))
            continue
        t["verification"] = {"verdict": verdict, "finding": v.get("finding", ""),
                             "checked_url": v.get("checked_url", ""), "date": today,
                             "by": "independent verifier agent"}
        errs = check_target(t)
        if errs:
            dropped.append((t["id"], "schema after fixes: " + "; ".join(errs)))
            continue
        kept.append(t)
    with open(out_p, "w") as f:
        f.write(f"# Verified targets merged from targets_draft/{name}.yaml on {today}.\n"
                f"# Do not edit numbers here to make the simulator pass (see CLAUDE.md rule 5).\n")
        yaml.safe_dump(kept, f, sort_keys=False, allow_unicode=True, width=110)
    print(f"{name}: kept {len(kept)}, dropped {len(dropped)} -> {os.path.relpath(out_p, ROOT)}")
    for i, why in dropped:
        print(f"  dropped {i}: {why}")


if __name__ == "__main__":
    main(sys.argv[1])
