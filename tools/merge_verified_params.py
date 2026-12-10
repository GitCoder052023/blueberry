"""Merge a verified parameter draft (drugs or other parameter groups) into validation/params/.

    uv run python tools/merge_verified_params.py <name>      # e.g. drugs_renal

Reads  validation/params_draft/<name>.yaml             (author agent's draft: {drugs|groups: {key: {params: [...]}}})
       validation/params_draft/<name>.verify*.yaml     (independent verifiers' verdicts; one or more files,
                                                        each a list of {drug|group, name, verdict, finding, fixes})
Writes validation/params/<name>.yaml

Rules (mechanical; the builder does not re-judge the verifier):
  ok     -> kept as is
  fix    -> verifier's corrections applied (dotted paths relative to the param entry), then kept
  reject -> dropped (listed in the summary)
  missing verdict -> dropped (unverified parameters never reach the simulator)
Each kept parameter gets a `verification` block (verdict, finding, checked_url, date).
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tools.merge_verified import set_path  # noqa: E402

REQUIRED = ("name", "source")
LISTS = ("params", "pd")         # verified lists; anything else (e.g. `unsourced` gap notes) is copied as is


def check_param(p: dict) -> list[str]:
    errs = [f"missing {k}" for k in REQUIRED if p.get(k) in (None, "")]
    if p.get("value") in (None, "") and p.get("values") in (None, ""):
        errs.append("missing value/values")
    src = p.get("source") or {}
    if not (src.get("url") or src.get("pmid")):
        errs.append("source has neither url nor pmid")
    return errs


def main(name: str) -> None:
    draft_p = os.path.join(ROOT, "validation", "params_draft", f"{name}.yaml")
    ver_ps = sorted(glob.glob(os.path.join(ROOT, "validation", "params_draft", f"{name}.verify*.yaml")))
    out_dir = os.path.join(ROOT, "validation", "params")
    os.makedirs(out_dir, exist_ok=True)
    out_p = os.path.join(out_dir, f"{name}.yaml")
    raw = yaml.safe_load(open(draft_p))
    top = "drugs" if "drugs" in raw else "groups"
    draft = raw[top]
    verdicts: dict[tuple[str, str], dict] = {}
    dup = []
    for vp in ver_ps:
        for v in yaml.safe_load(open(vp)) or []:
            key = (v.get("drug") or v.get("group"), v.get("name"))
            if key in verdicts:
                dup.append(key)
            verdicts[key] = v
    today = dt.date.today().isoformat()
    out: dict[str, dict] = {}
    kept = dropped = 0
    report: list[str] = []
    for drug, d in draft.items():
        merged: dict[str, list] = {}
        seen: dict[str, int] = {}
        for lst, p in [(k, p) for k in LISTS for p in (d.get(k) or [])]:
            params = merged.setdefault(lst, [])
            pname = p.get("name")
            seen[pname] = seen.get(pname, 0) + 1
            if seen[pname] > 1:
                dropped += 1
                report.append(f"  dropped {drug}.{pname}: duplicate name in draft (verdict ambiguous)")
                continue
            v = verdicts.get((drug, pname))
            if v is None:
                dropped += 1
                report.append(f"  dropped {drug}.{pname}: no verdict")
                continue
            verdict = v.get("verdict")
            if verdict == "reject":
                dropped += 1
                report.append(f"  dropped {drug}.{pname}: rejected: {str(v.get('finding', ''))[:90]}")
                continue
            if verdict == "fix":
                for path, val in (v.get("fixes") or {}).items():
                    set_path(p, path, val)
            elif verdict != "ok":
                dropped += 1
                report.append(f"  dropped {drug}.{pname}: unknown verdict {verdict!r}")
                continue
            errs = check_param(p)
            if errs:
                dropped += 1
                report.append(f"  dropped {drug}.{pname}: schema after fixes: {'; '.join(errs)}")
                continue
            p["verification"] = {"verdict": verdict, "finding": v.get("finding", ""),
                                 "checked_url": v.get("checked_url", ""), "date": today,
                                 "by": "independent verifier agent"}
            params.append(p)
            kept += 1
        rest = {k: val for k, val in d.items() if k not in LISTS}
        out[drug] = {**{k: merged.get(k, []) for k in LISTS}, **rest}
    orphan = [k for k in verdicts if k[0] not in draft or
              k[1] not in {p.get("name") for lst in LISTS for p in draft[k[0]].get(lst) or []}]
    with open(out_p, "w") as f:
        f.write(f"# Verified parameters merged from params_draft/{name}.yaml on {today}.\n"
                f"# Do not edit numbers here to make the simulator pass (see CLAUDE.md rule 5).\n")
        yaml.safe_dump({top: out}, f, sort_keys=False, allow_unicode=True, width=110)
    print(f"{name}: kept {kept}, dropped {dropped} -> {os.path.relpath(out_p, ROOT)}")
    for line in report:
        print(line)
    for k in dup:
        print(f"  warning: duplicate verdict for {k}")
    for k in orphan:
        print(f"  warning: verdict for unknown parameter {k}")


if __name__ == "__main__":
    main(sys.argv[1])
