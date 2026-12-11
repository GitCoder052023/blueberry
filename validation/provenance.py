"""Provenance rules for model parameters (CLAUDE.md rule 5).

Every number cites a key in validation/sources.yaml, or says `calibrated: <what it was tuned against>`, or is
`structural` (a modelling choice, not a measured quantity). `pending:<what>` marks a value still awaiting a
source; it may exist in the working tree but never in a commit (the layer tests fail on it).

    uv run python -m validation.provenance        # list every parameter that breaks the rule
"""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import yaml

_SOURCES = Path(__file__).resolve().parent / "sources.yaml"

# module -> parameter tables (dicts of name -> (value, provenance, note)) or single provenance strings
TABLES = {
    "physio.params": ["DEFAULTS"],
    "physio.fluid_renal": ["PARAMS"],
    "physio.ecg": ["ECG_DEFAULTS", "DOWER_PROVENANCE"],
    "physio.labs": ["LAB_DEFAULTS"],
    "physio.bedside": ["BEDSIDE_DEFAULTS"],
    "physio.phenotypes": ["PHENOTYPES"],
}


def source_keys() -> set[str]:
    with open(_SOURCES) as f:
        return set(yaml.safe_load(f))


def problems(entries: dict[str, str]) -> list[str]:
    """Rule violations among {parameter name: provenance string}."""
    keys = source_keys()
    out = []
    for name, prov in entries.items():
        head, _, rest = (prov or "").partition(":")
        if head == "structural":
            continue
        if head == "calibrated":
            if len(rest.strip()) < 10:
                out.append(f"{name}: say what it was calibrated to")
            continue
        if head not in keys:
            out.append(f"{name}: provenance {prov!r} is not a key in validation/sources.yaml")
    return out


def entries_of(module: str) -> dict[str, str]:
    m = importlib.import_module(module)
    out: dict[str, str] = {}
    for attr in TABLES[module]:
        obj = getattr(m, attr)
        if isinstance(obj, str):
            out[f"{attr}"] = obj
        else:
            for k, v in obj.items():
                if isinstance(v, dict):          # nested table, e.g. phenotype -> {parameter: entry}
                    out.update({f"{k}.{kk}": vv[1] for kk, vv in v.items()})
                else:
                    out[k] = v[1]
    return out


def main() -> None:
    total = 0
    for module in TABLES:
        if importlib.util.find_spec(module) is None:
            print(f"{module}: not present")
            continue
        ps = problems(entries_of(module))
        total += len(ps)
        print(f"{module}: {len(ps)} problem(s)")
        for p in ps:
            print(f"  {p}")
    print(f"total {total}")


if __name__ == "__main__":
    main()
