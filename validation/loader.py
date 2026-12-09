"""Load realism targets (YAML) and check them against the schema in targets/SCHEMA.md."""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field
from typing import Any

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
TARGET_DIR = os.path.join(ROOT, "targets")
DRAFT_DIR = os.path.join(ROOT, "targets_draft")

LAYERS = {
    "cardiovascular", "autonomic", "renal_fluid", "respiratory", "metabolism",
    "pharmacology", "rhythm_ecg", "coronary", "coagulation", "labs_measurement", "disease",
}
KINDS = {"steady_state", "response", "relationship", "population", "invariant", "qualitative"}
CONFIDENCE = {"high", "medium", "low"}
ID_RE = re.compile(r"^[a-z0-9_]+(\.[a-z0-9_\-]+)+$")


@dataclass
class Observation:
    variable: str
    t_min: float | None
    value: float | None
    band: tuple[float, float]
    units: str = ""


@dataclass
class Target:
    id: str
    layer: str
    kind: str
    description: str
    importance: int
    path: str
    raw: dict[str, Any] = field(repr=False)
    variable: str | None = None
    value: float | None = None
    band: tuple[float, float] | None = None
    units: str = ""
    observations: list[Observation] = field(default_factory=list)
    rule: str | None = None

    @property
    def citation(self) -> str:
        return str(self.raw.get("source", {}).get("citation", ""))

    @property
    def url(self) -> str:
        return str(self.raw.get("source", {}).get("url", ""))


def _num(x: Any) -> float | None:
    if x is None:
        return None
    if isinstance(x, bool):
        raise ValueError("boolean where a number was expected")
    return float(x)


def _band(b: Any) -> tuple[float, float]:
    if not isinstance(b, (list, tuple)) or len(b) != 2:
        raise ValueError(f"band must be [lo, hi], got {b!r}")
    lo, hi = float(b[0]), float(b[1])
    if lo > hi:
        raise ValueError(f"band lo > hi: {b!r}")
    return lo, hi


def check_target(d: dict[str, Any]) -> list[str]:
    """Return a list of schema problems (empty if the target is valid)."""
    p: list[str] = []
    if not isinstance(d, dict):
        return ["entry is not a mapping"]
    tid = d.get("id")
    if not isinstance(tid, str) or not ID_RE.match(tid):
        p.append(f"bad id {tid!r}")
    if d.get("layer") not in LAYERS:
        p.append(f"bad layer {d.get('layer')!r}")
    kind = d.get("kind")
    if kind not in KINDS:
        p.append(f"bad kind {kind!r}")
    if not d.get("description"):
        p.append("missing description")
    if d.get("importance") not in (1, 2, 3):
        p.append(f"importance must be 1..3, got {d.get('importance')!r}")
    src = d.get("source")
    if not isinstance(src, dict):
        p.append("missing source")
    else:
        for k in ("citation", "url", "evidence", "confidence"):
            if not src.get(k):
                p.append(f"source.{k} missing")
        url = str(src.get("url", ""))
        if url and not url.startswith(("http://", "https://")):
            p.append(f"source.url not a URL: {url!r}")
        if src.get("confidence") and src.get("confidence") not in CONFIDENCE:
            p.append(f"bad confidence {src.get('confidence')!r}")
        ev = str(src.get("evidence", ""))
        if len(ev.split()) > 40:
            p.append(f"evidence too long ({len(ev.split())} words; paraphrase <= 25)")
    if kind == "response":
        obs = d.get("observations")
        if not isinstance(obs, list) or not obs:
            p.append("response target needs observations")
        else:
            for i, o in enumerate(obs):
                if not isinstance(o, dict) or "variable" not in o:
                    p.append(f"observation {i} missing variable")
                    continue
                try:
                    _band(o.get("band"))
                except (ValueError, TypeError) as e:
                    p.append(f"observation {i}: {e}")
        if not isinstance(d.get("protocol"), dict):
            p.append("response target needs protocol")
    elif kind == "qualitative":
        if not d.get("rule"):
            p.append("qualitative target needs rule")
    elif kind in ("steady_state", "relationship", "population", "invariant"):
        if d.get("rule") and not d.get("expected"):
            pass  # rule-only invariant/relationship is allowed
        else:
            if not d.get("variable"):
                p.append("missing variable")
            exp = d.get("expected")
            if not isinstance(exp, dict):
                p.append("missing expected")
            else:
                try:
                    _band(exp.get("band"))
                except (ValueError, TypeError) as e:
                    p.append(f"expected: {e}")
                try:
                    _num(exp.get("value"))
                except (ValueError, TypeError) as e:
                    p.append(f"expected.value: {e}")
    return p


def _to_target(d: dict[str, Any], path: str) -> Target:
    t = Target(
        id=d["id"], layer=d["layer"], kind=d["kind"], description=str(d["description"]).strip(),
        importance=int(d["importance"]), path=path, raw=d, rule=d.get("rule"),
    )
    exp = d.get("expected")
    if isinstance(exp, dict) and exp.get("band") is not None:
        t.variable = d.get("variable")
        t.value = _num(exp.get("value"))
        t.band = _band(exp["band"])
        t.units = str(exp.get("units", ""))
    for o in d.get("observations") or []:
        t.observations.append(Observation(
            variable=o["variable"], t_min=_num(o.get("t_min")), value=_num(o.get("value")),
            band=_band(o["band"]), units=str(o.get("units", ""))))
    return t


def load_targets(include_drafts: bool = False, dirs: list[str] | None = None
                 ) -> tuple[list[Target], list[str]]:
    """Load every target file. Returns (targets, problems). Invalid entries are skipped
    and reported; duplicate ids are reported and only the first is kept."""
    if dirs is None:
        dirs = [TARGET_DIR] + ([DRAFT_DIR] if include_drafts else [])
    targets: list[Target] = []
    problems: list[str] = []
    seen: dict[str, str] = {}
    for dname in dirs:
        for path in sorted(glob.glob(os.path.join(dname, "*.yaml"))):
            rel = os.path.relpath(path, ROOT)
            try:
                with open(path) as f:
                    data = yaml.safe_load(f)
            except yaml.YAMLError as e:
                problems.append(f"{rel}: YAML error: {e}")
                continue
            if data is None:
                continue
            if isinstance(data, dict) and "targets" in data:
                data = data["targets"]
            if not isinstance(data, list):
                problems.append(f"{rel}: top level must be a list of targets")
                continue
            for i, d in enumerate(data):
                errs = check_target(d)
                tid = d.get("id", f"#{i}") if isinstance(d, dict) else f"#{i}"
                if errs:
                    problems.append(f"{rel}: {tid}: " + "; ".join(errs))
                    continue
                if tid in seen:
                    problems.append(f"{rel}: duplicate id {tid} (first in {seen[tid]})")
                    continue
                seen[tid] = rel
                targets.append(_to_target(d, rel))
    return targets, problems
