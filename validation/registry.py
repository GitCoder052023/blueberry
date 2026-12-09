"""Registries that connect literature targets to simulator experiments.

* An *experiment* is a deterministic protocol run on the simulated world
  (e.g. "reference patient at rest", "lose 20% of blood volume over 10 min").
  Experiments are memoised per scorecard run, so many targets can share one.
* A *binding* says how to read a target's quantity out of an experiment. Bindings
  are written by the model builder; the targets themselves (numbers, bands,
  citations) are written and verified separately and are never edited to pass.

Binding return values
---------------------
steady_state / relationship / population / invariant  -> float
response                                              -> list[float] aligned with
                                                         target.observations
qualitative (or rule-only)                            -> (bool passed, str measured)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

EXPERIMENTS: dict[str, Callable[..., Any]] = {}
BINDINGS: dict[str, "Binding"] = {}


@dataclass
class Binding:
    fn: Callable[["Ctx", Any], Any]
    note: str = ""


def experiment(name: str):
    def deco(fn):
        if name in EXPERIMENTS:
            raise ValueError(f"duplicate experiment {name}")
        EXPERIMENTS[name] = fn
        return fn
    return deco


def bind(*ids: str, note: str = ""):
    def deco(fn):
        for i in ids:
            if i in BINDINGS:
                raise ValueError(f"duplicate binding {i}")
            BINDINGS[i] = Binding(fn, note)
        return fn
    return deco


def bind_values(table: dict[str, tuple[str, str]], note: str = "") -> None:
    """Bind many scalar targets at once: {target_id: (experiment_name, observable_key)}."""
    for tid, (exp, key) in table.items():
        def fn(ctx, t, _exp=exp, _key=key):
            return ctx.get(_exp)[_key]
        if tid in BINDINGS:
            raise ValueError(f"duplicate binding {tid}")
        BINDINGS[tid] = Binding(fn, note or f"{exp}:{key}")


class Ctx:
    """Per-run context: seed and experiment cache."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self._cache: dict[tuple, Any] = {}
        self.timings: dict[str, float] = {}

    def get(self, name: str, **kw: Any) -> Any:
        key = (name, tuple(sorted(kw.items())))
        if key not in self._cache:
            import time
            t0 = time.time()
            self._cache[key] = EXPERIMENTS[name](self, **kw)
            self.timings[name + (str(kw) if kw else "")] = time.time() - t0
        return self._cache[key]
