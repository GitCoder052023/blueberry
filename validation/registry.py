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

import hashlib
import os
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

EXPERIMENTS: dict[str, Callable[..., Any]] = {}
BINDINGS: dict[str, "Binding"] = {}


@dataclass
class Binding:
    fn: Callable[["Ctx", Any], Any]
    note: str = ""
    # True when the model parameter behind this quantity was taken from the target's own source: passing then
    # only shows the parameter is honoured, not independent realism. The scorecard counts these separately.
    same_source: bool = False


def experiment(name: str):
    def deco(fn):
        if name in EXPERIMENTS:
            raise ValueError(f"duplicate experiment {name}")
        EXPERIMENTS[name] = fn
        return fn
    return deco


def bind(*ids: str, note: str = "", same_source: bool = False):
    def deco(fn):
        for i in ids:
            if i in BINDINGS:
                raise ValueError(f"duplicate binding {i}")
            BINDINGS[i] = Binding(fn, note, same_source)
        return fn
    return deco


def bind_values(table: dict[str, tuple[str, str]], note: str = "", same_source: bool = False) -> None:
    """Bind many scalar targets at once: {target_id: (experiment_name, observable_key)}."""
    for tid, (exp, key) in table.items():
        def fn(ctx, t, _exp=exp, _key=key):
            return ctx.get(_exp)[_key]
        if tid in BINDINGS:
            raise ValueError(f"duplicate binding {tid}")
        BINDINGS[tid] = Binding(fn, note or f"{exp}:{key}", same_source)


_ROOT = Path(__file__).resolve().parents[1]
_CODE_VERSION: str | None = None


def code_version() -> str:
    """Hash of everything an experiment result depends on (simulator, protocols, verified parameter files)."""
    global _CODE_VERSION
    if _CODE_VERSION is None:
        h = hashlib.sha1()
        files = sorted([*(_ROOT / "physio").rglob("*.py"), *(_ROOT / "validation" / "experiments").rglob("*.py"),
                        *(_ROOT / "validation" / "params").rglob("*.yaml")])
        for p in files:
            h.update(p.relative_to(_ROOT).as_posix().encode())
            h.update(p.read_bytes())
        _CODE_VERSION = h.hexdigest()[:16]
    return _CODE_VERSION


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class Ctx:
    """Per-run context: seed and experiment cache.

    With `cache_dir`, results are also cached on disk keyed by (experiment, kwargs, seed, code
    version), so parallel scorecard workers share them (one computes, the others wait) and a
    re-run with unchanged simulator code (e.g. after editing a binding) re-simulates nothing.
    """

    def __init__(self, seed: int = 0, cache_dir: str | Path | None = None):
        self.seed = seed
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._cache: dict[tuple, Any] = {}
        self.timings: dict[str, float] = {}

    def get(self, name: str, **kw: Any) -> Any:
        key = (name, tuple(sorted(kw.items())))
        if key not in self._cache:
            t0 = time.time()
            self._cache[key] = self._compute(name, kw) if self.cache_dir else EXPERIMENTS[name](self, **kw)
            self.timings[name + (str(kw) if kw else "")] = time.time() - t0
        return self._cache[key]

    def _compute(self, name: str, kw: dict) -> Any:
        tag = hashlib.sha1(repr((name, sorted(kw.items()), self.seed, code_version())).encode()).hexdigest()
        d = self.cache_dir
        d.mkdir(parents=True, exist_ok=True)
        f, lock = d / f"{tag}.pkl", d / f"{tag}.lock"
        while True:
            if f.exists():
                with open(f, "rb") as fh:
                    return pickle.load(fh)
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    owner = int(lock.read_text() or "0")
                    if owner and not _pid_alive(owner):
                        lock.unlink(missing_ok=True)       # holder died: take over
                except (FileNotFoundError, ValueError):
                    pass
                time.sleep(0.25)
                continue
            try:
                os.write(fd, str(os.getpid()).encode())
                val = EXPERIMENTS[name](self, **kw)
                tmp = d / f"{tag}.{os.getpid()}.tmp"
                with open(tmp, "wb") as fh:
                    pickle.dump(val, fh)
                os.replace(tmp, f)
                return val
            finally:
                os.close(fd)
                lock.unlink(missing_ok=True)
