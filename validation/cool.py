"""Keep long runs cool on a fanless laptop.

Calibration fits and full scorecards put their own process and every worker process on the efficiency
cores (macOS background QoS, the same as `taskpolicy -b`) and default to DEFAULT_JOBS workers, so the
performance cores stay free and the machine stays cool. Runs take longer. Set BLUEBERRY_FULL_SPEED=1 to
opt out (only with the user's agreement: the development machine is a fanless MacBook Air).
"""
from __future__ import annotations

import os
import subprocess
import sys

DEFAULT_JOBS = 4


def background_self() -> None:
    """Move the calling process to background QoS (efficiency cores). No-op off macOS or when opted out."""
    if sys.platform != "darwin" or os.environ.get("BLUEBERRY_FULL_SPEED") == "1":
        return
    try:
        subprocess.run(["taskpolicy", "-b", "-p", str(os.getpid())], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        pass
