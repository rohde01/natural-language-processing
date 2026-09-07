"""Reproducibility bookkeeping: seeds and a record of the software environment.

The project description asks for hardware, software versions, random seeds, training
time and the number of training examples for every learned model. Recording this from
the start costs nothing; retrofitting it in October does. Every script that produces a
result writes :func:`environment_info` next to the numbers.
"""

from __future__ import annotations

import platform
import random
import subprocess
from datetime import UTC, datetime
from importlib import metadata

import numpy as np

PACKAGES = ("torch", "transformers", "datasets", "evaluate", "scikit-learn", "pandas", "numpy")


def _mac_chip() -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def pick_device() -> str:
    """``mps`` on Apple Silicon, ``cuda`` on Colab, otherwise ``cpu``. Never hardcoded."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (if importable) identically."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency, but stay safe
        return
    torch.manual_seed(seed)


def environment_info() -> dict[str, object]:
    """Snapshot of the machine and library versions for the reproducibility appendix."""
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "chip": _mac_chip(),
        "device": pick_device(),
        "versions": versions,
    }
