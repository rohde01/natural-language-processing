"""Reproducibility bookkeeping: seeds and a record of the software environment.

The project description asks for hardware, software versions, random seeds, training
time and the number of training examples for every learned model. Recording this from
the start costs nothing; retrofitting it in October does. Every script that produces a
result writes :func:`environment_info` next to the numbers.
"""

from __future__ import annotations

import hashlib
import platform
import random
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np

PACKAGES = (
    "torch",
    "transformers",
    "tokenizers",
    "datasets",
    "evaluate",
    "accelerate",
    "scikit-learn",
    "pandas",
    "numpy",
)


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


def _gpu() -> dict[str, object] | None:
    """The CUDA device, its memory and the CUDA/cuDNN versions, if there is one."""
    try:
        import torch
    except ImportError:  # pragma: no cover
        return None
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    return {
        "name": props.name,
        "memory_gib": round(props.total_memory / 2**30, 1),
        "count": torch.cuda.device_count(),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }


def package_digest() -> str:
    """SHA-256 of the ``nlpproj`` source files as imported, in name order.

    Identifies the code a run used where there is no git checkout, e.g. a Colab runtime
    with the package installed from a wheel. :func:`source_digest` computes the same
    over a commit's files, to check which commit that was.
    """
    root = Path(__file__).resolve().parent
    return source_digest({path.name: path.read_bytes() for path in root.glob("*.py")})


def source_digest(files: dict[str, bytes]) -> str:
    """SHA-256 over ``{file name: contents}``, in name order (see :func:`package_digest`)."""
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode() + b"\0" + files[name] + b"\0")
    return digest.hexdigest()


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
        "gpu": _gpu(),
        "package_sha256": package_digest(),
        "versions": versions,
    }
