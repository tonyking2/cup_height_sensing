"""Provenance, run-directory and seeding helpers."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from . import PROJECT_ROOT, __version__

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_everything(seed: int = 0) -> None:
    """Seed python, numpy and (if available) torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def make_run_dir(name: str, date: str | None = None) -> Path:
    """Create and return ``experiments/<date>_<name>/``."""
    date = date or _dt.date.today().strftime("%Y%m%d")
    d = EXPERIMENTS_DIR / f"{date}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def write_json(path: str | Path, obj: Any) -> None:
    """Write ``obj`` as indented JSON (numpy-aware)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def provenance(input_files: list[str | Path] | None = None, **extra: Any) -> dict:
    """Git-free provenance record: code version, timestamp and input SHA-256s."""
    rec = {
        "cupheight_version": __version__,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "inputs": {str(Path(p).name): file_sha256(p) for p in (input_files or [])},
    }
    rec.update(extra)
    return rec
