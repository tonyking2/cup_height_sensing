"""Loader for VL53L8CH CNH ZMQ-V2 HDF5 recordings.

Arrays are decoded by name. CNH histogram/ambient values are decoded as
``raw * 2**-scaler`` and keep their small negative values (CNH is already
ambient-subtracted; do not subtract ambient again).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from . import DATA_DIR, MANIFEST_PATH, RECORDINGS_DIR
from .utils import file_sha256

INTERIM_DIR = DATA_DIR / "interim"
VALID_STATUS = (5, 9)
_CACHE_VERSION = 1


def decode_cnh(raw: np.ndarray, scaler: np.ndarray) -> np.ndarray:
    """Decode CNH integer/scaler pairs: ``raw * 2**(-scaler)`` as float64."""
    return np.ldexp(np.asarray(raw, dtype=np.float64), -np.asarray(scaler, dtype=np.int32))


@dataclass
class CnhGeometry:
    """CNH bin configuration taken from CONFIG."""

    start_bin: int
    num_bins: int
    subsample: int
    bin_width_mm: float
    pulse_width_bins: int
    min_distance_mm: float
    max_distance_mm: float

    @classmethod
    def from_config(cls, config: dict) -> "CnhGeometry":
        c = config["cnh"]
        return cls(
            start_bin=int(c["start_bin"]),
            num_bins=int(c["num_bins"]),
            subsample=int(c["subsample"]),
            bin_width_mm=float(c["bin_width_mm"]),
            pulse_width_bins=int(c["pulse_width_bins"]),
            min_distance_mm=float(c["min_distance_mm"]),
            max_distance_mm=float(c["max_distance_mm"]),
        )

    @property
    def mm_per_bin(self) -> float:
        return self.bin_width_mm * self.subsample


@dataclass
class Recording:
    """One decoded recording. Spatial axes are ``[row, col]`` in native ST zone order."""

    name: str
    hist: np.ndarray  # (N,R,C,B) decoded CNH
    ambient: np.ndarray  # (N,R,C) decoded CNH ambient
    distance: np.ndarray  # (N,R,C,T) mm
    status: np.ndarray  # (N,R,C,T)
    nb_targets: np.ndarray  # (N,R,C)
    signal: np.ndarray  # (N,R,C,T) kcps/spad
    sigma: np.ndarray  # (N,R,C,T) mm
    reflectance: np.ndarray  # (N,R,C,T) %
    ambient_per_spad: np.ndarray  # (N,R,C) kcps/spad
    t: np.ndarray  # (N,) s since first frame (publisher monotonic clock)
    sequence: np.ndarray  # (N,)
    stream_count: np.ndarray  # (N,)
    temp_c: np.ndarray  # (N,)
    config: dict
    sha256: str
    meta: dict = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return self.hist.shape[0]

    @property
    def shape(self) -> tuple[int, int]:
        return self.hist.shape[1], self.hist.shape[2]

    @property
    def valid(self) -> np.ndarray:
        """(N,R,C,T) standard-ranging validity: status in {5,9} and target index < nb_targets."""
        T = self.status.shape[-1]
        idx = np.arange(T).reshape(1, 1, 1, T)
        return np.isin(self.status, VALID_STATUS) & (idx < self.nb_targets[..., None])

    @property
    def cnh(self) -> CnhGeometry:
        return CnhGeometry.from_config(self.config)

    @property
    def label_height_mm(self) -> float:
        return float(self.meta.get("label_height_mm", np.nan))


_ARRAY_FIELDS = (
    "hist", "ambient", "distance", "status", "nb_targets", "signal", "sigma",
    "reflectance", "ambient_per_spad", "t", "sequence", "stream_count", "temp_c",
)


def read_config(h5: h5py.File) -> dict:
    """Return the (single) CONFIG JSON stored in the file; raises if several differ."""
    cfgs = []
    for key in sorted(h5["config"].keys()):
        raw = h5[f"config/{key}/metadata_json"][()]
        cfgs.append(json.loads(raw.decode() if isinstance(raw, bytes) else raw))
    if not cfgs:
        raise ValueError("no CONFIG group in recording")
    ref = {k: cfgs[0][k] for k in ("ranging", "cnh")}
    for c in cfgs[1:]:
        if {k: c[k] for k in ("ranging", "cnh")} != ref:
            raise ValueError("recording contains differing CONFIGs")
    return cfgs[0]


def _read_h5(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        d = f["frames/data"]
        ix = f["frames/index"]
        config = read_config(f)
        T = int(config["ranging"]["targets_per_zone"])

        def tgt(name: str) -> np.ndarray:
            a = d[name][:]
            return a if a.ndim == 4 else a[..., None]

        mono = ix["monotonic_ns"][:].astype(np.int64)
        out = dict(
            hist=decode_cnh(d["histogram_raw"][:], d["histogram_scaler"][:]),
            ambient=decode_cnh(d["ambient_raw"][:], d["ambient_scaler"][:]),
            distance=tgt("distance_mm_all").astype(np.float64),
            status=tgt("target_status_all"),
            nb_targets=d["nb_targets"][:],
            signal=tgt("signal_per_spad").astype(np.float64),
            sigma=tgt("range_sigma_mm").astype(np.float64),
            reflectance=tgt("reflectance").astype(np.float64),
            ambient_per_spad=d["ambient_per_spad"][:].astype(np.float64),
            t=(mono - mono[0]) * 1e-9,
            sequence=ix["sequence"][:].astype(np.int64),
            stream_count=ix["stream_count"][:].astype(np.int64),
            temp_c=ix["silicon_temp_degc"][:].astype(np.float64),
        )
        if out["distance"].shape[-1] != T:
            raise ValueError("targets_per_zone mismatch between CONFIG and arrays")
    return out | {"config": config}


def load_manifest(in_scope_only: bool = True, vessels: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Load ``data/manifest.csv`` (optionally only in-scope rows and/or given vessel types)."""
    m = pd.read_csv(MANIFEST_PATH)
    if in_scope_only:
        m = m[m["in_scope"] == 1]
    if vessels is not None:
        m = m[m["vessel"].isin(vessels)]
    return m.reset_index(drop=True)


def load_recording(name: str, use_cache: bool = True) -> Recording:
    """Load a recording by file name (e.g. ``paper_static_00.h5``), caching decoded arrays in ``data/interim``."""
    path = RECORDINGS_DIR / name
    sha = file_sha256(path)
    cache = INTERIM_DIR / f"{Path(name).stem}.npz"
    arrays: dict | None = None
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["sha256"]) == sha and int(z["cache_version"]) == _CACHE_VERSION:
            arrays = {k: z[k] for k in _ARRAY_FIELDS}
            arrays["config"] = json.loads(str(z["config_json"]))
    if arrays is None:
        arrays = _read_h5(path)
        if use_cache:
            INTERIM_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache,
                sha256=sha,
                cache_version=_CACHE_VERSION,
                config_json=json.dumps(arrays["config"]),
                **{k: arrays[k] for k in _ARRAY_FIELDS},
            )
    man = load_manifest(in_scope_only=False)
    row = man[man["file"] == name]
    meta = row.iloc[0].to_dict() if len(row) else {}
    return Recording(name=Path(name).stem, sha256=sha, meta=meta, **arrays)


def load_recording_file(path: str | Path) -> Recording:
    """Load an arbitrary ``.h5`` recording by path (no ``data/interim`` caching).

    ``meta`` is filled from the manifest when the file name matches a manifest entry.
    """
    path = Path(path)
    arrays = _read_h5(path)
    man = load_manifest(in_scope_only=False) if MANIFEST_PATH.exists() else pd.DataFrame(columns=["file"])
    row = man[man["file"] == path.name]
    meta = row.iloc[0].to_dict() if len(row) else {}
    return Recording(name=path.stem, sha256=file_sha256(path), meta=meta, **arrays)


STUDY1_VESSELS = ("none", "paper")


def load_all(in_scope_only: bool = True, vessels: tuple[str, ...] | None = None) -> dict[str, Recording]:
    """Load manifest recordings keyed by stem name. ``vessels`` e.g. ("none", "paper", "glass")."""
    return {Path(f).stem: load_recording(f) for f in load_manifest(in_scope_only, vessels)["file"]}
