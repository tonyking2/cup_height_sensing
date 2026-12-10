"""Data quality checks on raw HDF5 recordings."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pandas as pd

from . import RECORDINGS_DIR
from .io import Recording, read_config

_RAW_BLOCK_PARTS = ("histogram_raw", "histogram_scaler", "ambient_raw", "ambient_scaler")


def check_raw_block(path) -> dict:
    """Verify that the parsed CNH arrays equal their slices inside ``cnh_raw_block`` for every frame.

    The block layout (header, histogram ints, histogram scalers, ambient ints, ambient
    scalers) is located on frame 0 and then required to hold for every frame.
    """
    with h5py.File(path, "r") as f:
        d = f["frames/data"]
        blocks = d["cnh_raw_block"][:]
        parts = {k: d[k][:] for k in _RAW_BLOCK_PARTS}
    b0 = blocks[0].tobytes()
    offsets = {k: b0.find(parts[k][0].tobytes()) for k in _RAW_BLOCK_PARTS}
    if any(o < 0 for o in offsets.values()):
        return {"raw_block_ok": False, "raw_block_offsets": offsets}
    ok = True
    for i in range(blocks.shape[0]):
        bi = blocks[i].tobytes()
        for k, o in offsets.items():
            b = parts[k][i].tobytes()
            if bi[o : o + len(b)] != b:
                ok = False
    return {"raw_block_ok": ok, "raw_block_offsets": offsets}


def recording_qa(rec: Recording) -> dict:
    """Summary QA metrics for one decoded recording."""
    seq_d = np.diff(rec.sequence)
    sc_d = np.diff(rec.stream_count) % 256
    dt = np.diff(rec.t)
    valid = rec.valid[..., 0]
    h = rec.hist
    with h5py.File(RECORDINGS_DIR / f"{rec.name}.h5", "r") as f:
        stats = json.loads(f.attrs["stats_json"])
        mi = f["frames/data/motion_indicator"][:]
    out = {
        "recording": rec.name,
        "n_frames": rec.n_frames,
        "duration_s": float(rec.t[-1]),
        "fps": float((rec.n_frames - 1) / rec.t[-1]) if rec.t[-1] > 0 else np.nan,
        "dt_max_ms": float(dt.max() * 1e3),
        "seq_gaps": int((seq_d != 1).sum()),
        "recorder_frames_missing": int(stats.get("sequence_frames_missing", -1)),
        "stream_count_deltas": ",".join(str(v) for v in np.unique(sc_d)),
        "valid_frac": float(valid.mean()),
        "valid_frac_rows0_5": float(valid[:, :6].mean()),
        "temp_min_c": float(rec.temp_c.min()),
        "temp_max_c": float(rec.temp_c.max()),
        "hist_min": float(h.min()),
        "hist_max": float(h.max()),
        "hist_neg_frac": float((h < 0).mean()),
        "ambient_mean": float(rec.ambient.mean()),
        "motion_indicator_nonzero": int((mi != 0).sum()),
        "finite": bool(np.isfinite(h).all()),
    }
    out.update(check_raw_block(RECORDINGS_DIR / f"{rec.name}.h5"))
    out["raw_block_offsets"] = json.dumps(out["raw_block_offsets"])
    return out


def config_consistency(names: list[str]) -> pd.DataFrame:
    """Flatten the ``ranging`` and ``cnh`` CONFIG of each file and report fields that differ."""
    rows = []
    for n in names:
        with h5py.File(RECORDINGS_DIR / n, "r") as f:
            c = read_config(f)
        flat = {f"ranging.{k}": v for k, v in c["ranging"].items()}
        flat |= {f"cnh.{k}": (json.dumps(v) if isinstance(v, list) else v) for k, v in c["cnh"].items()}
        rows.append({"file": n, **flat})
    df = pd.DataFrame(rows).set_index("file")
    return df.loc[:, df.nunique() > 1]


def zone_masks(base: list[Recording], min_signal: float = 200.0, max_dist_mm: float = 600.0) -> dict:
    """Zone masks derived from empty-tray recordings.

    ``tray`` zones have a valid, near (< ``max_dist_mm``), adequately strong
    (median signal >= ``min_signal`` kcps/spad) return in the empty scene. ``far``
    zones look past the tray (median distance >= ``max_dist_mm``).
    """
    dist = np.median(np.concatenate([r.distance[..., 0] for r in base]), axis=0)
    sig = np.median(np.concatenate([r.signal[..., 0] for r in base]), axis=0)
    far = dist >= max_dist_mm
    tray = (~far) & (sig >= min_signal)
    return {"tray": tray, "far": far, "base_distance_mm": dist, "base_signal": sig}
