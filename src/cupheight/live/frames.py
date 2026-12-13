"""Live frames, the rolling history buffer, conversion to :class:`~cupheight.io.Recording` and HDF5 export.

HDF5 files are written in the layout of ``vl53l8ch_zmq_v2_recorder`` (the format of ``recordings/``), so
tray captures and history snapshots open in the file viewer (``scripts/20_viewer.py``) and the library.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from ..io import Recording, decode_cnh
from .protocol import SCHEMA

RECORDER_NAME = "cupheight_live"
INDEX_FIELDS = ("config_id", "monotonic_ns", "realtime_ns", "receiver_realtime_ns", "sequence",
                "silicon_temp_degc", "stream_count")
_INDEX_DTYPES = {"config_id": np.uint64, "monotonic_ns": np.uint64, "realtime_ns": np.uint64,
                 "receiver_realtime_ns": np.uint64, "sequence": np.uint64, "silicon_temp_degc": np.int8,
                 "stream_count": np.uint8}


@dataclass
class LiveConfig:
    """One CONFIG (JSON metadata + binary calibration blobs)."""

    meta: dict
    blobs: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def key(self) -> tuple[int, int]:
        return int(self.meta.get("session_start_realtime_ns", 0)), int(self.meta["config_id"])

    @classmethod
    def from_message(cls, msg: dict) -> "LiveConfig":
        return cls(meta=msg["metadata"], blobs={k: np.array(v, copy=True) for k, v in msg["arrays"].items()})


@dataclass
class LiveFrame:
    """One received FRAME with private copies of its arrays."""

    meta: dict
    arrays: dict[str, np.ndarray]
    config: LiveConfig
    receiver_realtime_ns: int
    received_perf: float  # time.perf_counter() at receipt (latency measurements)
    index: int = -1  # running index assigned by the consumer (engine/history)

    @property
    def sequence(self) -> int:
        return int(self.meta["sequence"])

    @property
    def monotonic_ns(self) -> int:
        return int(self.meta.get("monotonic_ns", 0))

    @classmethod
    def from_message(cls, msg: dict, config: LiveConfig) -> "LiveFrame":
        return cls(meta=msg["metadata"], arrays={k: np.array(v, copy=True) for k, v in msg["arrays"].items()},
                   config=config, receiver_realtime_ns=time.time_ns(), received_perf=time.perf_counter())


def frame_rate_hz(config_meta: dict, default: float = 15.0) -> float:
    """Ranging rate from CONFIG (readback if valid, else the configured value)."""
    r = config_meta.get("ranging", {})
    x256 = r.get("readback_ranging_frequency_x256", -1)
    if isinstance(x256, (int, float)) and x256 > 0 and not (int(r.get("getter_error_mask", 0)) & 0x8):
        return float(x256) / 256.0
    for k in ("readback_ranging_frequency_hz", "configured_ranging_hz"):
        v = r.get(k, -1)
        if isinstance(v, (int, float)) and v > 0:
            return float(v)
    return default


def recording_from_frames(frames: list[LiveFrame], name: str = "live", t0_ns: int | None = None,
                          meta: dict | None = None) -> Recording:
    """Stack frames into a :class:`Recording`, decoded exactly like :func:`cupheight.io._read_h5`.

    ``t`` is seconds since ``t0_ns`` (publisher ``monotonic_ns``; default: the first frame's).
    """
    if not frames:
        raise ValueError("no frames")
    cfg = frames[0].config.meta

    def st(n):
        return np.stack([f.arrays[n] for f in frames])

    def tgt(n):
        a = st(n)
        return a if a.ndim == 4 else a[..., None]

    mono = np.array([f.monotonic_ns for f in frames], dtype=np.int64)
    t0 = int(mono[0]) if t0_ns is None else int(t0_ns)
    hraw, hsc = st("histogram_raw"), st("histogram_scaler")
    h = hashlib.sha256()
    for a in (hraw, hsc, mono):
        h.update(np.ascontiguousarray(a).tobytes())
    return Recording(
        name=name,
        hist=decode_cnh(hraw, hsc),
        ambient=decode_cnh(st("ambient_raw"), st("ambient_scaler")),
        distance=tgt("distance_mm_all").astype(np.float64),
        status=tgt("target_status_all"),
        nb_targets=st("nb_targets"),
        signal=tgt("signal_per_spad").astype(np.float64),
        sigma=tgt("range_sigma_mm").astype(np.float64),
        reflectance=tgt("reflectance").astype(np.float64),
        ambient_per_spad=st("ambient_per_spad").astype(np.float64),
        t=(mono - t0) * 1e-9,
        sequence=np.array([f.sequence for f in frames], dtype=np.int64),
        stream_count=np.array([int(f.meta.get("stream_count", 0)) for f in frames], dtype=np.int64),
        temp_c=np.array([float(f.meta.get("silicon_temp_degc", np.nan)) for f in frames], dtype=np.float64),
        config=cfg,
        sha256=h.hexdigest(),
        meta=dict(meta or {}),
    )


class FrameBuffer:
    """Rolling history of the last ``history_s`` seconds (publisher monotonic clock)."""

    def __init__(self, history_s: float = 60.0):
        self.history_s = float(history_s)
        self.frames: deque[LiveFrame] = deque()
        self.next_index = 0

    def append(self, f: LiveFrame) -> list[LiveFrame]:
        """Add a frame (assigns ``f.index``); returns the frames that fell out of the window."""
        f.index = self.next_index
        self.next_index += 1
        self.frames.append(f)
        dropped = []
        while len(self.frames) > 1 and (f.monotonic_ns - self.frames[0].monotonic_ns) * 1e-9 > self.history_s:
            dropped.append(self.frames.popleft())
        return dropped

    def clear(self) -> None:
        self.frames.clear()

    def __len__(self) -> int:
        return len(self.frames)

    def list(self) -> list[LiveFrame]:
        return list(self.frames)


def write_recorder_h5(path: str | Path, frames: list[LiveFrame], attrs: dict | None = None,
                      session_info: dict | None = None) -> Path:
    """Write frames (one CONFIG session) in the ``vl53l8ch_zmq_v2_recorder`` HDF5 layout."""
    if not frames:
        raise ValueError("no frames to write")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfgs: dict[tuple, LiveConfig] = {}
    for f in frames:
        cfgs.setdefault(f.config.key, f.config)
    seqs = [f.sequence for f in frames]
    gaps = sum(1 for a, b in zip(seqs[:-1], seqs[1:]) if b != a + 1)
    stats = {"frames_written": len(frames), "first_sequence": seqs[0], "last_sequence": seqs[-1],
             "sequence_gap_events": gaps,
             "sequence_frames_missing": int(sum(max(b - a - 1, 0) for a, b in zip(seqs[:-1], seqs[1:]))),
             "configs_written": len(cfgs)}
    str_dt = h5py.string_dtype("utf-8")
    tmp = path.with_suffix(path.suffix + ".part")
    with h5py.File(tmp, "w") as h5:
        h5.attrs["protocol_schema"] = SCHEMA
        h5.attrs["recorder"] = RECORDER_NAME
        h5.attrs["recorder_format_version"] = 1
        h5.attrs["storage_format"] = "hdf5"
        h5.attrs["session_info_json"] = json.dumps(session_info or {}, default=str)
        h5.attrs["stats_json"] = json.dumps(stats)
        for k, v in (attrs or {}).items():
            h5.attrs[k] = v if isinstance(v, (int, float, str, bool, np.number)) else json.dumps(v, default=str)
        for i, (key, c) in enumerate(cfgs.items()):
            g = h5.create_group(f"config/{i:04d}_id_{key[1]}_start_{key[0]}")
            txt = json.dumps(c.meta)
            g.create_dataset("metadata_json", data=txt, dtype=str_dt)
            g.attrs["config_id"] = key[1]
            g.attrs["publisher_session_start_realtime_ns"] = key[0]
            g.attrs["sha256"] = hashlib.sha256(txt.encode()).hexdigest()
            for n, a in c.blobs.items():
                g.create_dataset(f"binary/{n}", data=a)
        names = [n for n in frames[0].arrays if all(n in f.arrays and f.arrays[n].shape == frames[0].arrays[n].shape
                                                    for f in frames)]
        for n in names:
            a = np.stack([f.arrays[n] for f in frames])
            ds = h5.create_dataset(f"frames/data/{n}", data=a)
            ds.attrs["frame_shape"] = np.array(a.shape[1:])
            ds.attrs["wire_dtype"] = frames[0].arrays[n].dtype.str
        idx = {"config_id": [int(f.meta.get("config_id", 0)) for f in frames],
               "monotonic_ns": [f.monotonic_ns for f in frames],
               "realtime_ns": [int(f.meta.get("realtime_ns", 0)) for f in frames],
               "receiver_realtime_ns": [f.receiver_realtime_ns for f in frames],
               "sequence": seqs,
               "silicon_temp_degc": [int(f.meta.get("silicon_temp_degc", 0)) for f in frames],
               "stream_count": [int(f.meta.get("stream_count", 0)) & 0xFF for f in frames]}
        for k in INDEX_FIELDS:
            h5.create_dataset(f"frames/index/{k}", data=np.array(idx[k], dtype=_INDEX_DTYPES[k]))
        h5.create_dataset("frames/metadata_json", data=[json.dumps(f.meta) for f in frames], dtype=str_dt)
    tmp.replace(path)
    return path


def frames_from_recorder_h5(path: str | Path) -> list[LiveFrame]:
    """Read a recorder-format file back into :class:`LiveFrame` objects (tests and the fake publisher)."""
    out = []
    with h5py.File(path, "r") as h5:
        cfgs = {}
        for k in sorted(h5["config"].keys()):
            g = h5[f"config/{k}"]
            raw = g["metadata_json"][()]
            meta = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
            blobs = {n: g[f"binary/{n}"][()] for n in g["binary"].keys()} if "binary" in g else {}
            cfgs[int(meta["config_id"])] = LiveConfig(meta=meta, blobs=blobs)
        data = {n: h5[f"frames/data/{n}"][()] for n in h5["frames/data"].keys()}
        metas = h5["frames/metadata_json"][()]
        rr = h5["frames/index/receiver_realtime_ns"][()]
        for i, m in enumerate(metas):
            meta = json.loads(m.decode() if isinstance(m, bytes) else m)
            out.append(LiveFrame(meta=meta, arrays={n: a[i] for n, a in data.items()},
                                 config=cfgs[int(meta["config_id"])], receiver_realtime_ns=int(rr[i]),
                                 received_perf=0.0))
    return out
