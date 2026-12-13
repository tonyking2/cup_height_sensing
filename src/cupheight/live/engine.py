"""Incremental Study 2 pipeline over a live frame history, and the live session state machine.

:class:`LiveEngine` processes frames as they arrive with :class:`~cupheight.viewer.pipeline.FrameProcessor`
in ``fit_mode="frame"`` (every frame fitted on its own, so a result never depends on how frames were
batched) and appends the causal temporal outputs computed from the trailing window. The output for
every frame equals ``run_pipeline`` over the same frames with the same references and settings.

:class:`LiveSession` wires a :class:`~cupheight.live.client.LiveClient` to an engine in a worker thread
and handles tray captures, reference changes, sensor-configuration changes and publisher restarts.
It is Qt-free; the GUI and the headless console mode both use it.
"""

from __future__ import annotations

import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..io import Recording
from ..viewer.pipeline import (FramePool, FrameProcessor, PipelineResult, References, ViewerSettings,
                               apply_temporal, shared_pool, summarize, temporal_span_s)
from .client import ClientEvent, LiveClient
from .frames import FrameBuffer, LiveFrame, frame_rate_hz, recording_from_frames
from .tray import TrayCapture, TrayReport, config_signature, signature_differences, study_differences, validate_tray

TEMPORAL_COLS = ("H_uq", "uq_iqr", "H_settled", "settled_present", "uq_present", "H_out")


def live_settings(base: ViewerSettings | None = None) -> ViewerSettings:
    """Viewer settings for live use: report defaults, per-frame FSB fits, no file references."""
    s = (base or ViewerSettings()).copy()
    s.fit_mode = "frame"
    s.reference_paths = []
    s.calib_path = None
    return s


class LiveEngine:
    """Rolling history + incremental per-frame processing (not thread-safe; guard with ``lock``)."""

    def __init__(self, settings: ViewerSettings | None = None, history_s: float = 60.0,
                 pool: FramePool | None = None):
        self.settings = live_settings(settings)
        self.buffer = FrameBuffer(history_s)
        self.pool = pool
        self.refs: References | None = None
        self.proc: FrameProcessor | None = None
        self.t0_ns: int | None = None
        self.lock = threading.RLock()
        self._clear_results()

    # ------------------------------------------------------------------ configuration
    def _clear_results(self) -> None:
        self._maps: dict[int, tuple] = {}  # index -> (chi2, changed, pre_energy, hz_map, fate)
        self._rows = pd.DataFrame()
        self._zf = pd.DataFrame()
        self.version = 0

    def set_reference(self, refs: References | None) -> None:
        with self.lock:
            self.refs = refs
            self.proc = FrameProcessor(refs, self.settings, self._pool()) if refs is not None else None
            self._clear_results()

    def set_settings(self, settings: ViewerSettings) -> None:
        with self.lock:
            self.settings = live_settings(settings)
            self.set_reference(self.refs)

    def _pool(self) -> FramePool:
        if self.pool is None:
            self.pool = shared_pool()
        return self.pool

    def clear(self) -> None:
        with self.lock:
            self.buffer.clear()
            self.t0_ns = None
            self._clear_results()

    @property
    def history_s(self) -> float:
        return self.buffer.history_s

    # ------------------------------------------------------------------ processing
    def add(self, frames: list[LiveFrame], process: bool = True) -> pd.DataFrame:
        """Append frames to the history and (if ``process``) process them; returns their output rows."""
        with self.lock:
            if not frames:
                return pd.DataFrame()
            if self.t0_ns is None:
                self.t0_ns = frames[0].monotonic_ns
            dropped = []
            for f in frames:
                dropped += self.buffer.append(f)
            self._forget(dropped)
            if self.proc is None or not process:
                return pd.DataFrame()
            if any(f.index not in self._maps for f in self.buffer.frames if f.index < frames[0].index):
                self.reprocess()  # earlier frames were kept unprocessed (e.g. while suspended)
                return self._rows[self._rows["frame"] >= frames[0].index]
            return self._process(frames)

    def reprocess(self, progress: Callable[[str], None] | None = None) -> None:
        """Process the whole history again (after a reference or settings change)."""
        with self.lock:
            self._clear_results()
            frames = self.buffer.list()
            if self.proc is None or not frames:
                return
            if progress:
                progress(f"reprocessing {len(frames)} frames of history…")
            self._process(frames)

    def _forget(self, dropped: list[LiveFrame]) -> None:
        if not dropped:
            return
        first = self.buffer.frames[0].index if len(self.buffer) else 1 << 62
        for f in dropped:
            self._maps.pop(f.index, None)
        if len(self._rows):
            self._rows = self._rows[self._rows["frame"] >= first]
        if len(self._zf):
            self._zf = self._zf[self._zf["frame"] >= first]

    def _process(self, frames: list[LiveFrame]) -> pd.DataFrame:
        idx0 = frames[0].index
        assert all(f.index == idx0 + i for i, f in enumerate(frames)), "frames must be consecutive"
        rec = recording_from_frames(frames, name="live", t0_ns=self.t0_ns)
        blk = self.proc.process(rec, frame0=idx0)
        for i, f in enumerate(frames):
            self._maps[f.index] = (blk.chi2[i], blk.changed[i], blk.pre_energy[i], blk.hz_map[i], blk.fate[i])
        new = blk.frames.copy()
        new["sequence"] = [f.sequence for f in frames]
        span = temporal_span_s(self.settings.temporal)
        if len(self._rows):
            tail = self._rows[self._rows["t"] > new["t"].iloc[0] - span - 1e-6]
            tail = tail.drop(columns=[c for c in TEMPORAL_COLS + ("latency_ms",) if c in tail])
            both = apply_temporal(pd.concat([tail, new], ignore_index=True), self.settings.temporal)
            out = both[both["frame"] >= idx0].reset_index(drop=True)
        else:
            out = apply_temporal(new, self.settings.temporal)
        now = time.perf_counter()
        out["latency_ms"] = [(now - f.received_perf) * 1e3 if f.received_perf else np.nan for f in frames]
        self._rows = pd.concat([self._rows, out], ignore_index=True) if len(self._rows) else out
        if len(blk.zone_fits):
            self._zf = pd.concat([self._zf, blk.zone_fits], ignore_index=True) if len(self._zf) else blk.zone_fits
        self.version += 1
        return out

    # ------------------------------------------------------------------ views
    def processed_frames(self) -> list[LiveFrame]:
        """History frames that have results (a contiguous tail of the buffer)."""
        return [f for f in self.buffer.frames if f.index in self._maps]

    def latest(self) -> pd.Series | None:
        with self.lock:
            return self._rows.iloc[-1] if len(self._rows) else None

    def snapshot(self) -> PipelineResult | None:
        """All processed history as a :class:`PipelineResult` (frames renumbered 0..N-1)."""
        with self.lock:
            frames = self.processed_frames()
            if not frames or self.proc is None:
                return None
            first = frames[0].index
            rec = recording_from_frames(frames, name="live", t0_ns=self.t0_ns)
            maps = [self._maps[f.index] for f in frames]
            chi2, changed, E, hz, fate = (np.stack([m[k] for m in maps]) for k in range(5))
            d = self._rows[self._rows["frame"] >= first].copy()
            d["index"] = d["frame"]
            d["frame"] = d["frame"] - first
            d = d.reset_index(drop=True)
            zf = self._zf[self._zf["frame"] >= first].copy() if len(self._zf) else self.proc.est.zone_fits(
                rec.hist[:0])
            zf["frame"] = zf["frame"] - first
            est = self.proc.est
            res = PipelineResult(rec=rec, refs=self.refs, settings=self.proc.settings, pre_mask=est.pre,
                                 threshold=est.threshold, tray_onset=est.tray_onset, cosz=est.cosz, bgp=est.bgp,
                                 chi2=chi2, changed=changed, pre_energy=E, zone_fits=zf.reset_index(drop=True),
                                 hz_map=hz, fate=fate, frames=d, summary={})
            res.summary = summarize(res)
            return res


# ====================================================================== session
@dataclass
class TrayResult:
    frames: list[LiveFrame]
    recording: Recording | None
    report: TrayReport | None
    refs: References | None
    error: str | None = None


class LiveSession:
    """Client + engine + tray capture in one worker thread (Qt-free).

    Callbacks run in worker threads: ``on_event(ClientEvent)``, ``on_output(rows: DataFrame)``,
    ``on_tray(TrayResult)``, ``on_tray_progress(n, total)``.
    """

    def __init__(self, host: str, pub_port: int, rep_port: int, settings: ViewerSettings | None = None,
                 history_s: float = 60.0, pool: FramePool | None = None,
                 on_event: Callable[[ClientEvent], None] | None = None,
                 on_output: Callable[[pd.DataFrame], None] | None = None,
                 on_tray: Callable[[TrayResult], None] | None = None,
                 on_tray_progress: Callable[[int, int], None] | None = None,
                 on_reference: Callable[[References, dict], None] | None = None,
                 on_snapshot: Callable[[PipelineResult | None], None] | None = None):
        self.on_event, self.on_output, self.on_tray, self.on_tray_progress = on_event, on_output, on_tray, \
            on_tray_progress
        self.on_reference, self.on_snapshot = on_reference, on_snapshot
        self._want_snapshot = threading.Event()
        self._snap_version = -1
        self.client = LiveClient(host, pub_port, rep_port, on_event=self._client_event)
        self.engine = LiveEngine(settings, history_s, pool)
        self.ref_signature: dict | None = None
        self.ref_info: dict = {}
        self.capture: TrayCapture | None = None
        self.suspended: str | None = "no tray reference (capture or load one)"
        self.config_key: tuple | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._jobs: list[Callable[[], None]] = []
        self._jobs_lock = threading.Lock()

    # ------------------------------------------------------------------ control (any thread)
    def start(self) -> None:
        self.client.start()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="live-session", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.client.stop()
        if self._thread is not None:
            self._thread.join(10)
        self._thread = None

    def submit(self, job: Callable[[], None]) -> None:
        """Run ``job`` in the session thread (serialised with frame processing)."""
        with self._jobs_lock:
            self._jobs.append(job)

    def start_tray_capture(self, n_frames: int) -> None:
        self.submit(lambda: setattr(self, "capture", TrayCapture(n_frames)))

    def cancel_tray_capture(self) -> None:
        self.submit(lambda: setattr(self, "capture", None))

    def set_reference(self, refs: References, info: dict | None = None) -> None:
        """Use ``refs`` (from a tray capture) and reprocess the history with it."""

        def job():
            self.ref_signature = config_signature(refs.recs[0].config)
            self.ref_info = dict(info or {})
            self.engine.set_reference(refs)
            self._check_config()
            if self.suspended is None:
                self.engine.reprocess(self._info)
            self._info("tray reference set: " + refs.calib_source)
            if self.on_reference:
                self.on_reference(refs, self.ref_info)

        self.submit(job)

    def load_reference_file(self, path) -> None:
        """Load a saved tray capture (in the session thread) and use it as the reference."""

        def job():
            from .tray import load_tray, read_tray_info

            _, refs = load_tray(path)
            info = read_tray_info(path)
            meta = {"path": str(path)}
            if info is not None:
                meta.update(report=info.report, accepted_anyway=info.accepted_anyway, created=info.created)
            self.set_reference(refs, meta)

        self.submit(job)

    def request_snapshot(self) -> None:
        """Ask for a :class:`PipelineResult` of the history (delivered through ``on_snapshot``)."""
        self._want_snapshot.set()

    def save_history(self, path, done: Callable[[object], None] | None = None) -> None:
        """Write the buffered history (recorder-format .h5) from the session thread."""

        def job():
            from .frames import write_recorder_h5

            try:
                frames = self.engine.buffer.list()
                out = write_recorder_h5(path, frames, session_info={"host": self.client.host,
                                                                    "source": "live viewer history"})
            except Exception as e:  # noqa: BLE001
                out = e
            if done:
                done(out)

        self.submit(job)

    def set_settings(self, settings: ViewerSettings) -> None:
        def job():
            self.engine.set_settings(settings)
            if self.suspended is None:
                self.engine.reprocess(self._info)

        self.submit(job)

    @property
    def config(self):
        return self.client.config

    def config_differences(self, cfg=None) -> list[str]:
        """Live CONFIG vs the tray reference (empty = compatible)."""
        cfg = cfg or self.client.config
        if cfg is None or self.ref_signature is None:
            return []
        return signature_differences(config_signature(cfg.meta), self.ref_signature, "live", "tray reference")

    def study_differences(self) -> list[str]:
        cfg = self.client.config
        return study_differences(cfg.meta) if cfg is not None else []

    # ------------------------------------------------------------------ worker
    def _info(self, msg: str) -> None:
        if self.on_event:
            self.on_event(ClientEvent("info", msg))

    def _client_event(self, ev: ClientEvent) -> None:
        if ev.kind == "config":
            self.submit(self._check_config)
        if self.on_event:
            self.on_event(ev)

    def _check_config(self, cfg=None) -> None:
        """Update the suspension state for ``cfg`` (default: the client's current CONFIG)."""
        cfg = cfg or self.client.config
        if self.engine.refs is None:
            self.suspended = "no tray reference (capture or load one)"
        elif cfg is not None and self.config_differences(cfg):
            self.suspended = "sensor configuration differs from the tray reference — capture the tray again"
        else:
            self.suspended = None

    def _new_stream(self, cfg) -> None:
        """Frames of a new CONFIG/publisher session: never mix them with older history."""
        if self.config_key is not None:
            self.engine.clear()
            if self.capture is not None:
                self.capture.aborted = "sensor configuration / publisher session changed"
            self._info("new sensor configuration / publisher session: history cleared")
        self.config_key = cfg.key
        self._check_config(cfg)

    def _run_jobs(self) -> None:
        with self._jobs_lock:
            jobs, self._jobs = self._jobs, []
        for j in jobs:
            try:
                j()
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self._info(f"error: {type(e).__name__}: {e}")

    def _deliver_snapshot(self) -> None:
        if not self._want_snapshot.is_set() or self.on_snapshot is None:
            return
        v = (self.engine.version, len(self.engine.buffer), id(self.engine.proc))
        if v == self._snap_version:
            return
        self._want_snapshot.clear()
        self._snap_version = v
        try:
            snap = self.engine.snapshot()
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._info(f"snapshot error: {type(e).__name__}: {e}")
            snap = None
        self.on_snapshot(snap)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._run_jobs()
            self._deliver_snapshot()
            first = self.client.get(timeout=0.05)
            if first is None:
                continue
            frames = [first] + self.client.drain(256)
            groups, start = [], 0  # consecutive runs of the same CONFIG/session
            for i in range(1, len(frames) + 1):
                if i == len(frames) or frames[i].config.key != frames[start].config.key:
                    groups.append(frames[start:i])
                    start = i
            for batch in groups:
                if batch[0].config.key != self.config_key:
                    self._new_stream(batch[0].config)
                elif len(self.engine.buffer) and batch[0].sequence <= self.engine.buffer.frames[-1].sequence:
                    self._new_stream(batch[0].config)  # publisher restarted with an identical CONFIG key
                self._handle_batch(batch)

    def _handle_batch(self, batch: list[LiveFrame]) -> None:
        self._feed_capture(batch)
        try:
            if self.suspended is None:
                rows = self.engine.add(batch)
                if self.on_output and len(rows):
                    self.on_output(rows)
            else:
                self.engine.add(batch, process=False)  # keep the (unprocessed) history while suspended
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._info(f"processing error: {type(e).__name__}: {e}")

    def _feed_capture(self, frames: list[LiveFrame]) -> None:
        cap = self.capture
        if cap is None:
            return
        for f in frames:
            if cap.add(f):
                break
        if self.on_tray_progress:
            self.on_tray_progress(len(cap.frames), cap.n_frames)
        if not cap.done:
            return
        self.capture = None
        if cap.aborted:
            res = TrayResult(cap.frames, None, None, None, error=cap.aborted)
        else:
            try:
                rec = recording_from_frames(cap.frames, name="tray_capture")
                self._info(f"validating tray capture ({len(cap.frames)} frames)…")
                report, refs = validate_tray(rec, previous=self.engine.refs, source="live tray capture")
                res = TrayResult(cap.frames, rec, report, refs)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                res = TrayResult(cap.frames, None, None, None, error=f"{type(e).__name__}: {e}")
        if self.on_tray:
            self.on_tray(res)

    def frame_rate(self) -> float:
        cfg = self.client.config
        return frame_rate_hz(cfg.meta) if cfg is not None else 15.0
