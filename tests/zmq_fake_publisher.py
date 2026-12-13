"""Test helper: a fake VL53L8CH CNH ZeroMQ V2 publisher (PUB + REP) replaying recorder-format files.

Not part of the application. Binds to 127.0.0.1 on free ports, publishes CONFIG at start and every 25
frames, answers ``GET_CONFIG``, and can inject sequence gaps, publisher restarts and configuration changes.
"""

from __future__ import annotations

import copy
import json
import threading
import time

import numpy as np
import zmq

from cupheight.live.frames import LiveFrame, frames_from_recorder_h5
from cupheight.live.protocol import TOPIC_CONFIG, TOPIC_FRAME


class FakePublisher:
    def __init__(self, source, rate_hz: float = 15.0, host: str = "127.0.0.1"):
        self.ctx = zmq.Context()
        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.setsockopt(zmq.SNDHWM, 1000)
        self.pub.setsockopt(zmq.LINGER, 0)
        self.pub_port = self.pub.bind_to_random_port(f"tcp://{host}")
        self.rep = self.ctx.socket(zmq.REP)
        self.rep.setsockopt(zmq.LINGER, 0)
        self.rep_port = self.rep.bind_to_random_port(f"tcp://{host}")
        self.host = host
        self.rate_hz = rate_hz
        self.lock = threading.Lock()
        self.frames: list[LiveFrame] = []
        self.set_source(source)
        self.session_ns = time.time_ns()
        self.config_id = 1
        self.config_overrides: dict = {}
        self.sequence = 0
        self.published = 0
        self.drop_next = 0
        self.paused = False
        self.cfg_meta = None
        self._pos = 0
        self._ticks = 0
        self._mono0 = time.monotonic_ns()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    # ------------------------------------------------------------------ control
    def set_source(self, source) -> None:
        frames = source if isinstance(source, list) else frames_from_recorder_h5(source)
        with self.lock:
            self.frames = frames
            self._pos = 0

    def start(self) -> "FakePublisher":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(5)
        self.pub.close(0)
        self.rep.close(0)
        self.ctx.term()

    def restart(self) -> None:
        """Simulate a publisher restart: new session, sequence and config_id reset."""
        with self.lock:
            self.session_ns = time.time_ns()
            self.sequence = 0
            self.config_id = 1
            self._send_config()

    def change_config(self, **cnh_or_ranging) -> None:
        """New config_id with overridden ``cnh``/``ranging`` values, e.g. ``start_bin=0``."""
        with self.lock:
            self.config_id += 1
            self.config_overrides.update(cnh_or_ranging)
            self._send_config()

    def drop(self, n: int) -> None:
        """Skip publishing the next ``n`` frames (sequence still advances -> gap)."""
        with self.lock:
            self.drop_next += n

    # ------------------------------------------------------------------ messages
    def _config_parts(self) -> list[bytes]:
        base = self.frames[0].config
        meta = copy.deepcopy(base.meta)
        meta["session_start_realtime_ns"] = self.session_ns
        meta["config_id"] = self.config_id
        for k, v in self.config_overrides.items():
            for sec in ("cnh", "ranging"):
                if k in meta.get(sec, {}):
                    meta[sec][k] = v
        self.cfg_meta = meta
        parts = [TOPIC_CONFIG, json.dumps(meta).encode()]
        for d in meta["parts"]:
            while len(parts) <= d["index"]:
                parts.append(b"")
            parts[d["index"]] = np.asarray(base.blobs[d["name"]], dtype=d["dtype"]).tobytes()
        return parts

    def _send_config(self) -> None:
        self.pub.send_multipart(self._config_parts())

    def _frame_parts(self, f: LiveFrame) -> list[bytes]:
        meta = copy.deepcopy(f.meta)
        meta["sequence"] = self.sequence
        meta["config_id"] = self.config_id
        mono = self._mono0 + int(self._ticks * 1e9 / self.rate_hz)  # host clock keeps running across restarts
        meta["monotonic_ns"] = mono
        meta["realtime_ns"] = meta["timestamp_ns"] = time.time_ns()
        for k, v in self.config_overrides.items():
            if k in meta:
                meta[k] = v
        parts = [TOPIC_FRAME, json.dumps(meta).encode()]
        for d in meta["parts"]:
            while len(parts) <= d["index"]:
                parts.append(b"")
            parts[d["index"]] = np.ascontiguousarray(f.arrays[d["name"]], dtype=d["dtype"]).tobytes()
        return parts

    def _run(self) -> None:
        poller = zmq.Poller()
        poller.register(self.rep, zmq.POLLIN)
        with self.lock:
            self._send_config()
        next_t = time.monotonic()
        while not self._stop.is_set():
            timeout = max(0.0, next_t - time.monotonic())
            if poller.poll(int(timeout * 1000)):
                req = self.rep.recv()
                with self.lock:
                    if req.strip() == b"GET_CONFIG":
                        self.rep.send_multipart(self._config_parts())
                    else:
                        self.rep.send(json.dumps({"schema": "vl53l8ch.cnh.v2", "message_type": "error",
                                                  "error": "unsupported_request"}).encode())
                continue
            if time.monotonic() < next_t:
                continue
            next_t += 1.0 / self.rate_hz
            if self.paused:
                continue
            with self.lock:
                if self.sequence and self.sequence % 25 == 0:
                    self._send_config()
                f = self.frames[self._pos % len(self.frames)]
                self._pos += 1
                if self.drop_next > 0:
                    self.drop_next -= 1
                else:
                    self.pub.send_multipart(self._frame_parts(f))
                    self.published += 1
                self.sequence += 1
                self._ticks += 1
