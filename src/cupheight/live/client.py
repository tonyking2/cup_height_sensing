"""Background ZeroMQ V2 receiver: SUB stream + GET_CONFIG, CONFIG cache, gap/restart detection, reconnects."""

from __future__ import annotations

import queue
import socket
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import zmq

from .frames import LiveConfig, LiveFrame
from .protocol import (DEFAULT_HOST, DEFAULT_PUB_PORT, DEFAULT_REP_PORT, TOPIC_CONFIG, TOPIC_FRAME, TOPIC_PREFIX,
                       ProtocolError, check_frame, decode_multipart, endpoints, request_config)

STATES = ("disconnected", "resolving", "waiting_config", "streaming", "stalled", "error")


@dataclass
class ClientEvent:
    kind: str  # state | config | restart | gap | error | info
    message: str
    data: dict = field(default_factory=dict)
    time: float = field(default_factory=time.time)


@dataclass
class ClientStats:
    frames: int = 0
    configs: int = 0
    gap_events: int = 0
    frames_missing: int = 0
    stream_jumps: int = 0
    protocol_errors: int = 0
    restarts: int = 0
    queue_overflows: int = 0
    dropped_no_config: int = 0
    last_sequence: int | None = None
    last_frame_time: float | None = None
    rate_hz: float = 0.0


class LiveClient:
    """Receives V2 FRAMEs in a thread and queues :class:`LiveFrame` objects for a consumer.

    ``on_event`` is called from the receiver thread (keep it cheap / thread-safe).
    """

    def __init__(self, host: str = DEFAULT_HOST, pub_port: int = DEFAULT_PUB_PORT, rep_port: int = DEFAULT_REP_PORT,
                 queue_size: int = 512, on_event: Callable[[ClientEvent], None] | None = None,
                 stall_s: float = 3.0, reconnect_s: float = 10.0, config_timeout_ms: int = 1500):
        self.host, self.pub_port, self.rep_port = host, int(pub_port), int(rep_port)
        self.frames: queue.Queue[LiveFrame] = queue.Queue(maxsize=queue_size)
        self.on_event = on_event
        self.stall_s, self.reconnect_s, self.config_timeout_ms = stall_s, reconnect_s, config_timeout_ms
        self.stats = ClientStats()
        self.state = "disconnected"
        self.config: LiveConfig | None = None
        self._configs: dict[tuple[int, int], LiveConfig] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._times: deque[float] = deque(maxlen=60)
        self._last_stream: int | None = None

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="vl53l8ch-zmq-rx", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
        self._thread = None
        self._set_state("disconnected", "stopped")

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def get(self, timeout: float | None = None) -> LiveFrame | None:
        try:
            return self.frames.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain(self, max_n: int = 10_000) -> list[LiveFrame]:
        out = []
        while len(out) < max_n:
            try:
                out.append(self.frames.get_nowait())
            except queue.Empty:
                break
        return out

    # ------------------------------------------------------------------ internals
    def _emit(self, kind: str, msg: str, **data) -> None:
        if self.on_event is not None:
            try:
                self.on_event(ClientEvent(kind, msg, data))
            except Exception:
                traceback.print_exc()

    def _set_state(self, state: str, msg: str = "") -> None:
        if state != self.state:
            self.state = state
            self._emit("state", msg or state, state=state)

    def _resolve(self) -> bool:
        try:
            socket.getaddrinfo(self.host, self.pub_port, type=socket.SOCK_STREAM)
            return True
        except OSError as e:
            self._set_state("error", f"cannot resolve host {self.host!r} ({e}); use an IP address or add it to "
                                     "/etc/hosts (in WSL, the Linux /etc/hosts, not only the Windows hosts file)")
            return False

    def _accept_config(self, cfg: LiveConfig, source: str) -> None:
        key = cfg.key
        prev = self.config
        new_session = prev is not None and key[0] != prev.key[0]
        self._configs[key] = cfg
        with self._lock:
            self.stats.configs += 1
        if prev is None or key != prev.key:
            if new_session:
                with self._lock:
                    self.stats.restarts += 1
                self._configs = {key: cfg}
                self.stats.last_sequence = None
                self._last_stream = None
                self._emit("restart", "publisher restarted (new session)", session=key[0])
            self.config = cfg
            self._emit("config", f"CONFIG id {key[1]} ({source})", key=key, config=cfg)

    def _fetch_config(self, ctx) -> bool:
        _, rep = endpoints(self.host, self.pub_port, self.rep_port)
        try:
            msg = request_config(ctx, rep, timeout_ms=self.config_timeout_ms, stop=self._stop.is_set)
        except Exception as e:
            self._emit("error", f"GET_CONFIG failed: {e}")
            return False
        self._accept_config(LiveConfig.from_message(msg), "GET_CONFIG")
        return True

    def _handle(self, ctx, parts: list[bytes]) -> None:
        try:
            msg = decode_multipart(parts)
        except ProtocolError as e:
            with self._lock:
                self.stats.protocol_errors += 1
            self._emit("error", f"protocol error: {e}")
            return
        if msg["topic"] == TOPIC_CONFIG:
            self._accept_config(LiveConfig.from_message(msg), "PUB")
            return
        if msg["topic"] != TOPIC_FRAME:
            return  # unknown V2 topic: ignore (forward compatible)
        try:
            check_frame(msg)
        except ProtocolError as e:
            with self._lock:
                self.stats.protocol_errors += 1
            self._emit("error", f"protocol error: {e}")
            return
        meta = msg["metadata"]
        seq, cid = int(meta["sequence"]), int(meta["config_id"])
        last = self.stats.last_sequence
        if last is not None and seq <= last:
            with self._lock:
                self.stats.restarts += 1
            self._emit("restart", f"sequence reset ({last} → {seq}); refetching CONFIG")
            self.stats.last_sequence = None
            self._last_stream = None
            self._configs = {}
            self.config = None
            last = None
        cfg = self.config if self.config is not None and self.config.key[1] == cid else None
        if cfg is None:
            if not self._fetch_config(ctx) or self.config is None or self.config.key[1] != cid:
                with self._lock:
                    self.stats.dropped_no_config += 1
                return
            cfg = self.config
        if last is not None and seq != last + 1:
            with self._lock:
                self.stats.gap_events += 1
                self.stats.frames_missing += seq - last - 1
            self._emit("gap", f"sequence gap: {seq - last - 1} frame(s) missing before {seq}", missing=seq - last - 1)
        stream = int(meta.get("stream_count", 0))
        if self._last_stream is not None and stream != ((self._last_stream + 1) & 0xFF):
            self.stats.stream_jumps += 1
        self._last_stream = stream
        frame = LiveFrame.from_message(msg, cfg)
        now = time.monotonic()
        with self._lock:
            self.stats.frames += 1
            self.stats.last_sequence = seq
            self.stats.last_frame_time = now
            self._times.append(now)
            if len(self._times) > 1:
                self.stats.rate_hz = (len(self._times) - 1) / max(self._times[-1] - self._times[0], 1e-9)
        try:
            self.frames.put_nowait(frame)
        except queue.Full:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            with self._lock:
                self.stats.queue_overflows += 1
            self.frames.put_nowait(frame)
        if self.state != "streaming":
            self._set_state("streaming", f"streaming from {self.host}")

    def _run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            self._set_state("resolving", f"resolving {self.host}…")
            if not self._resolve():
                self._stop.wait(min(backoff, 10.0))
                backoff *= 2
                continue
            ctx = zmq.Context()
            sub = ctx.socket(zmq.SUB)
            sub.setsockopt(zmq.LINGER, 0)
            sub.setsockopt(zmq.RCVHWM, 100)
            sub.setsockopt(zmq.SUBSCRIBE, TOPIC_PREFIX)
            pub, _ = endpoints(self.host, self.pub_port, self.rep_port)
            try:
                sub.connect(pub)
                self._set_state("waiting_config", f"connected to {pub}; requesting CONFIG")
                self._fetch_config(ctx)
                last_rx = time.monotonic()
                poller = zmq.Poller()
                poller.register(sub, zmq.POLLIN)
                while not self._stop.is_set():
                    if poller.poll(200):
                        self._handle(ctx, sub.recv_multipart())
                        last_rx = time.monotonic()
                        backoff = 1.0
                        continue
                    idle = time.monotonic() - last_rx
                    if idle > self.reconnect_s:
                        self._emit("info", f"no data for {idle:.0f} s; reconnecting")
                        break
                    if idle > self.stall_s and self.state != "stalled":
                        self._set_state("stalled", f"no data for {idle:.0f} s")
            except Exception as e:  # keep the thread alive; report and reconnect
                self._set_state("error", f"{type(e).__name__}: {e}")
            finally:
                sub.close(0)
                ctx.term()
            if not self._stop.is_set():
                self._stop.wait(min(backoff, 10.0))
                backoff = min(backoff * 2, 10.0)
