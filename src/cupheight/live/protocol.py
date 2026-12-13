"""VL53L8CH CNH ZeroMQ V2 protocol: decoding, validation and the ``GET_CONFIG`` request.

Follows docs/VL53L8CH_CNH_ZMQ_V2_Client_Protocol_Reference.md: every message is
``[topic, JSON metadata, binary parts...]`` and binary parts are located **by name** through
``metadata["parts"]`` with dtype/shape/byte-size validation.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import zmq

SCHEMA = "vl53l8ch.cnh.v2"
TOPIC_PREFIX = b"VL53L8CH/CNH/V2/"
TOPIC_CONFIG = b"VL53L8CH/CNH/V2/CONFIG"
TOPIC_FRAME = b"VL53L8CH/CNH/V2/FRAME"
DEFAULT_HOST = "orangepi"
DEFAULT_PUB_PORT = 5555
DEFAULT_REP_PORT = 5556

# FRAME parts the estimator needs (the rest are tolerated/preserved but optional)
REQUIRED_FRAME_PARTS = ("histogram_raw", "histogram_scaler", "ambient_raw", "ambient_scaler", "distance_mm_all",
                        "target_status_all", "nb_targets", "signal_per_spad", "range_sigma_mm", "reflectance",
                        "ambient_per_spad")
_TOPIC_TYPE = {TOPIC_CONFIG: "config", TOPIC_FRAME: "frame"}


class ProtocolError(RuntimeError):
    """Malformed or incompatible message."""


def _decode_json(payload: bytes) -> dict:
    try:
        obj = json.loads(bytes(payload).decode("utf-8"))
    except Exception as exc:
        raise ProtocolError(f"invalid metadata JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ProtocolError("metadata root must be a JSON object")
    return obj


def decode_multipart(parts: list[bytes]) -> dict:
    """Decode and validate one multipart message.

    Returns ``{"topic", "metadata", "arrays", "descriptors", "raw_parts"}``. Arrays are read-only
    views over the received buffers (copy before keeping them beyond the message's lifetime).
    """
    if len(parts) < 2:
        raise ProtocolError(f"message has only {len(parts)} parts")
    topic = bytes(parts[0])
    meta = _decode_json(parts[1])
    if meta.get("schema") != SCHEMA:
        raise ProtocolError(f"unsupported schema {meta.get('schema')!r}")
    expected = _TOPIC_TYPE.get(topic)
    if expected is not None and meta.get("message_type") != expected:
        raise ProtocolError(f"topic {topic.decode(errors='replace')} carries message_type "
                            f"{meta.get('message_type')!r}")
    descs = meta.get("parts")
    if not isinstance(descs, list):
        raise ProtocolError("metadata.parts must be a list")
    arrays, by_name, used = {}, {}, set()
    for d in descs:
        if not isinstance(d, dict):
            raise ProtocolError("part descriptor must be an object")
        name, index, dtype_text, shape = d.get("name"), d.get("index"), d.get("dtype"), d.get("shape")
        if not isinstance(name, str) or not name:
            raise ProtocolError("invalid part name")
        if name in by_name:
            raise ProtocolError(f"duplicate part name {name}")
        if not isinstance(index, int) or isinstance(index, bool) or index < 2 or index >= len(parts):
            raise ProtocolError(f"invalid index for {name}: {index!r} (message has {len(parts)} parts)")
        if index in used:
            raise ProtocolError(f"duplicate part index {index}")
        try:
            dtype = np.dtype(dtype_text)
        except Exception as exc:
            raise ProtocolError(f"unsupported dtype for {name}: {dtype_text!r}") from exc
        if not isinstance(shape, list) or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0
                                                  for x in shape):
            raise ProtocolError(f"invalid shape for {name}: {shape!r}")
        payload = parts[index]
        nbytes = math.prod(shape) * dtype.itemsize
        if len(payload) != nbytes:
            raise ProtocolError(f"payload size mismatch for {name}: got {len(payload)} bytes, expected {nbytes}")
        arrays[name] = np.frombuffer(payload, dtype=dtype).reshape(tuple(shape))
        by_name[name] = d
        used.add(index)
    return {"topic": topic, "metadata": meta, "arrays": arrays, "descriptors": by_name, "raw_parts": parts}


def check_frame(msg: dict) -> None:
    """Raise if a decoded FRAME lacks parts the estimator needs or has inconsistent shapes."""
    a, m = msg["arrays"], msg["metadata"]
    missing = [n for n in REQUIRED_FRAME_PARTS if n not in a]
    if missing:
        raise ProtocolError(f"FRAME lacks required parts: {', '.join(missing)}")
    R, C, B = a["histogram_raw"].shape
    T = int(m.get("targets_per_zone", a["distance_mm_all"].shape[-1]))
    if a["histogram_scaler"].shape != (R, C, B):
        raise ProtocolError("histogram_scaler shape differs from histogram_raw")
    for n in ("distance_mm_all", "target_status_all", "signal_per_spad", "range_sigma_mm", "reflectance"):
        if a[n].shape != (R, C, T):
            raise ProtocolError(f"{n} shape {a[n].shape} != {(R, C, T)}")
    for n in ("ambient_raw", "ambient_scaler", "nb_targets", "ambient_per_spad"):
        if a[n].shape != (R, C):
            raise ProtocolError(f"{n} shape {a[n].shape} != {(R, C)}")


def config_identity(meta: dict) -> tuple[int, int]:
    """(publisher session start, config_id): ``config_id`` alone resets with every publisher restart."""
    return int(meta.get("session_start_realtime_ns", 0)), int(meta["config_id"])


def request_config(ctx: zmq.Context, endpoint: str, timeout_ms: int = 1500, attempts: int = 3,
                   stop=None) -> dict:
    """``GET_CONFIG`` over REQ/REP; a fresh REQ socket per attempt (the doc's retry recipe)."""
    last: Exception | None = None
    for attempt in range(attempts):
        if stop is not None and stop():
            break
        sock = ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
        sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        try:
            sock.connect(endpoint)
            sock.send(b"GET_CONFIG")
            parts = sock.recv_multipart()
            if len(parts) == 1:
                raise ProtocolError(f"CONFIG service error: {_decode_json(parts[0])}")
            msg = decode_multipart(parts)
            if msg["topic"] != TOPIC_CONFIG:
                raise ProtocolError(f"GET_CONFIG returned topic {msg['topic']!r}")
            msg["arrays"] = {k: v.copy() for k, v in msg["arrays"].items()}
            return msg
        except (zmq.ZMQError, ProtocolError) as exc:
            last = exc
        finally:
            sock.close(0)
        time.sleep(0.1 * (attempt + 1))
    raise ConnectionError(f"no CONFIG from {endpoint} after {attempts} attempts: {last}")


def endpoints(host: str, pub_port: int = DEFAULT_PUB_PORT, rep_port: int = DEFAULT_REP_PORT) -> tuple[str, str]:
    return f"tcp://{host}:{pub_port}", f"tcp://{host}:{rep_port}"
