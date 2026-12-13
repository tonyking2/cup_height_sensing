"""Live (ZeroMQ V2) acquisition: protocol decoding, receiver, tray capture/validation and engine parity."""

import json
import time

import numpy as np
import pytest
import zmq

from cupheight import RECORDINGS_DIR
from cupheight.io import load_recording_file
from cupheight.live.client import LiveClient
from cupheight.live.engine import LiveEngine, LiveSession, live_settings
from cupheight.live.frames import frames_from_recorder_h5, recording_from_frames
from cupheight.live.protocol import TOPIC_CONFIG, TOPIC_FRAME, ProtocolError, decode_multipart, request_config
from cupheight.live.tray import (TrayCapture, config_signature, find_latest_tray, save_tray_h5, study_differences,
                                 validate_tray)
from cupheight.viewer.pipeline import run_pipeline

pytestmark = pytest.mark.skipif(not (RECORDINGS_DIR / "base_black_00.h5").exists(), reason="recordings missing")


def _frames(name, n=None):
    fr = frames_from_recorder_h5(RECORDINGS_DIR / f"{name}.h5")
    return fr[:n] if n else fr


@pytest.fixture(scope="module")
def tray():
    rec = recording_from_frames(_frames("base_black_00", 32), name="tray")
    report, refs = validate_tray(rec)
    return rec, report, refs


def _msg(meta, parts_bytes, topic=TOPIC_FRAME):
    return [topic, json.dumps(meta).encode(), *parts_bytes]


def test_decode_by_name_and_validation():
    meta = {"schema": "vl53l8ch.cnh.v2", "message_type": "frame",
            "parts": [{"name": "b", "index": 3, "dtype": "<i2", "shape": [2]},
                      {"name": "a", "index": 2, "dtype": "u1", "shape": [3]},
                      {"name": "future_part", "index": 4, "dtype": "<u4", "shape": [1]}]}
    parts = [np.array([1, 2, 3], np.uint8).tobytes(), np.array([-5, 7], "<i2").tobytes(),
             np.array([9], "<u4").tobytes()]
    m = decode_multipart(_msg(meta, parts))
    assert m["arrays"]["a"].tolist() == [1, 2, 3] and m["arrays"]["b"].tolist() == [-5, 7]
    bad = [({**meta, "schema": "vl53l8ch.cnh.v1"}, parts, TOPIC_FRAME),
           ({**meta, "message_type": "config"}, parts, TOPIC_FRAME),
           (meta, [parts[0], parts[1][:2], parts[2]], TOPIC_FRAME),  # size mismatch
           ({**meta, "parts": meta["parts"] + [{"name": "a", "index": 4, "dtype": "u1", "shape": [4]}]}, parts,
            TOPIC_FRAME),  # duplicate name
           ({**meta, "parts": [{"name": "x", "index": 9, "dtype": "u1", "shape": [1]}]}, parts, TOPIC_FRAME)]
    for mt, pb, topic in bad:
        with pytest.raises(ProtocolError):
            decode_multipart(_msg(mt, pb, topic))


def test_request_config_reports_service_error():
    ctx = zmq.Context()
    rep = ctx.socket(zmq.REP)
    port = rep.bind_to_random_port("tcp://127.0.0.1")
    import threading

    def serve():
        rep.recv()
        rep.send(json.dumps({"schema": "vl53l8ch.cnh.v2", "message_type": "error",
                             "error": "unsupported_request"}).encode())

    th = threading.Thread(target=serve, daemon=True)
    th.start()
    with pytest.raises(ConnectionError, match="unsupported_request"):
        request_config(ctx, f"tcp://127.0.0.1:{port}", timeout_ms=500, attempts=1)
    th.join(2)
    rep.close(0)
    ctx.term()


def test_client_receives_frames_counts_gaps_and_restarts():
    from zmq_fake_publisher import FakePublisher

    pub = FakePublisher(RECORDINGS_DIR / "base_black_00.h5", rate_hz=60).start()
    events = []
    cli = LiveClient("127.0.0.1", pub.pub_port, pub.rep_port, on_event=events.append)
    cli.start()
    try:
        t0 = time.time()
        while cli.stats.frames < 20 and time.time() - t0 < 10:
            time.sleep(0.05)
        assert cli.stats.frames >= 20 and cli.config is not None and cli.state == "streaming"
        f = cli.get(1)
        assert f.arrays["histogram_raw"].shape == (8, 8, 18) and f.config.key[1] == 1
        pub.drop(3)
        time.sleep(0.4)
        assert cli.stats.gap_events >= 1 and cli.stats.frames_missing >= 3
        pub.restart()
        time.sleep(0.5)
        assert cli.stats.restarts >= 1 and cli.config.key[0] == pub.session_ns
        assert any(e.kind == "restart" for e in events)
    finally:
        cli.stop()
        pub.stop()


def test_tray_validation_accepts_empty_and_rejects_vessels_and_hands(tray):
    _, report, refs = tray
    assert report.passed and refs is not None
    for name in ("paper_static_00", "glass_static_00", "glass_motion_02", "paper_motion_01"):
        rep, _ = validate_tray(recording_from_frames(_frames(name, 32), name=name))
        assert not rep.passed, name


def test_tray_capture_save_find_and_reload(tray, tmp_path):
    rec, report, _ = tray
    fr = _frames("base_black_00", 40)
    cap = TrayCapture(32)
    done = [cap.add(f) for f in fr[:32]]
    assert done[-1] and not any(done[:-1]) and cap.aborted is None
    path = save_tray_h5(cap.frames, report, directory=tmp_path)
    back = load_recording_file(path)
    np.testing.assert_array_equal(back.hist, rec.hist)
    info = find_latest_tray(fr[0].config.meta, tmp_path)
    assert info is not None and info.path == path
    other = json.loads(json.dumps(fr[0].config.meta))
    other["cnh"]["start_bin"] = 0
    assert find_latest_tray(other, tmp_path) is None
    assert config_signature(fr[0].config.meta)["start_bin"] == -3 and not study_differences(fr[0].config.meta)
    assert any("start_bin" in d for d in study_differences(other))


def test_engine_matches_offline_pipeline_for_any_batching(tray):
    _, _, refs = tray
    fr = _frames("glass_motion_00")
    eng = LiveEngine()
    eng.set_reference(refs)
    rng = np.random.default_rng(1)
    i = 0
    while i < len(fr):
        k = int(rng.integers(1, 7))
        eng.add(fr[i:i + k])
        i += k
    snap = eng.snapshot()
    ref = run_pipeline(recording_from_frames(fr, name="live"), live_settings(), refs=refs)
    for c in ("H_fit", "H_uq", "H_out", "H_settled", "H_b1", "support", "n_changed_zones"):
        np.testing.assert_array_equal(snap.frames[c].to_numpy(float), ref.frames[c].to_numpy(float), err_msg=c)
    np.testing.assert_array_equal(snap.fate, ref.fate)
    # rolling history: old frames drop out, results of the remaining frames are unchanged
    eng2 = LiveEngine(history_s=2.0)
    eng2.set_reference(refs)
    eng2.add(fr)
    s2 = eng2.snapshot()
    assert s2.n_frames < len(fr)
    np.testing.assert_array_equal(s2.frames["H_out"].to_numpy(float),
                                  ref.frames["H_out"].to_numpy(float)[-s2.n_frames:])


def test_session_capture_then_estimate_over_zmq(tmp_path):
    from zmq_fake_publisher import FakePublisher

    pub = FakePublisher(RECORDINGS_DIR / "base_black_00.h5", rate_hz=30).start()
    trays, outs = [], []
    ses = LiveSession("127.0.0.1", pub.pub_port, pub.rep_port, on_tray=trays.append,
                      on_output=outs.append)
    ses.start()
    try:
        t0 = time.time()
        while ses.client.state != "streaming" and time.time() - t0 < 10:
            time.sleep(0.05)
        assert ses.suspended  # no reference yet
        ses.start_tray_capture(16)
        while not trays and time.time() - t0 < 30:
            time.sleep(0.1)
        tr = trays[0]
        assert tr.error is None and tr.report.passed, tr.report.summary() if tr.report else tr.error
        ses.set_reference(tr.refs)
        pub.set_source(RECORDINGS_DIR / "paper_static_00.h5")
        t1 = time.time()
        while time.time() - t1 < 30:
            last = ses.engine.latest()
            if last is not None and np.isfinite(last["H_out"]) and last["sequence"] > pub.sequence - 5:
                break
            time.sleep(0.2)
        last = ses.engine.latest()
        assert last is not None and abs(last["H_out"] - 99) < 6, last
        pub.change_config(start_bin=0)
        t2 = time.time()
        while ses.suspended is None and time.time() - t2 < 10:
            time.sleep(0.1)
        assert ses.suspended and "differs" in ses.suspended
    finally:
        ses.stop()
        pub.stop()
