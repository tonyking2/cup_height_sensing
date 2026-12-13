"""Offscreen smoke tests of the live viewer GUI and headless mode against a fake ZMQ V2 publisher."""

import os
import time

import numpy as np
import pytest

from cupheight import RECORDINGS_DIR

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")
pytestmark = pytest.mark.skipif(not (RECORDINGS_DIR / "base_black_00.h5").exists(), reason="recordings missing")


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6 import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _pump(app, seconds, cond):
    t0 = time.time()
    while time.time() - t0 < seconds:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def test_live_window_capture_estimate_pause_and_autoload(qapp, tmp_path):
    from PyQt6 import QtCore
    from zmq_fake_publisher import FakePublisher

    from cupheight.viewer.live_app import LiveWindow

    pub = FakePublisher(RECORDINGS_DIR / "base_black_00.h5", rate_hz=15).start()
    store = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    win = LiveWindow("127.0.0.1", pub.pub_port, pub.rep_port, tray_dir=tmp_path / "trays", settings_store=store)
    win.tray_policy = "accept"
    win.show()
    try:
        assert _pump(qapp, 15, lambda: win.session is not None and win.session.client.state == "streaming")
        assert _pump(qapp, 5, lambda: "Tray capture required" in win.header.big.text())
        win.capture_tray(16)
        assert _pump(qapp, 60, lambda: win.session.engine.refs is not None)
        assert list((tmp_path / "trays").glob("tray_*.h5"))
        pub.set_source(RECORDINGS_DIR / "paper_static_00.h5")
        assert _pump(qapp, 60, lambda: win.res is not None and bool(win.res.frames["uq_present"].iloc[-1])
                     and win.last_row is not None and bool(win.last_row["uq_present"]))
        assert abs(win.last_row["H_out"] - 99) < 6 and "mm" in win.header.big.text()
        for i in range(win.tabs.count()):
            win.tabs.setCurrentIndex(i)
            _pump(qapp, 0.3, lambda: False)
        win.set_frame(2)
        assert win.paused and win.frame == 2
        n = win.res.n_frames
        _pump(qapp, 1.0, lambda: False)
        assert win.res.n_frames == n  # display frozen while paused
        win.go_live()
        assert _pump(qapp, 5, lambda: not win.paused and win.res.n_frames > n)
        win.rerun(win.params.settings())
        _pump(qapp, 2, lambda: False)
        win.disconnect_sensor()
        win.ref_info = {}
        win.connect_sensor()  # reconnect: the saved capture is auto-loaded
        assert _pump(qapp, 30, lambda: "tray_" in str(win.ref_info.get("path", "")))
        assert win.session.engine.refs is not None
    finally:
        win.close()
        pub.stop()


def test_headless_prints_outputs(tmp_path, capsys):
    from zmq_fake_publisher import FakePublisher

    from cupheight.live.headless import main

    pub = FakePublisher(RECORDINGS_DIR / "base_black_01.h5", rate_hz=30).start()
    try:
        csv = tmp_path / "out.csv"
        rc = main(["--host", "127.0.0.1", "--pub-port", str(pub.pub_port), "--rep-port", str(pub.rep_port),
                   "--tray-frames", "16", "--yes", "--tray-dir", str(tmp_path), "--max-frames", "20",
                   "--csv", str(csv), "--workers", "2"])
    finally:
        pub.stop()
    out = capsys.readouterr()
    assert rc == 0, out.err
    assert "no vessel" in out.out and "[tray] saved" in out.err
    rows = csv.read_text().strip().splitlines()
    assert len(rows) >= 21 and all(",no vessel," in r for r in rows[1:])
    assert np.isfinite(float(rows[1].split(",")[-1]))
