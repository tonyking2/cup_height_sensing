"""Offscreen smoke test of the FSB Explorer GUI (skipped unless PyQt6 + pyqtgraph are installed)."""

import os

import pytest

from cupheight import RECORDINGS_DIR

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")
pytestmark = pytest.mark.skipif(not (RECORDINGS_DIR / "glass_motion_00.h5").exists(), reason="recordings missing")


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6 import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_main_window_walks_through_a_recording(qapp, tmp_path):
    from cupheight.viewer.app import MainWindow

    win = MainWindow(synchronous=True)
    win.show()
    win.open_file(RECORDINGS_DIR / "glass_motion_00.h5")
    assert win.res is not None and win.res.n_frames > 0
    for tab in range(win.tabs.count()):
        win.tabs.setCurrentIndex(tab)
        for f in (0, 20, win.res.n_frames - 1):
            win.set_frame(f)
            qapp.processEvents()
    win.select_top()
    win.set_zone(0, 0)
    win.jump("change")
    win.geom.axis.setCurrentIndex(1)
    win.maps.extra.setCurrentIndex(6)
    s = win.params.settings()
    s.fsb.agree_mm = 4.0
    win.rerun(s)
    assert win.res.settings.fsb.agree_mm == 4.0
    win.params.reset()
    assert win.params.settings().differs_from_report() == []
    assert win.grab().save(str(tmp_path / "shot.png"))
    win.open_file(RECORDINGS_DIR / "base_black_00.h5")
    assert win.res.refs.excluded == ["base_black_00"]
    assert not win.res.frames["uq_present"].any()
    win.close()
