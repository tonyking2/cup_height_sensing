"""FSB Explorer: PyQt6 application that applies the Study 2 recommended estimator to a recording and explains it.

Launch with ``python scripts/20_viewer.py [file.h5]`` or the ``cupheight-viewer`` console script.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

from .. import PROJECT_ROOT, RECORDINGS_DIR
from .pipeline import ReferenceCache, ViewerSettings, load_any, run_pipeline
from .widgets.common import QtCore, QtGui, QtWidgets, pg
from .widgets.geometry_view import GeometryView
from .widgets.panels import ExplainPanel, InfoPanel, ParamsPanel, SummaryView
from .widgets.timeline import TimelineView
from .widgets.zone_detail import ZoneDetailView
from .widgets.zone_grid import ZoneGridView
from .widgets.zone_maps import ZoneMapsView

EXPORT_DIR = PROJECT_ROOT / "reports" / "viewer"
ABOUT = """<h3>FSB Explorer</h3>
<p>Applies the Study 2 recommended, material-agnostic and label-free height estimator
(<code>reports/final_report_study2.md</code>) to a VL53L8CH CNH recording and shows every step:</p>
<ol>
<li><b>Presence</b>: per-zone reduced χ² of the CNH against the empty scene; occupied if ≥ 3 zones exceed 8.</li>
<li><b>Candidates</b>: zones with energy in their pre-tray bins (empty in the empty scene).</li>
<li><b>Two-pulse fit</b>: early pulse + tray-depth pulse + scaled empty template + constant →
earliest surface; H<sub>z</sub> = D − range·cos θ.</li>
<li><b>Highest cluster</b>: median of valid zones within 8 mm of the highest one = frame height.</li>
<li><b>Upper quantile</b>: 75th percentile of present-frame heights over the last 1 s
(≥ 50 % present), otherwise "height uncertain".</li>
</ol>
<p>Library code is reused unchanged, so the numbers match the report's leave-one-out results.</p>"""


class Worker(QtCore.QObject):
    """Runs ``fn(progress_callback)`` in a background thread."""

    progress = QtCore.pyqtSignal(str)
    finished = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    @QtCore.pyqtSlot()
    def run(self) -> None:
        try:
            self.finished.emit(self.fn(self.progress.emit))
        except Exception as e:  # shown in a dialog, never raised into Qt
            self.failed.emit(f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}")


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, synchronous: bool = False):
        super().__init__()
        self.setWindowTitle("FSB Explorer — cup height from VL53L8CH CNH (Study 2 method)")
        self.resize(1700, 1050)
        self.setAcceptDrops(True)
        self.synchronous = synchronous
        self.settings = ViewerSettings()
        self.cache = ReferenceCache()
        self.rec = None
        self.res = None
        self.frame = 0
        self.zone = (0, 0)
        self._thread = None
        self._worker = None

        self.tabs = QtWidgets.QTabWidget()
        self.grid = ZoneGridView()
        self.maps = ZoneMapsView()
        self.geom = GeometryView()
        self.summary = SummaryView()
        self.tabs.addTab(self.grid, "Zone grid (histograms)")
        self.tabs.addTab(self.maps, "Zone maps")
        self.tabs.addTab(self.geom, "Geometry (side view)")
        self.tabs.addTab(self.summary, "Recording summary")
        self.setCentralWidget(self.tabs)

        self.explain = ExplainPanel()
        self.info = InfoPanel()
        self.params = ParamsPanel(self.settings)
        left = self.left_tabs = QtWidgets.QTabWidget()
        left.addTab(self.explain, "Explain")
        left.addTab(self.info, "Info")
        left.addTab(self.params, "Parameters")
        self.detail = ZoneDetailView()
        self.timeline = TimelineView()
        self._dock(left, "Walkthrough", QtCore.Qt.DockWidgetArea.LeftDockWidgetArea)
        self._dock(self.detail, "Selected zone", QtCore.Qt.DockWidgetArea.RightDockWidgetArea)
        self.timeline_dock = self._dock(self.timeline, "Timeline", QtCore.Qt.DockWidgetArea.BottomDockWidgetArea)
        self.resizeDocks([self.findChild(QtWidgets.QDockWidget, "Walkthrough")], [430],
                         QtCore.Qt.Orientation.Horizontal)
        self.resizeDocks([self.findChild(QtWidgets.QDockWidget, "Selected zone")], [470],
                         QtCore.Qt.Orientation.Horizontal)
        self.resizeDocks([self.findChild(QtWidgets.QDockWidget, "Timeline")], [330],
                         QtCore.Qt.Orientation.Vertical)

        for w in (self.grid, self.maps, self.geom):
            w.zoneClicked.connect(self.set_zone)
        for sig in (self.timeline.frameRequested, self.detail.frameClicked, self.explain.frameClicked):
            sig.connect(self.set_frame)
        self.params.rerunRequested.connect(self.rerun)
        self.tabs.currentChanged.connect(lambda _: self._refresh_views())

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._build_toolbar()
        self._build_menu()
        self.status = self.statusBar()
        self.status.showMessage("Open a .h5 recording (File ▸ Open, Ctrl+O, or drag & drop).")
        self._set_enabled(False)

    # ------------------------------------------------------------------ layout
    def _dock(self, widget, title, area):
        d = QtWidgets.QDockWidget(title, self)
        d.setObjectName(title)
        d.setWidget(widget)
        d.setFeatures(QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable
                      | QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self.addDockWidget(area, d)
        return d

    def _action(self, text, slot, shortcut=None, icon=None):
        a = QtGui.QAction(text, self)
        if icon is not None:
            a.setIcon(self.style().standardIcon(icon))
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
        a.triggered.connect(slot)
        return a

    def _build_toolbar(self) -> None:
        sp = QtWidgets.QStyle.StandardPixmap
        tb = self.addToolBar("Main")
        tb.setObjectName("Main")
        self.a_open = self._action("Open…", self.open_dialog, "Ctrl+O", sp.SP_DialogOpenButton)
        tb.addAction(self.a_open)
        tb.addSeparator()
        self.a_prev = self._action("◀", lambda: self.step(-1), "Left", sp.SP_MediaSeekBackward)
        self.a_play = self._action("Play", self.toggle_play, "Space", sp.SP_MediaPlay)
        self.a_next = self._action("▶", lambda: self.step(1), "Right", sp.SP_MediaSeekForward)
        for a in (self.a_prev, self.a_play, self.a_next):
            tb.addAction(a)
        self.speed = QtWidgets.QComboBox()
        self.speed.addItems(["0.25×", "0.5×", "1×", "2×"])
        self.speed.setCurrentIndex(1)
        self.speed.setToolTip("Playback speed relative to the recording frame rate")
        self.speed.currentIndexChanged.connect(self._update_timer)
        tb.addWidget(self.speed)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setMinimumWidth(350)
        self.slider.valueChanged.connect(self.set_frame)
        tb.addWidget(self.slider)
        self.frame_label = QtWidgets.QLabel("  frame –/–  ")
        tb.addWidget(self.frame_label)
        tb.addSeparator()
        self.a_abstain = self._action("Next uncertain", lambda: self.jump("uncertain"), "U")
        self.a_abstain.setToolTip("Jump to the next frame whose output is 'height uncertain' (U)")
        self.a_change = self._action("Next decision change", lambda: self.jump("change"), "C")
        self.a_change.setToolTip("Jump to the next frame where the highest zone or presence changes (C)")
        self.a_top = self._action("Select highest zone", self.select_top, "H")
        self.a_top.setToolTip("Select this frame's highest valid zone (H)")
        for a in (self.a_abstain, self.a_change, self.a_top):
            tb.addAction(a)
        tb.addSeparator()
        self.a_rerun = self._action("Re-run", lambda: self.rerun(self.params.settings()), "F5",
                                    sp.SP_BrowserReload)
        tb.addAction(self.a_rerun)

    def _build_menu(self) -> None:
        m = self.menuBar().addMenu("&File")
        m.addAction(self.a_open)
        self.a_export_frames = self._action("Export per-frame CSV…", self.export_frames)
        self.a_export_zones = self._action("Export zone fits CSV…", self.export_zones)
        self.a_export_png = self._action("Save screenshot (PNG)…", self.export_png, "Ctrl+S")
        for a in (self.a_export_frames, self.a_export_zones, self.a_export_png):
            m.addAction(a)
        m.addSeparator()
        m.addAction(self._action("Quit", self.close, "Ctrl+Q"))
        v = self.menuBar().addMenu("&View")
        for a in (self.a_prev, self.a_play, self.a_next, self.a_abstain, self.a_change, self.a_top):
            v.addAction(a)
        h = self.menuBar().addMenu("&Help")
        h.addAction(self._action("About the method", lambda: QtWidgets.QMessageBox.about(self, "FSB Explorer",
                                                                                          ABOUT)))

    def _set_enabled(self, on: bool) -> None:
        for a in (self.a_prev, self.a_play, self.a_next, self.a_abstain, self.a_change, self.a_top,
                  self.a_rerun, self.a_export_frames, self.a_export_zones, self.a_export_png):
            a.setEnabled(on)
        self.slider.setEnabled(on)

    # ------------------------------------------------------------------ running
    def open_dialog(self) -> None:
        start = str(RECORDINGS_DIR) if RECORDINGS_DIR.exists() else ""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open ToF recording", start, "HDF5 (*.h5 *.hdf5)")
        if path:
            self.open_file(path)

    def open_file(self, path) -> None:
        path = Path(path)
        settings = self.params.settings()

        def job(say):
            say(f"Loading {path.name}…")
            rec = load_any(path)
            return run_pipeline(rec, settings, self.cache, progress=say)

        self._start(job, keep_view=False)

    def rerun(self, settings: ViewerSettings) -> None:
        if self.rec is None:
            return
        rec = self.rec
        self._start(lambda say: run_pipeline(rec, settings, self.cache, progress=say), keep_view=True)

    def _start(self, job, keep_view: bool) -> None:
        if self._thread is not None:
            self.status.showMessage("Busy — please wait for the current run to finish.")
            return
        self.timer.stop()
        self._keep_view = keep_view
        if self.synchronous:
            try:
                self._done(job(self.status.showMessage))
            except Exception as e:
                self._failed(f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}")
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        self._set_enabled(False)
        self.a_open.setEnabled(False)
        self.params.run_btn.setEnabled(False)
        self._thread = QtCore.QThread(self)
        self._worker = Worker(job)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self.status.showMessage)
        self._worker.finished.connect(self._done)
        self._worker.failed.connect(self._failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._thread_finished)
        self._thread.start()

    def _thread_finished(self) -> None:
        QtWidgets.QApplication.restoreOverrideCursor()
        self.a_open.setEnabled(True)
        self.params.run_btn.setEnabled(True)
        self._set_enabled(self.res is not None)
        if self._worker is not None:
            self._worker.deleteLater()
        if self._thread is not None:
            self._thread.deleteLater()
        self._thread = self._worker = None

    def _failed(self, msg: str) -> None:
        self.status.showMessage("Failed — see dialog.")
        QtWidgets.QMessageBox.critical(self, "FSB Explorer", msg[:4000])

    def _done(self, res) -> None:
        keep = self._keep_view and self.res is not None and res.rec is self.rec
        self.res, self.rec = res, res.rec
        self.params.set_settings(res.settings)
        for w in (self.grid, self.maps, self.geom, self.summary, self.detail, self.timeline, self.explain,
                  self.info):
            w.set_result(res)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(res.n_frames - 1, 0))
        self.slider.blockSignals(False)
        if not keep:
            self.frame = 0
            first = np.flatnonzero(res.frames["top_row"].to_numpy() >= 0)
            if len(first):
                f0 = int(first[0])
                self.zone = (int(res.frames.loc[f0, "top_row"]), int(res.frames.loc[f0, "top_col"]))
            else:
                R, C = res.calib.far_mask.shape
                self.zone = (R // 2 - 1, C // 2 - 1)
        self.frame = min(self.frame, res.n_frames - 1)
        self._update_timer()
        self._set_enabled(res.n_frames > 0)
        warn = " ⚠ configuration mismatch with references (see Info)" if res.refs.warnings else ""
        diff = res.settings.differs_from_report()
        mod = f" · modified settings: {', '.join(diff)}" if diff else ""
        self.setWindowTitle(f"FSB Explorer — {res.rec.name}")
        self.status.showMessage(f"{res.rec.name}: {res.n_frames} frames · references {', '.join(res.refs.names)}"
                                f"{mod}{warn}")
        self.set_frame(self.frame, force=True)

    # ------------------------------------------------------------------ navigation
    def set_frame(self, frame: int, force: bool = False) -> None:
        if self.res is None:
            return
        frame = int(np.clip(frame, 0, self.res.n_frames - 1))
        if frame == self.frame and not force:
            return
        self.frame = frame
        if self.slider.value() != frame:
            self.slider.blockSignals(True)
            self.slider.setValue(frame)
            self.slider.blockSignals(False)
        self.frame_label.setText(f"  frame {frame}/{self.res.n_frames - 1} · t = {self.res.rec.t[frame]:.2f} s  ")
        self.timeline.set_frame(frame)
        self.explain.set_frame(frame)
        self._refresh_views()

    def set_zone(self, row: int, col: int) -> None:
        self.zone = (int(row), int(col))
        self._refresh_views()

    def _refresh_views(self) -> None:
        if self.res is None:
            return
        self.detail.set_frame(self.frame, self.zone)
        cur = self.tabs.currentWidget()
        if cur in (self.grid, self.maps, self.geom):
            cur.set_frame(self.frame, self.zone)
        for w in (self.grid, self.maps, self.geom):
            if w is not cur:
                w.frame, w.zone = self.frame, self.zone

    def step(self, delta: int) -> None:
        if self.res is not None:
            self.set_frame((self.frame + delta) % self.res.n_frames)

    def select_top(self) -> None:
        d = self.res.frames.loc[self.frame] if self.res is not None else None
        if d is not None and d["top_row"] >= 0:
            self.set_zone(int(d["top_row"]), int(d["top_col"]))

    def jump(self, kind: str) -> None:
        if self.res is None:
            return
        d = self.res.frames
        n = self.res.n_frames
        if kind == "uncertain":
            flag = (d["occupied"] & ~d["uq_present"]).to_numpy(bool)
        else:
            key = d["top_row"].astype(str) + "," + d["top_col"].astype(str) + "," + d["present"].astype(str)
            flag = np.r_[False, key.to_numpy()[1:] != key.to_numpy()[:-1]]
        order = (np.arange(1, n + 1) + self.frame) % n
        hits = order[flag[order]]
        if len(hits):
            self.set_frame(int(hits[0]))
        else:
            self.status.showMessage("No such frame in this recording.")

    def toggle_play(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
            self.a_play.setText("Play")
            self.a_play.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))
        elif self.res is not None:
            self._update_timer()
            self.timer.start()
            self.a_play.setText("Pause")
            self.a_play.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPause))

    def _update_timer(self) -> None:
        rate = self.res.frame_rate if self.res is not None else 15.0
        speed = [0.25, 0.5, 1.0, 2.0][self.speed.currentIndex()]
        self.timer.setInterval(int(1000 / max(rate * speed, 1e-3)))

    def _tick(self) -> None:
        self.step(1)

    # ------------------------------------------------------------------ export
    def _save_path(self, title: str, suffix: str, filt: str) -> Path | None:
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        default = EXPORT_DIR / f"{self.res.rec.name}_{suffix}"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, title, str(default), filt)
        return Path(path) if path else None

    def export_frames(self) -> None:
        p = self._save_path("Export per-frame CSV", "frames.csv", "CSV (*.csv)")
        if p:
            self.res.frames.assign(recording=self.res.rec.name).to_csv(p, index=False)
            self.status.showMessage(f"Wrote {p}")

    def export_zones(self) -> None:
        p = self._save_path("Export zone fits CSV", "zone_fits.csv", "CSV (*.csv)")
        if p:
            self.res.zone_fits.assign(recording=self.res.rec.name).to_csv(p, index=False)
            self.status.showMessage(f"Wrote {p}")

    def export_png(self) -> None:
        p = self._save_path("Save screenshot", f"frame{self.frame:03d}.png", "PNG (*.png)")
        if p:
            self.grab().save(str(p))
            self.status.showMessage(f"Wrote {p}")

    # ------------------------------------------------------------------ drag & drop
    def dragEnterEvent(self, ev):  # noqa: N802 (Qt API)
        if ev.mimeData().hasUrls() and any(u.toLocalFile().endswith((".h5", ".hdf5")) for u in ev.mimeData().urls()):
            ev.acceptProposedAction()

    def dropEvent(self, ev):  # noqa: N802 (Qt API)
        for u in ev.mimeData().urls():
            if u.toLocalFile().endswith((".h5", ".hdf5")):
                self.open_file(u.toLocalFile())
                break

    def closeEvent(self, ev):  # noqa: N802 (Qt API)
        self.timer.stop()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(10000)
        super().closeEvent(ev)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    app.setApplicationName("FSB Explorer")
    pg.setConfigOptions(antialias=True)
    win = MainWindow()
    win.show()
    if len(argv) > 1:
        win.open_file(argv[1])
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
