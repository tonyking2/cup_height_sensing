"""FSB Live: real-time vessel presence and rim height from the VL53L8CH over ZeroMQ V2 (PyQt6).

Same estimator and explanations as the file viewer (:mod:`cupheight.viewer.app`), fed by a live
:class:`~cupheight.live.engine.LiveSession`. An empty-tray capture (Tray tab) replaces the
``base_black_*`` references. Launch with ``python scripts/21_live_viewer.py [--host orangepi]``
(``--headless`` for console output).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from ..live.engine import LiveSession, TrayResult, live_settings
from ..live.headless import add_common_args
from ..live.protocol import endpoints
from ..live.tray import (DEFAULT_TRAY_FRAMES, MIN_TRAY_FRAMES, TRAY_DIR, config_signature, find_latest_tray,
                         save_tray_h5, signature_differences)
from .app import EXPORT_DIR, MainWindow
from .explain import BAD, NEUTRAL, OK, live_info_html
from .pipeline import FramePool, ViewerSettings
from .widgets.common import QtCore, QtGui, QtWidgets, ZoneMap, colorize, fmt_labels, html_browser, pg

STATE_COLORS = {"streaming": "#1a9850", "waiting_config": "#fdae61", "resolving": "#fdae61", "stalled": "#f46d43",
                "error": "#d73027", "disconnected": "#999999"}
LIVE_ABOUT = """<h3>FSB Live</h3>
<p>Receives VL53L8CH CNH frames from the sensor SBC (ZeroMQ V2: PUB 5555, REP 5556) and applies the
Study 2 recommended estimator in real time: χ² presence → FSB two-pulse fits → highest-cluster median →
1 s rolling upper quantile. An empty-tray capture (Tray tab) is the empty-scene reference.</p>
<p>Each frame is fitted on its own (worker processes), so live results do not depend on timing: replaying a
saved history in the file viewer with <i>fit_mode = each frame</i> and the tray capture as the empty
reference gives the same numbers (after the first second, whose windows included earlier frames).</p>"""


class Bridge(QtCore.QObject):
    """Thread-safe hand-over from session callbacks (worker threads) to the GUI thread."""

    event = QtCore.pyqtSignal(object)
    output = QtCore.pyqtSignal(object)
    tray = QtCore.pyqtSignal(object)
    tray_progress = QtCore.pyqtSignal(int, int)
    reference = QtCore.pyqtSignal(object, object)
    snapshot = QtCore.pyqtSignal(object)
    saved = QtCore.pyqtSignal(object)


class OutputHeader(QtWidgets.QFrame):
    """Large live output (No vessel / Height uncertain / ### mm) with details and a notice banner."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        lay = QtWidgets.QHBoxLayout(self)
        self.big = QtWidgets.QLabel("—")
        self.big.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.big.setMinimumWidth(330)
        lay.addWidget(self.big)
        col = QtWidgets.QVBoxLayout()
        self.detail = QtWidgets.QLabel("")
        self.detail.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.banner = QtWidgets.QLabel("")
        self.banner.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.banner.setWordWrap(True)
        col.addWidget(self.detail)
        col.addWidget(self.banner)
        lay.addLayout(col, 1)
        self.set_text("Not connected", NEUTRAL)

    def set_text(self, text: str, color: str) -> None:
        self.big.setText(f"<span style='font-size:30pt; font-weight:bold; color:{color}'>{text}</span>")


class TrayPanel(QtWidgets.QWidget):
    captureRequested = QtCore.pyqtSignal(int)
    loadRequested = QtCore.pyqtSignal()
    autoloadRequested = QtCore.pyqtSignal()

    def __init__(self, n_frames: int, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        form = QtWidgets.QFormLayout()
        self.n_frames = QtWidgets.QSpinBox()
        self.n_frames.setRange(MIN_TRAY_FRAMES, 2000)
        self.n_frames.setValue(n_frames)
        self.n_frames.setToolTip("Frames sampled for the empty-tray reference (the study used 2 × 77).")
        form.addRow("Frames per capture", self.n_frames)
        lay.addLayout(form)
        row = QtWidgets.QHBoxLayout()
        self.capture_btn = QtWidgets.QPushButton("Capture tray…")
        self.capture_btn.clicked.connect(lambda: self.captureRequested.emit(self.n_frames.value()))
        row.addWidget(self.capture_btn)
        b = QtWidgets.QPushButton("Load capture…")
        b.clicked.connect(self.loadRequested.emit)
        row.addWidget(b)
        b = QtWidgets.QPushButton("Latest matching")
        b.setToolTip("Load the newest accepted capture in data/tray_captures whose sensor configuration matches")
        b.clicked.connect(self.autoloadRequested.emit)
        row.addWidget(b)
        lay.addLayout(row)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setVisible(False)
        lay.addWidget(self.progress)
        self.text = html_browser()
        lay.addWidget(self.text, 1)
        self.text.setHtml("<p><b>No tray reference.</b></p><p>The estimator compares every frame with an "
                          "<i>empty-tray</i> reference. Remove any vessel, keep hands clear and press "
                          "<b>Capture tray…</b>. Captures are validated and saved to <code>data/tray_captures/"
                          "</code>; the newest matching one is loaded automatically next time.</p>")

    def show_reference(self, refs, info: dict, ref_diffs: list[str]) -> None:
        rep = info.get("report") or {}
        h = [f"<h3>Tray reference</h3><p>{refs.calib_source}</p>"]
        if info.get("path"):
            h.append(f"<p><small>{info['path']}</small></p>")
        if info.get("created"):
            age = (time.time() - float(info["created"])) / 60
            h.append(f"<p>Captured {time.strftime('%Y-%m-%d %H:%M', time.localtime(info['created']))} "
                     f"({age:.0f} min ago)</p>")
        cal = refs.calib
        h.append(f"<p>{refs.recs[0].n_frames} frames · tray depth {cal.tray_depth_mm:.1f} mm · "
                 f"{np.nanmean(refs.recs[0].temp_c):.0f} °C</p>")
        if rep:
            ok = rep.get("passed")
            h.append(f"<p>Validation: <b style='color:{OK if ok else BAD}'>{'passed' if ok else 'FAILED'}</b>"
                     + (" (accepted anyway)" if info.get("accepted_anyway") else "") + "</p><table>")
            for c in rep.get("checks", []):
                mark = "✓" if c["ok"] else ("✗" if c["severity"] == "fail" else "!")
                color = OK if c["ok"] else (BAD if c["severity"] == "fail" else "#b8860b")
                h.append(f"<tr><td style='color:{color}'><b>{mark}</b></td><td>{c['name']}</td>"
                         f"<td><b>{c['value']}</b></td></tr>")
            h.append("</table>")
        for d in ref_diffs:
            h.append(f"<p style='color:{BAD}'>⚠ live CONFIG differs: {d}</p>")
        self.text.setHtml("".join(h))


class TrayReviewDialog(QtWidgets.QDialog):
    """Shows the validation of a tray capture; ``choice`` ∈ accept, accept_anyway, retry, cancel."""

    def __init__(self, res: TrayResult, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tray capture review")
        self.resize(900, 620)
        self.choice = "cancel"
        rep = res.report
        lay = QtWidgets.QVBoxLayout(self)
        head = QtWidgets.QLabel(f"<h3 style='color:{OK if rep.passed else BAD}'>Tray capture "
                                f"{'passed' if rep.passed else 'FAILED'} — {rep.n_frames} frames</h3>")
        lay.addWidget(head)
        table = QtWidgets.QTableWidget(len(rep.checks), 4)
        table.setHorizontalHeaderLabels(["", "check", "value", "detail"])
        for i, c in enumerate(rep.checks):
            mark = "✓" if c.ok else ("✗" if c.severity == "fail" else "!")
            for j, txt in enumerate((mark, c.name, c.value, c.detail)):
                it = QtWidgets.QTableWidgetItem(txt)
                if j == 0:
                    it.setForeground(QtGui.QColor(OK if c.ok else (BAD if c.severity == "fail" else "#b8860b")))
                table.setItem(i, j, it)
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        table.verticalHeader().setVisible(False)
        lay.addWidget(table, 1)
        glw = pg.GraphicsLayoutWidget()
        glw.setMinimumHeight(260)
        R, C = rep.std_distance.shape if rep.std_distance is not None else (8, 8)
        if rep.std_distance is not None:
            m1 = ZoneMap(glw.addPlot(row=0, col=0), R, C, "Std-ranging distance (mm, median)")
            m1.set(colorize(rep.std_distance, "viridis", 150, 300), fmt_labels(rep.std_distance, "{:.0f}"))
            m2 = ZoneMap(glw.addPlot(row=0, col=1), R, C, "Residual from tray plane (mm, rows 1–4)")
            m2.set(colorize(np.abs(rep.plane_resid), "magma", 0, 20), fmt_labels(rep.plane_resid, "{:+.1f}"),
                   outline=np.abs(np.nan_to_num(rep.plane_resid)) > 6)
        lay.addWidget(glw)
        btns = QtWidgets.QHBoxLayout()
        for key, text, enabled in [("accept", "Accept", rep.passed), ("accept_anyway", "Accept anyway",
                                                                         not rep.passed),
                                   ("retry", "Retry", True), ("cancel", "Cancel", True)]:
            b = QtWidgets.QPushButton(text)
            b.setEnabled(enabled)
            b.clicked.connect(lambda _=False, k=key: self._choose(k))
            btns.addWidget(b)
        lay.addLayout(btns)

    def _choose(self, key: str) -> None:
        self.choice = key
        self.accept()


class LiveWindow(MainWindow):
    """Live variant of the FSB Explorer."""

    def __init__(self, host: str = "orangepi", pub_port: int = 5555, rep_port: int = 5556,
                 tray_frames: int = DEFAULT_TRAY_FRAMES, tray_path: Path | None = None, tray_dir: Path = TRAY_DIR,
                 history_s: float = 60.0, workers: int | None = None, refresh_hz: float = 10.0,
                 autoconnect: bool = True, settings_store: QtCore.QSettings | None = None):
        self._host0, self._pub0, self._rep0 = host, pub_port, rep_port
        super().__init__()
        self.setAcceptDrops(False)
        self.setWindowTitle("FSB Live — cup height from the VL53L8CH (Study 2 method, real time)")
        self.qsettings = settings_store or QtCore.QSettings("cupheight", "fsb_live")
        tray_frames = int(self.qsettings.value("tray_frames", tray_frames)) if settings_store is None and \
            tray_frames == DEFAULT_TRAY_FRAMES else tray_frames
        self.tray_path, self.tray_dir, self.history_s = tray_path, Path(tray_dir), history_s
        self.pool = FramePool(workers)
        self.bridge = Bridge()
        self.session: LiveSession | None = None
        self.paused = False
        self.pending = None
        self.new_since_pause = 0
        self.awaiting = False
        self._internal = False
        self._autoloaded = False
        self._summary_dirty = False
        self.ref_info: dict = {}
        self.tray_policy: str | None = None  # tests: "accept"/"accept_anyway" skips the review dialog
        self.last_row = None
        self.settings = live_settings()
        self.params.set_settings(self.settings)
        self.params.refs_box.hide()
        self.params.fit_mode.setEnabled(False)

        self.header = OutputHeader()
        tabs = self.takeCentralWidget()
        box = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.header)
        v.addWidget(tabs, 1)
        self.setCentralWidget(box)
        self.tabs.setTabText(self.tabs.indexOf(self.summary), "Session summary")

        self.tray_panel = TrayPanel(tray_frames)
        self.left_tabs.insertTab(0, self.tray_panel, "Tray")
        self.left_tabs.setCurrentWidget(self.explain)
        self.tray_panel.captureRequested.connect(self.capture_tray)
        self.tray_panel.loadRequested.connect(self.load_tray_dialog)
        self.tray_panel.autoloadRequested.connect(lambda: self.autoload_tray(force=True))
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        log_dock = self._dock(self.log, "Event log", QtCore.Qt.DockWidgetArea.BottomDockWidgetArea)
        self.tabifyDockWidget(self.timeline_dock, log_dock)
        self.timeline_dock.raise_()

        b = self.bridge
        b.event.connect(self._on_event)
        b.output.connect(self._on_output)
        b.tray.connect(self._on_tray)
        b.tray_progress.connect(self._on_tray_progress)
        b.reference.connect(self._on_reference)
        b.snapshot.connect(self._on_snapshot)
        b.saved.connect(lambda p: self._log("info", f"saved history: {p}"))
        self.tabs.currentChanged.connect(self._tab_changed)

        self.refresh_timer = QtCore.QTimer(self)
        self.refresh_timer.setInterval(int(1000 / max(refresh_hz, 0.5)))
        self.refresh_timer.timeout.connect(self._refresh_tick)
        self.refresh_timer.start()
        self.info_timer = QtCore.QTimer(self)
        self.info_timer.setInterval(1000)
        self.info_timer.timeout.connect(self._update_info)
        self.info_timer.start()
        self.status.showMessage("Not connected.")
        self._set_enabled(False)
        if autoconnect:
            QtCore.QTimer.singleShot(0, self.connect_sensor)

    # ------------------------------------------------------------------ toolbars / menus (override)
    def _build_toolbar(self) -> None:
        sp = QtWidgets.QStyle.StandardPixmap
        tb = self.addToolBar("Connection")
        tb.setObjectName("Connection")
        tb.addWidget(QtWidgets.QLabel(" Host "))
        self.host_edit = QtWidgets.QLineEdit(self._host0)
        self.host_edit.setFixedWidth(150)
        self.host_edit.setToolTip("Sensor SBC host name or IP (needs to resolve on this machine)")
        tb.addWidget(self.host_edit)
        tb.addWidget(QtWidgets.QLabel(" PUB "))
        self.pub_spin = QtWidgets.QSpinBox()
        self.pub_spin.setRange(1, 65535)
        self.pub_spin.setValue(self._pub0)
        tb.addWidget(self.pub_spin)
        tb.addWidget(QtWidgets.QLabel(" REP "))
        self.rep_spin = QtWidgets.QSpinBox()
        self.rep_spin.setRange(1, 65535)
        self.rep_spin.setValue(self._rep0)
        tb.addWidget(self.rep_spin)
        self.connect_btn = QtWidgets.QPushButton("Connect")
        self.connect_btn.clicked.connect(self.toggle_connection)
        tb.addWidget(self.connect_btn)
        self.light = QtWidgets.QLabel()
        tb.addWidget(self.light)
        self.stats_label = QtWidgets.QLabel()
        tb.addWidget(self.stats_label)
        self._set_light("disconnected")

        self.addToolBarBreak()
        tb = self.addToolBar("Playback")
        tb.setObjectName("Playback")
        self.a_play = self._action("Pause", self.toggle_play, "Space", sp.SP_MediaPause)
        self.a_play.setToolTip("Pause the display to inspect/scrub the history (acquisition continues) — Space")
        self.a_live = self._action("Go live", self.go_live, "L", sp.SP_MediaSkipForward)
        self.a_prev = self._action("◀", lambda: self.step(-1), "Left", sp.SP_MediaSeekBackward)
        self.a_next = self._action("▶", lambda: self.step(1), "Right", sp.SP_MediaSeekForward)
        for a in (self.a_play, self.a_live, self.a_prev, self.a_next):
            tb.addAction(a)
        self.speed = QtWidgets.QComboBox()  # unused in live mode (file playback speed)
        self.speed.addItems(["1×"])
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setMinimumWidth(350)
        self.slider.valueChanged.connect(self.set_frame)
        tb.addWidget(self.slider)
        self.frame_label = QtWidgets.QLabel("  frame –/–  ")
        tb.addWidget(self.frame_label)
        tb.addSeparator()
        self.a_abstain = self._action("Prev uncertain", lambda: self.jump("uncertain"), "U")
        self.a_change = self._action("Prev decision change", lambda: self.jump("change"), "C")
        self.a_top = self._action("Select highest zone", self.select_top, "H")
        for a in (self.a_abstain, self.a_change, self.a_top):
            tb.addAction(a)
        self.follow_top = QtWidgets.QCheckBox("Follow highest zone")
        self.follow_top.setChecked(True)
        self.follow_top.setToolTip("While live, the selected zone follows the frame's highest valid zone")
        tb.addWidget(self.follow_top)
        tb.addSeparator()
        self.a_rerun = self._action("Re-run", lambda: self.rerun(self.params.settings()), "F5", sp.SP_BrowserReload)
        tb.addAction(self.a_rerun)
        self.a_open = self._action("Open…", lambda: None)  # file viewer only

    def _build_menu(self) -> None:
        m = self.menuBar().addMenu("&File")
        self.a_save_hist = self._action("Save history as .h5…", self.save_history, "Ctrl+Shift+S")
        self.a_export_frames = self._action("Export per-frame CSV…", self.export_frames)
        self.a_export_zones = self._action("Export zone fits CSV…", self.export_zones)
        self.a_export_png = self._action("Save screenshot (PNG)…", self.export_png, "Ctrl+S")
        for a in (self.a_save_hist, self.a_export_frames, self.a_export_zones, self.a_export_png):
            m.addAction(a)
        m.addSeparator()
        m.addAction(self._action("Quit", self.close, "Ctrl+Q"))
        t = self.menuBar().addMenu("&Tray")
        t.addAction(self._action("Capture tray…", lambda: self.capture_tray(self.tray_panel.n_frames.value()),
                                 "Ctrl+T"))
        t.addAction(self._action("Load capture…", self.load_tray_dialog))
        t.addAction(self._action("Load latest matching capture", lambda: self.autoload_tray(force=True)))
        v = self.menuBar().addMenu("&View")
        for a in (self.a_play, self.a_live, self.a_prev, self.a_next, self.a_abstain, self.a_change, self.a_top):
            v.addAction(a)
        h = self.menuBar().addMenu("&Help")
        h.addAction(self._action("About", lambda: QtWidgets.QMessageBox.about(self, "FSB Live", LIVE_ABOUT)))

    def _set_enabled(self, on: bool) -> None:
        for a in (self.a_prev, self.a_play, self.a_next, self.a_abstain, self.a_change, self.a_top,
                  self.a_export_frames, self.a_export_zones, self.a_export_png):
            a.setEnabled(on)
        self.slider.setEnabled(on)
        if hasattr(self, "a_live"):
            self.a_live.setEnabled(on)

    # ------------------------------------------------------------------ connection
    def toggle_connection(self) -> None:
        if self.session is None:
            self.connect_sensor()
        else:
            self.disconnect_sensor()

    def connect_sensor(self) -> None:
        if self.session is not None:
            return
        host, pub, rep = self.host_edit.text().strip(), self.pub_spin.value(), self.rep_spin.value()
        b = self.bridge
        self.session = LiveSession(host, pub, rep, settings=self.settings, history_s=self.history_s, pool=self.pool,
                                   on_event=b.event.emit, on_output=b.output.emit, on_tray=b.tray.emit,
                                   on_tray_progress=b.tray_progress.emit, on_reference=b.reference.emit,
                                   on_snapshot=b.snapshot.emit)
        self.session.submit(self.pool.warm_up)
        if self.ref_info.get("refs") is not None:
            self.session.set_reference(self.ref_info["refs"], self.ref_info)
        self.session.start()
        self._autoloaded = False
        self.connect_btn.setText("Disconnect")
        for w in (self.host_edit, self.pub_spin, self.rep_spin):
            w.setEnabled(False)
        self._log("info", f"connecting to {' / '.join(endpoints(host, pub, rep))}")

    def disconnect_sensor(self) -> None:
        if self.session is None:
            return
        self.session.stop()
        self.session = None
        self.awaiting = False
        self.connect_btn.setText("Connect")
        for w in (self.host_edit, self.pub_spin, self.rep_spin):
            w.setEnabled(True)
        self._set_light("disconnected")
        self.header.set_text("Not connected", NEUTRAL)
        self._log("info", "disconnected")

    def _set_light(self, state: str) -> None:
        col = STATE_COLORS.get(state, "#999999")
        self.light.setText(f"&nbsp;<span style='color:{col}; font-size:14pt'>●</span> {state.replace('_', ' ')}&nbsp;")

    # ------------------------------------------------------------------ session callbacks (GUI thread)
    def _log(self, kind: str, msg: str) -> None:
        self.log.appendPlainText(f"{time.strftime('%H:%M:%S')}  {kind:8s} {msg}")

    def _on_event(self, ev) -> None:
        self._log(ev.kind, ev.message)
        if ev.kind == "state":
            self._set_light(ev.data.get("state", "error"))
            self.status.showMessage(ev.message)
        if ev.kind == "config":
            self.autoload_tray()

    def _on_output(self, rows) -> None:
        self.last_row = rows.iloc[-1]
        if self.paused:
            self.new_since_pause += len(rows)
            self._update_banner()
        self._update_header()

    def _update_header(self) -> None:
        ses = self.session
        if ses is None:
            return
        if ses.suspended:
            self.header.set_text("Tray capture required" if ses.engine.refs is None else "Suspended", NEUTRAL)
            self._update_banner()
            return
        r = self.last_row
        if r is None:
            self.header.set_text("Waiting for frames…", NEUTRAL)
            return
        if bool(r["uq_present"]):
            self.header.set_text(f"{r['H_out']:.1f} mm", OK)
        elif not bool(r["occupied"]):
            self.header.set_text("No vessel", NEUTRAL)
        else:
            self.header.set_text("Height uncertain", BAD)
        fsb = f"{r['H_fit']:.1f} mm, support {int(r['support'])}" if np.isfinite(r["H_fit"]) else "no surface"
        self.header.detail.setText(
            f"seq {int(r['sequence'])} · χ² changed zones {int(r['n_changed_zones'])} "
            f"({'occupied' if r['occupied'] else 'empty'}) · this frame FSB: {fsb} · "
            f"latency {r.get('latency_ms', np.nan):.0f} ms")
        self._update_banner()

    def _update_banner(self) -> None:
        ses = self.session
        msgs = []
        if ses is not None and ses.suspended:
            msgs.append(f"<b style='color:{BAD}'>{ses.suspended}</b>")
        if ses is not None and ses.capture is not None:
            msgs.append("<b>Capturing the empty tray — keep it clear…</b>")
        if self.paused:
            msgs.append(f"<b style='color:#b8860b'>Display paused</b> — {self.new_since_pause} new frames "
                        "(acquisition continues). Press <b>L</b> / Go live.")
        if ses is not None:
            sd = ses.study_differences()
            if sd:
                msgs.append(f"<span style='color:{BAD}'>⚠ sensor configuration differs from the study "
                            f"({len(sd)} items, see Info)</span>")
        self.header.banner.setText(" · ".join(msgs))

    def _on_tray_progress(self, n: int, total: int) -> None:
        p = self.tray_panel.progress
        p.setVisible(n < total)
        p.setRange(0, total)
        p.setValue(n)
        self._update_banner()

    def _on_tray(self, res: TrayResult) -> None:
        self.tray_panel.progress.setVisible(False)
        self.tray_panel.capture_btn.setEnabled(True)
        if res.error or res.report is None:
            self._log("tray", f"capture failed: {res.error}")
            if self.tray_policy is None:
                QtWidgets.QMessageBox.warning(self, "Tray capture", f"Capture failed: {res.error}")
            return
        self._log("tray", f"capture validated: {res.report.summary()}")
        choice = self.tray_policy
        if choice is None:
            dlg = TrayReviewDialog(res, self)
            dlg.exec()
            choice = dlg.choice
        if choice == "accept" and not res.report.passed:
            choice = "cancel"
        if choice in ("accept", "accept_anyway") and res.refs is not None:
            path = None
            try:
                path = save_tray_h5(res.frames, res.report, accepted_anyway=not res.report.passed,
                                    directory=self.tray_dir,
                                    session_info={"host": self.session.client.host if self.session else ""})
                self._log("tray", f"saved {path}")
            except Exception as e:  # noqa: BLE001
                self._log("error", f"could not save the capture: {e}")
            info = {"path": str(path) if path else "not saved", "report": res.report.to_dict(),
                    "accepted_anyway": not res.report.passed, "created": time.time()}
            if self.session is not None:
                self.session.set_reference(res.refs, info)
        elif choice == "retry":
            self.capture_tray(self.tray_panel.n_frames.value())

    def _on_reference(self, refs, info) -> None:
        self.ref_info = dict(info or {}, refs=refs)
        diffs = self.session.config_differences() if self.session else []
        self.tray_panel.show_reference(refs, self.ref_info, diffs)
        self._log("tray", f"reference in use: {refs.calib_source}")
        self._update_header()
        self._update_info(force=True)

    # ------------------------------------------------------------------ tray actions
    def capture_tray(self, n: int) -> None:
        if self.session is None or self.session.client.config is None:
            QtWidgets.QMessageBox.information(self, "Tray capture", "Connect to the sensor first.")
            return
        self.qsettings.setValue("tray_frames", int(n))
        rate = self.session.frame_rate()
        if self.tray_policy is None:
            ok = QtWidgets.QMessageBox.question(
                self, "Capture empty tray",
                f"Remove any vessel from the tray and keep hands clear.\n\nCapture {n} frames "
                f"(≈ {n / max(rate, 0.1):.1f} s at {rate:.0f} Hz)?")
            if ok != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        self.tray_panel.capture_btn.setEnabled(False)
        self.tray_panel.progress.setVisible(True)
        self.tray_panel.progress.setRange(0, n)
        self.tray_panel.progress.setValue(0)
        self.session.start_tray_capture(n)
        self._log("tray", f"capturing {n} frames")

    def load_tray_dialog(self) -> None:
        if self.session is None:
            QtWidgets.QMessageBox.information(self, "Tray", "Connect to the sensor first.")
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Tray capture / empty-tray recording",
                                                        str(self.tray_dir), "HDF5 (*.h5 *.hdf5)")
        if path:
            self.load_tray(Path(path))

    def load_tray(self, path: Path) -> None:
        cfg = self.session.client.config if self.session else None
        if cfg is not None:
            from ..io import load_recording_file

            try:
                sig = config_signature(load_recording_file(path).config)
            except Exception as e:  # noqa: BLE001
                QtWidgets.QMessageBox.warning(self, "Tray", f"Cannot read {path}: {e}")
                return
            diffs = signature_differences(config_signature(cfg.meta), sig, "live", "file")
            if diffs and self.tray_policy is None:
                q = QtWidgets.QMessageBox.question(self, "Tray", "The file's sensor configuration differs from the "
                                                   "live stream:\n\n" + "\n".join(diffs) + "\n\nUse it anyway?")
                if q != QtWidgets.QMessageBox.StandardButton.Yes:
                    return
        self.session.load_reference_file(path)
        self._log("tray", f"loading {path}")

    def autoload_tray(self, force: bool = False) -> None:
        ses = self.session
        if ses is None or ses.client.config is None or (self._autoloaded and not force):
            return
        if ses.engine.refs is not None and not force:
            return
        self._autoloaded = True
        if self.tray_path is not None and not force:
            self.load_tray(self.tray_path)
            return
        info = find_latest_tray(ses.client.config.meta, self.tray_dir)
        if info is None:
            self._log("tray", "no saved capture matches this sensor configuration — capture the tray")
            self.left_tabs.setCurrentWidget(self.tray_panel)
            return
        self._log("tray", f"auto-loading {info.path.name}")
        ses.load_reference_file(info.path)

    # ------------------------------------------------------------------ display
    def _refresh_tick(self) -> None:
        ses = self.session
        if ses is None:
            return
        st = ses.client.stats
        lat = self.last_row.get("latency_ms", np.nan) if self.last_row is not None else np.nan
        self.stats_label.setText(f" {st.rate_hz:4.1f} Hz · gaps {st.gap_events} ({st.frames_missing} lost) · "
                                 f"restarts {st.restarts} · latency {lat:.0f} ms · queue {ses.client.frames.qsize()} ")
        if not self.paused and not self.awaiting:
            self.awaiting = True
            ses.request_snapshot()
        if ses.suspended or ses.capture is not None:
            self._update_header()

    def _on_snapshot(self, res) -> None:
        self.awaiting = False
        if res is None or res.n_frames == 0:
            return
        if self.paused:
            self.pending = res
            return
        self._show(res)

    def _show(self, res) -> None:
        self.res, self.rec = res, res.rec
        self._internal = True
        try:
            for w in (self.grid, self.maps, self.geom, self.detail, self.timeline, self.explain):
                w.set_result(res)
            if self.tabs.currentWidget() is self.summary:
                self.summary.set_result(res)
            else:
                self._summary_dirty = True
            self.slider.blockSignals(True)
            self.slider.setRange(0, res.n_frames - 1)
            self.slider.blockSignals(False)
            last = res.n_frames - 1
            d = res.frames.iloc[last]
            if self.follow_top.isChecked() and d["top_row"] >= 0:
                self.zone = (int(d["top_row"]), int(d["top_col"]))
            self._set_enabled(True)
            MainWindow.set_frame(self, last, force=True)
        finally:
            self._internal = False

    def _tab_changed(self, _i: int) -> None:
        if self.tabs.currentWidget() is self.summary and self._summary_dirty and self.res is not None:
            self.summary.set_result(self.res)
            self._summary_dirty = False

    def _update_info(self, force: bool = False) -> None:
        ses = self.session
        if ses is None or (not force and not self.info.isVisible()):
            return
        cfg = ses.client.config
        self.info.text.setHtml(live_info_html(
            ses.client.host, endpoints(ses.client.host, ses.client.pub_port, ses.client.rep_port), ses.client.state,
            ses.client.stats, cfg.meta if cfg else None, ses.engine.refs, self.ref_info, ses.study_differences(),
            ses.config_differences(), ses.engine.settings, ses.suspended))

    # ------------------------------------------------------------------ pause / live
    def set_frame(self, frame: int, force: bool = False) -> None:
        if not self._internal and self.res is not None and not self.paused and int(frame) != self.res.n_frames - 1:
            self.pause()
        super().set_frame(frame, force)

    def toggle_play(self) -> None:
        if self.paused:
            self.go_live()
        else:
            self.pause()

    def pause(self) -> None:
        if self.paused:
            return
        self.paused = True
        self.new_since_pause = 0
        self.a_play.setText("Resume")
        self.a_play.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))
        self._update_banner()

    def go_live(self) -> None:
        self.paused = False
        self.a_play.setText("Pause")
        self.a_play.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPause))
        if self.pending is not None:
            res, self.pending = self.pending, None
            self._show(res)
        self._update_banner()
        if self.session is not None:
            self.awaiting = True
            self.session.request_snapshot()

    def jump(self, kind: str) -> None:
        """Search backwards from the current frame (live data grows at the end)."""
        if self.res is None:
            return
        d = self.res.frames
        if kind == "uncertain":
            flag = (d["occupied"] & ~d["uq_present"]).to_numpy(bool)
        else:
            key = d["top_row"].astype(str) + "," + d["top_col"].astype(str) + "," + d["present"].astype(str)
            flag = np.r_[False, key.to_numpy()[1:] != key.to_numpy()[:-1]]
        hits = np.flatnonzero(flag[: self.frame])
        if len(hits):
            self.set_frame(int(hits[-1]))
        else:
            self.status.showMessage("No such frame in the history.")

    # ------------------------------------------------------------------ settings / export
    def rerun(self, settings: ViewerSettings) -> None:
        self.settings = live_settings(settings)
        if self.session is not None:
            self.session.set_settings(self.settings)
            self._log("info", "settings changed: reprocessing the history")

    def _save_path(self, title: str, suffix: str, filt: str) -> Path | None:
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        default = EXPORT_DIR / f"live_{time.strftime('%Y%m%d_%H%M%S')}_{suffix}"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, title, str(default), filt)
        return Path(path) if path else None

    def save_history(self, path: Path | None = None) -> None:
        if self.session is None:
            return
        path = path or self._save_path("Save history", "history.h5", "HDF5 (*.h5)")
        if path:
            self.session.save_history(path, done=self.bridge.saved.emit)

    def closeEvent(self, ev):  # noqa: N802 (Qt API)
        self.refresh_timer.stop()
        self.info_timer.stop()
        self.disconnect_sensor()
        self.pool.shutdown()
        super().closeEvent(ev)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--headless" in argv:
        from ..live.headless import main as headless_main

        return headless_main(argv)
    p = argparse.ArgumentParser(description="FSB Live: real-time cup height from the VL53L8CH over ZMQ V2")
    add_common_args(p)
    p.add_argument("--headless", action="store_true", help="console output instead of the GUI (see --help there)")
    p.add_argument("--no-connect", action="store_true", help="do not connect at start-up")
    p.add_argument("--refresh-hz", type=float, default=10.0, help="GUI redraw rate (default: %(default)s)")
    a = p.parse_args(argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("FSB Live")
    win = LiveWindow(a.host, a.pub_port, a.rep_port, a.tray_frames, a.tray, a.tray_dir, a.history, a.workers,
                     a.refresh_hz, autoconnect=not a.no_connect)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
