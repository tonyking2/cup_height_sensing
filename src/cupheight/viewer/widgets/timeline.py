"""Timeline of the whole recording: per-frame heights, temporal outputs, presence and abstention."""

from __future__ import annotations

import numpy as np

from ..pipeline import PipelineResult
from .common import C, QtCore, QtGui, QtWidgets, pen, pg

STATE_ROWS = ["χ² occupied", "FSB surface", "output reported"]


class TimelineView(QtWidgets.QWidget):
    """Click or drag the red marker to change frame."""

    frameRequested = QtCore.pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        bar = QtWidgets.QHBoxLayout()
        self.toggles = {}
        for key, text, on in [("frame", "Per-frame FSB H", True), ("uq", "Output: upper quantile (recommended)", True),
                              ("settled", "FSB settled 0.5 s", True), ("b1", "B1 standard ranging", True),
                              ("label", "Label", True)]:
            cb = QtWidgets.QCheckBox(text)
            cb.setChecked(on)
            cb.toggled.connect(self._apply_toggles)
            bar.addWidget(cb)
            self.toggles[key] = cb
        bar.addStretch(1)
        lay.addLayout(bar)

        self.glw = pg.GraphicsLayoutWidget()
        lay.addWidget(self.glw, 1)
        self.ph = self.glw.addPlot(row=0, col=0)
        self.ph.setLabel("left", "height (mm)")
        self.ph.showGrid(x=True, y=True, alpha=0.2)
        self.ph.addLegend(offset=(5, 5), labelTextSize="8pt", colCount=3)
        self.pc = self.glw.addPlot(row=1, col=0)
        self.pc.setLabel("left", "zones")
        self.pc.showGrid(x=True, y=True, alpha=0.2)
        self.pc.addLegend(offset=(5, 5), labelTextSize="8pt", colCount=3)
        self.ps = self.glw.addPlot(row=2, col=0)
        self.ps.setLabel("bottom", "time (s)")
        self.ps.invertY(True)
        self.ps.setMouseEnabled(x=True, y=False)
        self.ps.getAxis("left").setTicks([[(i + 0.5, s) for i, s in enumerate(STATE_ROWS)]])
        self.ps.getAxis("left").setWidth(110)
        self.ph.getAxis("left").setWidth(110)
        self.pc.getAxis("left").setWidth(110)
        for p in (self.pc, self.ps):
            p.setXLink(self.ph)
        lo = self.glw.ci.layout
        lo.setRowStretchFactor(0, 5)
        lo.setRowStretchFactor(1, 2)
        lo.setRowStretchFactor(2, 1)

        self.win_region = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(230, 85, 13, 35), pen=pg.mkPen(None))
        self.win_region.setZValue(-10)
        self.ph.addItem(self.win_region)
        self.c_frame = pg.ScatterPlotItem(size=6, pen=None, name="per-frame FSB H (colour = support)")
        self.ph.addItem(self.c_frame)
        self.c_gated = pg.ScatterPlotItem(size=6, pen=pen((160, 160, 160), 1), brush=None,
                                          name="surface found but gated / not present")
        self.ph.addItem(self.c_gated)
        self.c_uq = self.ph.plot(name="output: upper quantile", pen=pen("uq", 3), connect="finite")
        self.c_settled = self.ph.plot(name="settled 0.5 s", pen=pen("settled", 2), connect="finite")
        self.c_b1 = self.ph.plot(name="B1 std ranging", pen=pen("b1", 1.5, True), connect="finite")
        self.l_label = pg.InfiniteLine(angle=0, pen=pen("label", 1.5, True), label="label {value:.0f} mm",
                                       labelOpts={"position": 0.02, "color": C["label"]})
        self.ph.addItem(self.l_label)
        self.c_changed = self.pc.plot(name="χ² changed zones", pen=pen((90, 90, 90), 1.5), stepMode=None)
        self.c_cand = self.pc.plot(name="pre-tray candidates", pen=pen("early", 1.5))
        self.c_support = self.pc.plot(name="cluster support", pen=pen("frame", 2))
        self.l_minz = pg.InfiniteLine(angle=0, pen=pen((90, 90, 90), 1, True), label="min zones",
                                      labelOpts={"position": 0.98, "color": (90, 90, 90)})
        self.pc.addItem(self.l_minz)
        self.strip = pg.ImageItem()
        self.ps.addItem(self.strip)

        self.markers = []
        for p in (self.ph, self.pc, self.ps):
            m = pg.InfiniteLine(angle=90, movable=(p is self.ph), pen=pen("marker", 2),
                                hoverPen=pen("marker", 3.5))
            p.addItem(m)
            self.markers.append(m)
        self.markers[0].sigDragged.connect(self._dragged)
        self.glw.scene().sigMouseClicked.connect(self._clicked)
        self.res: PipelineResult | None = None

    def set_result(self, res: PipelineResult) -> None:
        self.res = res
        d, t = res.frames, res.rec.t
        pres = d["present"].to_numpy(bool)
        found = d["fsb_found"].to_numpy(bool)
        H = d["H_fit"].to_numpy(float)
        sup = d["support"].to_numpy(int)
        cm = pg.colormap.get("viridis")
        smax = max(int(sup.max()) if len(sup) else 1, 2)
        cols = cm.map(np.clip(sup / smax, 0, 1), mode="qcolor") if len(sup) else []
        self.c_frame.setData(x=t[pres], y=H[pres], brush=[cols[i] for i in np.flatnonzero(pres)])
        g = found & ~pres
        self.c_gated.setData(x=t[g], y=H[g])
        self.c_uq.setData(t, d["H_out"].to_numpy(float))
        st = d["H_settled"].where(d["settled_present"].astype(bool)).to_numpy(float)
        self.c_settled.setData(t, st)
        self.c_b1.setData(t, np.where(d["b1_present"].to_numpy(bool), d["H_b1"].to_numpy(float), np.nan))
        lab = res.rec.label_height_mm
        self.has_label = bool(np.isfinite(lab) and lab > 0)
        if np.isfinite(lab):
            self.l_label.setValue(lab)
        self.c_changed.setData(t, d["n_changed_zones"].to_numpy(float))
        self.c_cand.setData(t, d["n_candidates"].to_numpy(float))
        self.c_support.setData(t, sup.astype(float))
        self.l_minz.setValue(res.settings.presence.min_zones)

        states = np.stack([d["occupied"].to_numpy(bool), found, d["uq_present"].to_numpy(bool)])
        rgba = np.zeros((*states.shape, 4), np.ubyte)
        rgba[states] = (26, 152, 80, 255)
        rgba[~states] = (235, 160, 150, 255)
        self.strip.setImage(rgba, levels=(0, 255), autoLevels=False)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 1 / 15
        tr = QtGui.QTransform()
        tr.translate(float(t[0]) - dt / 2, 0)
        tr.scale(dt, 1)
        self.strip.setTransform(tr)
        self.ps.setYRange(0, len(STATE_ROWS), padding=0)
        self.ph.setXRange(float(t[0]) - dt, float(t[-1]) + dt, padding=0)
        finite = np.concatenate([H[np.isfinite(H)], d["H_out"].dropna().to_numpy(), [lab] if self.has_label else []])
        if len(finite):
            self.ph.setYRange(max(0.0, float(finite.min()) - 15), float(finite.max()) + 15)
        else:
            self.ph.setYRange(0, 150)
        self._apply_toggles()

    def _apply_toggles(self) -> None:
        self.c_frame.setVisible(self.toggles["frame"].isChecked())
        self.c_gated.setVisible(self.toggles["frame"].isChecked())
        self.c_uq.setVisible(self.toggles["uq"].isChecked())
        self.c_settled.setVisible(self.toggles["settled"].isChecked())
        self.c_b1.setVisible(self.toggles["b1"].isChecked())
        self.l_label.setVisible(self.toggles["label"].isChecked() and getattr(self, "has_label", False))

    def set_frame(self, frame: int) -> None:
        res = self.res
        if res is None:
            return
        t = res.rec.t
        for m in self.markers:
            m.blockSignals(True)
            m.setValue(float(t[frame]))
            m.blockSignals(False)
        self.win_region.setRegion((float(t[frame]) - res.settings.temporal.uq_window_s, float(t[frame])))

    def _nearest(self, x: float) -> int:
        return int(np.argmin(np.abs(self.res.rec.t - x)))

    def _dragged(self, line) -> None:
        if self.res is not None:
            self.frameRequested.emit(self._nearest(line.value()))

    def _clicked(self, ev) -> None:
        if self.res is None:
            return
        pos = ev.scenePos()
        for p in (self.ph, self.pc, self.ps):
            vb = p.getViewBox()
            if vb.sceneBoundingRect().contains(pos):
                self.frameRequested.emit(self._nearest(vb.mapSceneToView(pos).x()))
                return
