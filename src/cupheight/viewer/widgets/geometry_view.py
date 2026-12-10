"""Side-view cross-section: how slant range along each zone's ray becomes a height above the tray."""

from __future__ import annotations

import numpy as np

from ..pipeline import FATE_CLUSTER, PipelineResult
from ..xsection import cross_section
from .common import C, FATE_COLORS, QtCore, QtWidgets, brush, pen, pg


class GeometryView(QtWidgets.QWidget):
    zoneClicked = QtCore.pyqtSignal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Cross-section through the selected zone:"))
        self.axis = QtWidgets.QComboBox()
        self.axis.addItems(["along its row (columns vary)", "along its column (rows vary)"])
        self.axis.currentIndexChanged.connect(self.refresh)
        bar.addWidget(self.axis)
        self.show_arcs = QtWidgets.QCheckBox("Bin iso-range arcs")
        self.show_arcs.setChecked(True)
        self.show_arcs.toggled.connect(self.refresh)
        bar.addWidget(self.show_arcs)
        bar.addStretch(1)
        lay.addLayout(bar)
        note = QtWidgets.QLabel(
            "<small>Sensor at top; tray at height 0. Gray lines: zone boundaries; dotted: zone-centre rays; "
            "thin arcs: equal slant range (CNH bin onsets, bin index labelled). Each fitted zone's earliest "
            "surface is drawn at its slant range along the centre ray; its height is "
            "H<sub>z</sub> = D − range·cos θ. Filled = valid, hollow = rejected; colour = zone fate. "
            "Projected view of a slightly tilted plane for off-centre rows/columns; tray tilt ignored.</small>")
        note.setWordWrap(True)
        lay.addWidget(note)
        self.pw = pg.PlotWidget()
        lay.addWidget(self.pw, 1)
        p = self.pw.getPlotItem()
        p.setAspectLocked(True)
        p.setLabel("bottom", "lateral offset from sensor nadir (mm)")
        p.setLabel("left", "height above tray (mm)")
        p.showGrid(x=True, y=True, alpha=0.15)
        p.addLegend(offset=(5, 5), labelTextSize="8pt")
        self.plot = p
        self.pw.scene().sigMouseClicked.connect(self._clicked)
        self.res: PipelineResult | None = None
        self.frame, self.zone = 0, (0, 0)
        self._items: list = []
        self._pts: list = []

    def set_result(self, res: PipelineResult) -> None:
        self.res = res
        self.refresh()

    def set_frame(self, frame: int, zone: tuple[int, int]) -> None:
        self.frame, self.zone = frame, tuple(zone)
        self.refresh()

    def showEvent(self, ev):  # noqa: N802 (Qt API)
        super().showEvent(ev)
        self.refresh()

    def _add(self, item):
        self.plot.addItem(item)
        self._items.append(item)
        return item

    def refresh(self) -> None:
        res = self.res
        if res is None or not self.isVisible():
            return
        for it in self._items:
            self.plot.removeItem(it)
        self._items = []
        if self.plot.legend is not None:
            self.plot.legend.clear()
        f = min(self.frame, res.n_frames - 1)
        r, c = self.zone
        axis = "row" if self.axis.currentIndex() == 0 else "col"
        xs = cross_section(res, f, axis, r if axis == "row" else c)
        D = xs["D"]
        sel_k = c if axis == "row" else r

        self._add(pg.PlotDataItem([xs["edge_x"][0] * 1.15, xs["edge_x"][-1] * 1.15], [0, 0],
                                  pen=pen((140, 81, 10), 3), name="tray (D = %.0f mm below sensor)" % D))
        for i, x in enumerate(xs["edge_x"]):
            self._add(pg.PlotDataItem([0, x], [D, 0], pen=pen((170, 170, 170), 1)))
        for k, x in enumerate(xs["centre_x"]):
            w = 2.0 if k == sel_k else 1.0
            col = (255, 0, 255) if k == sel_k else (120, 120, 120)
            self._add(pg.PlotDataItem([0, x], [D, 0], pen=pen(col, w, dash=True)))
            lab = pg.TextItem(str(k), anchor=(0.5, 0), color=col)
            lab.setPos(x, -3)
            self._add(lab)
        if self.show_arcs.isChecked():
            for b, x, y in xs["arcs"]:
                ok = y >= -5
                self._add(pg.PlotDataItem(x[ok], y[ok], pen=pen((200, 200, 230), 1)))
                t = pg.TextItem(f"{b}", anchor=(0, 0.5), color=(150, 150, 200))
                j = int(np.flatnonzero(ok)[-1]) if ok.any() else len(x) - 1
                t.setPos(x[j], y[j])
                self._add(t)
        sensor = pg.ScatterPlotItem([0], [D], symbol="t", size=16, brush=brush((40, 40, 40)), name="sensor")
        self._add(sensor)

        lab = res.rec.label_height_mm
        if np.isfinite(lab) and lab > 0:
            self._add(pg.InfiniteLine(pos=lab, angle=0, pen=pen("label", 1.5, True), label=f"label {lab:.0f} mm",
                                      labelOpts={"position": 0.05, "color": C["label"]}))
        Hf = res.frames.loc[f, "H_fit"]
        if np.isfinite(Hf):
            self._add(pg.InfiniteLine(pos=Hf, angle=0, pen=pen("frame", 1.5), label=f"frame H {Hf:.1f} mm",
                                      labelOpts={"position": 0.95, "color": C["frame"]}))
        Ho = res.frames.loc[f, "H_out"]
        if np.isfinite(Ho):
            self._add(pg.InfiniteLine(pos=Ho, angle=0, pen=pen("uq", 2), label=f"output {Ho:.1f} mm",
                                      labelOpts={"position": 0.80, "color": C["uq"]}))

        self._pts = xs["points"]
        for pt in self._pts:
            col = FATE_COLORS[pt["fate"]]
            sym = "star" if pt["fate"] > FATE_CLUSTER else "o"
            br = brush(col) if pt["valid"] else None
            self._add(pg.ScatterPlotItem([pt["x"]], [pt["y"]], symbol=sym, size=14 if sym == "star" else 10,
                                         brush=br, pen=pen((0, 0, 0) if pt["valid"] else col, 1.5)))
            if pt["k"] == sel_k:
                self._add(pg.PlotDataItem([0, pt["x"]], [D, pt["y"]], pen=pen("early", 2.5)))
                self._add(pg.PlotDataItem([pt["x"], pt["x"]], [pt["y"], 0], pen=pen("early", 1.5, dash=True)))
                t = pg.TextItem(html=(f"<div style='background-color:rgba(255,255,255,200)'>"
                                      f"range {pt['range']:.1f} mm<br>cos θ {pt['cos']:.4f}<br>"
                                      f"H<sub>z</sub> = {D:.1f} − {pt['range']:.1f}×{pt['cos']:.4f}"
                                      f" = <b>{pt['H_z']:.1f} mm</b></div>"), anchor=(0, 1))
                t.setPos(pt["x"] + 4, pt["y"] + 4)
                self._add(t)
        self.plot.setTitle(f"Frame {f}: {'row' if axis == 'row' else 'column'} "
                           f"{r if axis == 'row' else c}; {len(self._pts)} fitted zones in this section",
                           size="9pt")

    def _clicked(self, ev) -> None:
        if self.res is None or not self._pts:
            return
        vb = self.plot.getViewBox()
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        p = vb.mapSceneToView(ev.scenePos())
        d = [np.hypot(pt["x"] - p.x(), pt["y"] - p.y()) for pt in self._pts]
        i = int(np.argmin(d))
        if d[i] < 15:
            self.zoneClicked.emit(self._pts[i]["row"], self._pts[i]["col"])
