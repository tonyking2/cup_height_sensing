"""8x8 small-multiple grid of the current frame's CNH histograms, coloured by each zone's fate."""

from __future__ import annotations

import numpy as np

from ..explain import fate_legend_html
from ..pipeline import FATE_NAMES, FATE_TOP, PipelineResult
from .common import FATE_COLORS, QtCore, QtWidgets, brush, pen, pg, tint


class ZoneGridView(QtWidgets.QWidget):
    """All zones of one frame: measured histogram, empty scene, pre-tray bins, fitted model."""

    zoneClicked = QtCore.pyqtSignal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        bar = QtWidgets.QHBoxLayout()
        self.shared = QtWidgets.QCheckBox("Shared y-scale")
        self.show_fit = QtWidgets.QCheckBox("Show fitted model")
        self.show_fit.setChecked(True)
        self.show_empty = QtWidgets.QCheckBox("Show empty scene")
        self.show_empty.setChecked(True)
        for w in (self.shared, self.show_fit, self.show_empty):
            bar.addWidget(w)
            w.toggled.connect(self.refresh)
        bar.addStretch(1)
        lay.addLayout(bar)
        self.legend = QtWidgets.QLabel()
        self.legend.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.legend.setWordWrap(True)
        self.legend.setText(
            fate_legend_html(FATE_COLORS) + "<br><small>Black: measured CNH · gray dashed: empty scene · "
            "yellow band: pre-tray bins · green: fitted model · red: early pulse (surface above the tray) · "
            "blue dotted: tray onset. Title: [row,col] and H<sub>z</sub> of valid zones.</small>")
        lay.addWidget(self.legend)
        self.glw = pg.GraphicsLayoutWidget()
        self.glw.ci.layout.setSpacing(1)
        lay.addWidget(self.glw, 1)
        self.glw.scene().sigMouseClicked.connect(self._clicked)
        self.res: PipelineResult | None = None
        self.cells: dict[tuple[int, int], dict] = {}
        self._shape: tuple | None = None
        self.frame, self.zone = 0, (0, 0)

    def set_result(self, res: PipelineResult) -> None:
        self.res = res
        _, R, Cn, B = res.rec.hist.shape
        edges = np.arange(B + 1, dtype=float)
        if self._shape != (R, Cn, B):  # build the 8x8 layout once; later results only update data
            self._shape = (R, Cn, B)
            self.glw.clear()
            self.cells = {}
            for r in range(R):
                for c in range(Cn):
                    p = self.glw.addPlot(row=r, col=c)
                    p.hideAxis("left")
                    p.hideAxis("bottom")
                    p.setMouseEnabled(x=False, y=False)
                    p.hideButtons()
                    p.setMenuEnabled(False)
                    p.setXRange(0, B, padding=0)
                    region = pg.LinearRegionItem(values=(0, 1), movable=False, brush=brush("pre"),
                                                 pen=pg.mkPen(None))
                    region.setZValue(-10)
                    p.addItem(region)
                    onset = pg.InfiniteLine(pos=0.0, angle=90, pen=pen("tray", 1.0, dash=True))
                    p.addItem(onset)
                    self.cells[(r, c)] = {
                        "plot": p, "region": region, "onset": onset,
                        "empty": p.plot(stepMode="center", pen=pen("empty", 1, True)),
                        "meas": p.plot(stepMode="center", pen=pen("measured", 1.3)),
                        "total": p.plot(pen=pen("total", 1.4)),
                        "early": p.plot(pen=pen("early", 1.4)),
                    }
        for (r, c), cell in self.cells.items():
            cell["region"].setRegion((0, int(np.argmax(~res.pre_mask[r, c]))))
            cell["onset"].setValue(float(res.tray_onset[r, c]))
            cell["empty"].setData(edges, res.calib.bg_hist[r, c], stepMode="center")
        self.refresh()

    def set_frame(self, frame: int, zone: tuple[int, int]) -> None:
        self.frame, self.zone = frame, zone
        self.refresh()

    def refresh(self) -> None:
        res = self.res
        if res is None or not self.cells or not self.isVisible():
            return
        f = min(self.frame, res.n_frames - 1)
        H = res.rec.hist[f]
        bins = np.arange(H.shape[-1], dtype=float) + 0.5
        edges = np.arange(H.shape[-1] + 1, dtype=float)
        zf = res.zone_fits[res.zone_fits["frame"] == f].set_index(["row", "col"]) if len(res.zone_fits) else None
        top_all = max(float(H.max()), float(res.calib.bg_hist.max())) * 1.08 + 1
        for (r, c), cell in self.cells.items():
            p = cell["plot"]
            h = H[r, c]
            cell["meas"].setData(edges, h, stepMode="center")
            cell["empty"].setVisible(self.show_empty.isChecked())
            ymax = max(float(h.max()), float(res.calib.bg_hist[r, c].max()) if self.show_empty.isChecked() else 0)
            fitted = zf is not None and (r, c) in zf.index
            if fitted and self.show_fit.isChecked():
                cur = res.zone_curves(f, r, c)
                cell["total"].setData(bins, cur["total"])
                cell["early"].setData(bins, cur["early"])
                cell["total"].setVisible(True)
                cell["early"].setVisible(True)
                ymax = max(ymax, float(cur["total"].max()))
            else:
                cell["total"].setVisible(False)
                cell["early"].setVisible(False)
            p.setYRange(min(-1.0, float(h.min())), top_all if self.shared.isChecked() else ymax * 1.08 + 1,
                        padding=0)
            fate = int(res.fate[f, r, c])
            vb = p.getViewBox()
            vb.setBackgroundColor(tint(FATE_COLORS[fate], 0.35))
            sel = (r, c) == tuple(self.zone)
            width = 4 if sel else (3 if fate == FATE_TOP else 2)
            vb.setBorder(pg.mkPen((255, 0, 255) if sel else FATE_COLORS[fate], width=width))
            hz = res.hz_map[f, r, c]
            title = f"{r},{c}" + (f"  {hz:.0f} mm" if np.isfinite(hz) else "")
            p.setTitle(title, size="7pt")
            p.setToolTip(f"[{r},{c}] {FATE_NAMES[fate]}")

    def showEvent(self, ev):  # noqa: N802 (Qt API)
        super().showEvent(ev)
        self.refresh()

    def _clicked(self, ev) -> None:
        pos = ev.scenePos()
        for (r, c), cell in self.cells.items():
            if cell["plot"].getViewBox().sceneBoundingRect().contains(pos):
                self.zoneClicked.emit(r, c)
                return
