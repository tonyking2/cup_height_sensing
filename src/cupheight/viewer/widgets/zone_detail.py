"""Detail view of the selected zone: fit decomposition, residual, waterfall over frames and H_z over time."""

from __future__ import annotations

import numpy as np

from ..explain import zone_html
from ..pipeline import PipelineResult
from .common import C, QtCore, QtWidgets, brush, html_browser, pen, pg


class HeightAxis(pg.AxisItem):
    """Top axis: height above the tray of a surface whose pulse onset is at that bin (selected zone)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fn = None

    def tickStrings(self, values, scale, spacing):  # noqa: N802 (pyqtgraph API)
        if self.fn is None:
            return super().tickStrings(values, scale, spacing)
        return [f"{self.fn(v):.0f}" for v in values]


def signed_log(x: np.ndarray, s: float = 5.0) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x) / s)


class ZoneDetailView(QtWidgets.QWidget):
    """Everything about one zone; emits ``frameClicked`` when the waterfall / trace is clicked."""

    frameClicked = QtCore.pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        lay.addWidget(split)

        self.fit_w = pg.GraphicsLayoutWidget()
        self.top_axis = HeightAxis("top")
        self.pfit = self.fit_w.addPlot(row=0, col=0, axisItems={"top": self.top_axis})
        self.pfit.showAxis("top")
        self.pfit.setLabel("top", "height of a surface with onset here (mm)")
        self.pfit.setLabel("left", "CNH (decoded)")
        self.pfit.showGrid(x=True, y=True, alpha=0.2)
        self.legend = self.pfit.addLegend(offset=(-5, 5), labelTextSize="8pt")
        self.pres = self.fit_w.addPlot(row=1, col=0)
        self.pres.setLabel("left", "residual")
        self.pres.setLabel("bottom", "CNH bin (onset coordinate)")
        self.pres.setXLink(self.pfit)
        self.pres.showGrid(x=True, y=True, alpha=0.2)
        self.fit_w.ci.layout.setRowStretchFactor(0, 3)
        self.fit_w.ci.layout.setRowStretchFactor(1, 1)
        split.addWidget(self.fit_w)

        p = self.pfit
        self.region = pg.LinearRegionItem(values=(0, 1), movable=False, brush=brush("pre"), pen=pg.mkPen(None))
        self.region.setZValue(-10)
        p.addItem(self.region)
        self.err = pg.ErrorBarItem(beam=0.2, pen=pen((90, 90, 90), 1))
        p.addItem(self.err)
        self.c_meas = p.plot(name="measured ± σ (noise model)", pen=pen("measured", 2), symbol="o", symbolSize=5,
                             symbolBrush=brush("measured"))
        self.c_empty = p.plot(name="empty scene", pen=pen("empty", 1.5, True))
        self.c_templ = p.plot(name="g · empty template", pen=pen("template", 1.5))
        self.c_tray = p.plot(name="a2 · P(s2) tray-depth", pen=pen("tray", 1.5))
        self.c_early = p.plot(name="a1 · P(s1) early surface", pen=pen("early", 2.2))
        self.c_const = p.plot(name="constant c", pen=pen("const", 1, True))
        self.c_total = p.plot(name="total model", pen=pen("total", 2.2))
        self.l_tray = pg.InfiniteLine(angle=90, pen=pen("tray", 1.2, True), label="tray onset",
                                      labelOpts={"position": 0.92, "color": C["tray"]})
        self.l_limit = pg.InfiniteLine(angle=90, pen=pen((120, 120, 120), 1, True), label="onset limit",
                                       labelOpts={"position": 0.80, "color": (90, 90, 90)})
        self.l_s1 = pg.InfiniteLine(angle=90, pen=pen("early", 1.5), label="s1",
                                    labelOpts={"position": 0.68, "color": C["early"]})
        for it in (self.l_tray, self.l_limit, self.l_s1):
            p.addItem(it)
        self.c_resid = self.pres.plot(pen=pen("total", 1.5), symbol="o", symbolSize=4)
        self.pres.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pen((150, 150, 150), 1)))
        self.c_rsig_hi = self.pres.plot(pen=pen((180, 180, 180), 1, True))
        self.c_rsig_lo = self.pres.plot(pen=pen((180, 180, 180), 1, True))

        self.time_w = pg.GraphicsLayoutWidget()
        self.pwf = self.time_w.addPlot(row=0, col=0, title="Waterfall: this zone over all frames (signed log)")
        self.pwf.setLabel("bottom", "CNH bin")
        self.pwf.setLabel("left", "frame")
        self.pwf.invertY(True)
        self.wf_img = pg.ImageItem()
        self.wf_img.setLookupTable(pg.colormap.get("inferno").getLookupTable(0.0, 1.0, 256))
        self.pwf.addItem(self.wf_img)
        self.wf_s1 = self.pwf.plot(pen=None, symbol="o", symbolSize=4, symbolBrush=brush("early"),
                                   symbolPen=None)
        self.wf_s1_bad = self.pwf.plot(pen=None, symbol="x", symbolSize=5, symbolBrush=None,
                                       symbolPen=pen((200, 200, 255), 1))
        self.wf_tray = pg.InfiniteLine(angle=90, pen=pen((120, 170, 255), 1, True))
        self.pwf.addItem(self.wf_tray)
        self.wf_frame = pg.InfiniteLine(angle=0, pen=pen((0, 255, 0), 1.5))
        self.pwf.addItem(self.wf_frame)
        self.phz = self.time_w.addPlot(row=1, col=0, title="H<sub>z</sub> of this zone vs frame height")
        self.phz.setLabel("bottom", "time (s)")
        self.phz.setLabel("left", "height (mm)")
        self.phz.showGrid(x=True, y=True, alpha=0.2)
        self.phz.addLegend(offset=(-5, 5), labelTextSize="8pt")
        self.c_frameH = self.phz.plot(name="frame H (per frame, present)", pen=pen("frame", 1.2), connect="finite")
        self.c_zoneH = self.phz.plot(name="this zone H_z (valid)", pen=None, symbol="s", symbolSize=6,
                                     symbolBrush=brush("early"), symbolPen=None)
        self.l_label = pg.InfiniteLine(angle=0, pen=pen("label", 1.5, True), label="label",
                                       labelOpts={"position": 0.05, "color": C["label"]})
        self.phz.addItem(self.l_label)
        self.l_time = pg.InfiniteLine(angle=90, pen=pen("marker", 1.2))
        self.phz.addItem(self.l_time)
        self.time_w.ci.layout.setRowStretchFactor(0, 3)
        self.time_w.ci.layout.setRowStretchFactor(1, 2)
        self.time_w.scene().sigMouseClicked.connect(self._clicked)
        split.addWidget(self.time_w)

        self.text = html_browser()
        split.addWidget(self.text)
        split.setSizes([380, 330, 260])

        self.res: PipelineResult | None = None
        self.frame, self.zone = 0, (0, 0)
        self._zone_shown: tuple | None = None

    def set_result(self, res: PipelineResult) -> None:
        self.res = res
        self._zone_shown = None
        lab = res.rec.label_height_mm
        self.l_label.setVisible(bool(np.isfinite(lab) and lab > 0))
        if np.isfinite(lab):
            self.l_label.setValue(lab)
        self.c_frameH.setData(res.rec.t, res.frames["H_fit"].where(res.frames["present"]).to_numpy())

    def set_frame(self, frame: int, zone: tuple[int, int]) -> None:
        self.frame, self.zone = frame, tuple(zone)
        self.refresh()

    def refresh(self) -> None:
        res = self.res
        if res is None:
            return
        f, (r, c) = min(self.frame, res.n_frames - 1), self.zone
        if self._zone_shown != (r, c):
            self._update_zone_static(r, c)
        cur = res.zone_curves(f, r, c)
        x = cur["bins"] + 0.5
        self.c_meas.setData(x, cur["measured"])
        self.err.setData(x=x, y=cur["measured"], height=2 * cur["sigma"])
        self.c_empty.setData(x, cur["empty"])
        fitted = "total" in cur
        for curve, key in ((self.c_templ, "template"), (self.c_tray, "tray"), (self.c_early, "early"),
                           (self.c_const, "const"), (self.c_total, "total")):
            curve.setVisible(fitted)
            if fitted:
                curve.setData(x, cur[key])
        self.l_s1.setVisible(fitted)
        self.c_resid.setVisible(fitted)
        self.c_rsig_hi.setVisible(fitted)
        self.c_rsig_lo.setVisible(fitted)
        z = res.zone_fit(f, r, c)
        if fitted:
            self.l_s1.setValue(float(z["s1"]))
            self.l_s1.label.setFormat(f"s1 → {z['H_z']:.1f} mm" + ("" if z["valid"] else " (rejected)"))
            self.c_resid.setData(x, cur["residual"])
            self.c_rsig_hi.setData(x, cur["sigma"])
            self.c_rsig_lo.setData(x, -cur["sigma"])
        self.pfit.setTitle(f"Zone ({r},{c}), frame {f}: two-pulse fit decomposition", size="9pt")
        self.wf_frame.setValue(f + 0.5)
        self.l_time.setValue(float(res.rec.t[f]))
        self.text.setHtml(zone_html(res, f, r, c))
        self.pfit.enableAutoRange(axis="y")

    def _update_zone_static(self, r: int, c: int) -> None:
        res = self.res
        cal = res.calib
        self._zone_shown = (r, c)
        B = res.rec.hist.shape[-1]
        first = int(np.argmax(~res.pre_mask[r, c]))
        self.region.setRegion((0, first))
        self.l_tray.setValue(float(res.tray_onset[r, c]))
        self.l_limit.setValue(float(res.tray_onset[r, c] - res.settings.fsb.onset_margin))
        off, cosz, D = cal.zone_onset_offset[r, c], res.cosz[r, c], cal.tray_depth_mm
        self.top_axis.fn = lambda v: D - cal.range_from_onset(v - off) * cosz
        self.top_axis.picture = None
        self.top_axis.update()
        self.pfit.setXRange(0, B, padding=0.01)
        wf = signed_log(res.rec.hist[:, r, c, :])
        self.wf_img.setImage(wf, autoLevels=False, levels=(float(wf.min()), float(max(wf.max(), wf.min() + 1e-6))))
        self.wf_tray.setValue(float(res.tray_onset[r, c]))
        zf = res.zone_fits
        g = zf[(zf["row"] == r) & (zf["col"] == c)] if len(zf) else zf
        ok = g["valid"].astype(bool).to_numpy() if len(g) else np.zeros(0, bool)
        fr = g["frame"].to_numpy(float) + 0.5 if len(g) else np.zeros(0)
        s1 = g["s1"].to_numpy(float) if len(g) else np.zeros(0)
        self.wf_s1.setData(s1[ok], fr[ok])
        self.wf_s1_bad.setData(s1[~ok], fr[~ok])
        self.pwf.setXRange(0, B, padding=0)
        self.pwf.setYRange(0, res.n_frames, padding=0)
        hz = res.hz_map[:, r, c]
        ok_h = np.isfinite(hz)
        self.c_zoneH.setData(res.rec.t[ok_h], hz[ok_h])

    def _clicked(self, ev) -> None:
        res = self.res
        if res is None:
            return
        pos = ev.scenePos()
        if self.pwf.getViewBox().sceneBoundingRect().contains(pos):
            y = self.pwf.getViewBox().mapSceneToView(pos).y()
            self.frameClicked.emit(int(np.clip(np.floor(y), 0, res.n_frames - 1)))
        elif self.phz.getViewBox().sceneBoundingRect().contains(pos):
            t = self.phz.getViewBox().mapSceneToView(pos).x()
            self.frameClicked.emit(int(np.argmin(np.abs(res.rec.t - t))))
