"""Synchronised 8x8 heat maps of every per-zone quantity of the current frame."""

from __future__ import annotations

import numpy as np

from ..pipeline import FATE_CLUSTER, FATE_TOP, PipelineResult
from .common import (FATE_COLORS, FATE_SHORT, QtCore, QtWidgets, ZoneMap, auto_fmt, categorical, colorize,
                     fmt_labels, pg)

EXTRA_MAPS = [
    "In-cluster frequency over the recording (%)",
    "Pre-tray energy threshold",
    "Tray onset (bin)",
    "cos θ of zone centre",
    "Empty-scene peak",
    "Std ranging target status",
    "Two-pulse fit χ²",
    "Far mask (looks past tray)",
]


class ZoneMapsView(QtWidgets.QWidget):
    """Eight heat maps; the selected zone is boxed on all of them. Click a cell to select a zone."""

    zoneClicked = QtCore.pyqtSignal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Last map:"))
        self.extra = QtWidgets.QComboBox()
        self.extra.addItems(EXTRA_MAPS)
        self.extra.currentIndexChanged.connect(self.refresh)
        bar.addWidget(self.extra)
        bar.addStretch(1)
        lay.addLayout(bar)
        note = QtWidgets.QLabel(
            "<small>Black boxes mark zones passing that map's test (χ² &gt; threshold; pre-tray energy &gt; "
            "threshold; rim cluster); orange box = highest zone; magenta dashed = selected zone. Gray = not "
            "applicable / no value. [row, col] in native ST order.</small>")
        note.setWordWrap(True)
        lay.addWidget(note)
        self.glw = pg.GraphicsLayoutWidget()
        lay.addWidget(self.glw, 1)
        self.glw.scene().sigMouseClicked.connect(self._clicked)
        self.maps: list[ZoneMap] = []
        self.res: PipelineResult | None = None
        self.frame, self.zone = 0, (0, 0)

    def set_result(self, res: PipelineResult) -> None:
        self.res = res
        _, R, Cn, _ = res.rec.hist.shape
        if not self.maps or (self.maps[0].R, self.maps[0].C) != (R, Cn):
            self.glw.clear()
            self.maps = [ZoneMap(self.glw.addPlot(row=i // 4, col=i % 4), R, Cn) for i in range(8)]
        self.in_cluster = (res.fate >= FATE_CLUSTER).mean(0) * 100 if res.n_frames else np.zeros((R, Cn))
        self.refresh()

    def set_frame(self, frame: int, zone: tuple[int, int]) -> None:
        self.frame, self.zone = frame, zone
        self.refresh()

    def showEvent(self, ev):  # noqa: N802 (Qt API)
        super().showEvent(ev)
        self.refresh()

    def refresh(self) -> None:
        res = self.res
        if res is None or not self.maps or not self.isVisible():
            return
        f = min(self.frame, res.n_frames - 1)
        s = res.settings
        cal, rec = res.calib, res.rec
        R, Cn = cal.far_mask.shape
        far_ign = cal.far_mask if s.presence.exclude_far else np.zeros_like(cal.far_mask)
        m = self.maps
        top = res.fate[f] == FATE_TOP
        cluster = res.fate[f] >= FATE_CLUSTER

        chi = res.chi2[f]
        m[0].set(colorize(chi, "viridis", 0.3, 300, log=True, gray=far_ign), fmt_labels(chi, auto_fmt),
                 outline=res.changed[f], title=f"1 · Presence χ² (box: &gt; {s.presence.zone_chi2:g}); "
                 f"{int(res.changed[f].sum())} zones")

        ratio = res.pre_energy[f] / res.threshold
        m[1].set(colorize(ratio, "magma", 0.05, 30, log=True), fmt_labels(ratio, auto_fmt),
                 outline=ratio > 1, title=f"2 · Pre-tray energy ÷ threshold; {int((ratio > 1).sum())} candidates")

        fate = res.fate[f]
        m[2].set(categorical(fate, FATE_COLORS), [[FATE_SHORT[int(v)] for v in row] for row in fate],
                 outline2=top, title="3 · Zone fate (see legend in Zone grid)")

        hz = res.hz_map[f]
        lab = res.rec.label_height_mm
        hi = max(150.0, (lab + 30) if np.isfinite(lab) else 0)
        m[3].set(colorize(hz, "plasma", 0, hi), fmt_labels(hz, "{:.0f}"), outline=cluster, outline2=top,
                 title=f"4 · H<sub>z</sub> of valid surfaces (mm); frame H = {res.frames.loc[f, 'H_fit']:.1f}"
                 if np.isfinite(res.frames.loc[f, "H_fit"]) else "4 · H<sub>z</sub> of valid surfaces (mm)")

        a1 = np.full((R, Cn), np.nan)
        zf = res.zone_fits[res.zone_fits["frame"] == f]
        if len(zf):
            a1[zf["row"].to_numpy(int), zf["col"].to_numpy(int)] = zf["a1"].to_numpy()
        m[4].set(colorize(a1, "cividis", 1, 1000, log=True), fmt_labels(a1, auto_fmt),
                 outline=a1 >= s.fsb.min_amp, title=f"5 · Early-pulse amplitude a1 (box: ≥ {s.fsb.min_amp:g})")

        dist = np.where(rec.valid[f, ..., 0], rec.distance[f, ..., 0], np.nan)
        m[5].set(colorize(dist, "viridis", 150, 300), fmt_labels(dist, "{:.0f}"),
                 title="6 · Std ranging distance (mm, valid)")

        sig = rec.signal[f, ..., 0]
        m[6].set(colorize(sig, "inferno", 50, 10000, log=True), fmt_labels(sig, "{:.0f}"),
                 title="7 · Std signal (kcps/spad)")

        k = self.extra.currentIndex()
        if k == 0:
            v, rgba, fmt = self.in_cluster, colorize(self.in_cluster, "viridis", 0, 100), "{:.0f}"
        elif k == 1:
            v, rgba, fmt = res.threshold, colorize(res.threshold, "magma"), auto_fmt
        elif k == 2:
            v, rgba, fmt = res.tray_onset, colorize(res.tray_onset, "viridis"), "{:.2f}"
        elif k == 3:
            v, rgba, fmt = res.cosz, colorize(res.cosz, "viridis"), "{:.3f}"
        elif k == 4:
            v = cal.bg_hist.max(-1)
            rgba, fmt = colorize(v, "inferno", log=True, vmin=1, vmax=max(float(v.max()), 2.0)), auto_fmt
        elif k == 5:
            v = rec.status[f, ..., 0].astype(float)
            rgba, fmt = colorize(v, "viridis", 0, 13), "{:.0f}"
        elif k == 6:
            v = np.full((R, Cn), np.nan)
            if len(zf):
                v[zf["row"].to_numpy(int), zf["col"].to_numpy(int)] = zf["chi2"].to_numpy()
            rgba, fmt = colorize(v, "magma", log=True), auto_fmt
        else:
            v = cal.far_mask.astype(float)
            rgba, fmt = colorize(v, "cividis", 0, 1), "{:.0f}"
        m[7].set(rgba, fmt_labels(v, fmt), title=f"8 · {EXTRA_MAPS[k]}")
        for zm in m:
            zm.set_selected(*self.zone)

    def _clicked(self, ev) -> None:
        for zm in self.maps:
            cell = zm.cell_at(ev.scenePos())
            if cell is not None:
                self.zoneClicked.emit(*cell)
                return
