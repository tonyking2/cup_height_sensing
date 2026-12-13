"""Side panels: step-by-step explanation, file info, recording summary and editable parameters."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np

from ...fsb import FSBConfig
from ...presence import PresenceConfig
from ..explain import frame_steps, headline, info_html, steps_html, summary_html
from ..pipeline import (FATE_CLUSTER, FATE_REJECTED, PipelineResult, TemporalConfig, ViewerSettings,
                        default_reference_paths)
from .common import C, QtCore, QtWidgets, ZoneMap, brush, colorize, fmt_labels, html_browser, pen, pg

TOOLTIPS = {
    "pre_frac": "Pre-tray bins: empty-scene profile below this fraction of its peak.",
    "min_pre_energy": "Minimum positive pre-tray residual energy (vs the empty scene) to fit a zone.",
    "empty_k": "Per-zone threshold = max(min_pre_energy, empty_k × largest empty-frame residual energy).",
    "min_amp": "Minimum fitted early-pulse amplitude a1 for a valid surface.",
    "onset_margin": "The early onset must precede the zone's tray onset by at least this many bins.",
    "h_min": "Ignore surfaces lower than this (mm).",
    "h_max": "Ignore surfaces higher than this (mm).",
    "agree_mm": "Zones within this many mm of the highest valid zone form the rim cluster.",
    "min_support": "Minimum number of zones in the cluster.",
    "single_zone_snr": "Extra SNR requirement when only one zone supports (0 = off).",
    "top_k": "Frame height = median of the top-k heights of the cluster (99 = whole cluster).",
    "use_template": "Model fixed empty-scene structure (e.g. row-0 wall) with a scaled template.",
    "walk_coef": "Amplitude-dependent onset correction (bins per ln amplitude); 0 = label-free default.",
    "walk_ref_amp": "Reference amplitude of the walk correction.",
    "frac_sys": "Fractional systematic error added to the empty-scene histogram variance.",
    "zone_chi2": "Per-zone reduced χ² above which a zone counts as changed.",
    "min_zones": "Frame is occupied if at least this many zones changed.",
    "exclude_far": "Ignore zones that look past the tray (hands appear there).",
    "uq_window_s": "Trailing window of the upper-quantile output (s).",
    "uq_q": "Quantile of present-frame heights in the window.",
    "uq_min_frac": "Abstain if fewer than this fraction of the window's frames are present.",
    "settled_window_s": "Window of the settled (median) output (s).",
    "settled_spread_mm": "Settled output abstains if the window IQR exceeds this (mm).",
}


class ExplainPanel(QtWidgets.QWidget):
    """Headline output, numbered walkthrough and the current upper-quantile window."""

    frameClicked = QtCore.pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        self.head = QtWidgets.QLabel("Open a recording (File ▸ Open)")
        self.head.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.head.setStyleSheet("font-size: 15pt; padding: 4px;")
        lay.addWidget(self.head)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        lay.addWidget(split, 1)
        self.text = html_browser()
        split.addWidget(self.text)
        self.pw = pg.PlotWidget(title="Heights in the current window")
        p = self.pw.getPlotItem()
        p.setLabel("bottom", "frame")
        p.setLabel("left", "frame H (mm)")
        p.showGrid(x=True, y=True, alpha=0.2)
        self.c_in = pg.ScatterPlotItem(size=8, brush=brush("frame"), pen=None)
        self.c_out = pg.ScatterPlotItem(size=8, brush=None, pen=pen((170, 170, 170), 1.2))
        p.addItem(self.c_in)
        p.addItem(self.c_out)
        self.l_q = pg.InfiniteLine(angle=0, pen=pen("uq", 2.5), label="q = {value:.1f} mm",
                                   labelOpts={"position": 0.15, "color": C["uq"]})
        self.l_med = pg.InfiniteLine(angle=0, pen=pen((90, 90, 90), 1, True), label="median {value:.1f}",
                                     labelOpts={"position": 0.85, "color": (90, 90, 90)})
        self.l_cur = pg.InfiniteLine(angle=90, pen=pen("marker", 1.5))
        for it in (self.l_q, self.l_med, self.l_cur):
            p.addItem(it)
        self.pw.scene().sigMouseClicked.connect(self._clicked)
        split.addWidget(self.pw)
        split.setSizes([520, 220])
        self.res: PipelineResult | None = None

    def set_result(self, res: PipelineResult) -> None:
        self.res = res

    def set_frame(self, frame: int) -> None:
        res = self.res
        if res is None:
            return
        txt, col = headline(res, frame)
        t = res.rec.t[frame]
        self.head.setText(f"<span style='color:{col}'><b>{txt}</b></span> "
                          f"<span style='font-size:10pt;color:#555'>frame {frame} · t = {t:.2f} s</span>")
        self.text.setHtml(steps_html(frame_steps(res, frame)))
        w = res.window_info(frame)
        H = res.frames["H_fit"].to_numpy(float)
        pres = res.frames["present"].to_numpy(bool)
        fr = w["frames"]
        pin = fr[pres[fr]]
        pout = fr[~pres[fr] & np.isfinite(H[fr])]
        self.c_in.setData(pin.astype(float), H[pin])
        self.c_out.setData(pout.astype(float), H[pout])
        q = w["quantile"]
        self.l_q.setVisible(bool(np.isfinite(q)))
        self.l_med.setVisible(len(w["heights"]) > 0)
        if np.isfinite(q):
            self.l_q.setValue(q)
            self.l_med.setValue(float(np.median(w["heights"])))
        self.l_cur.setValue(frame)
        if len(fr):
            self.pw.getPlotItem().setXRange(fr[0] - 0.5, fr[-1] + 0.5, padding=0.02)
        self.pw.getPlotItem().enableAutoRange(axis="y")

    def _clicked(self, ev) -> None:
        if self.res is None:
            return
        vb = self.pw.getPlotItem().getViewBox()
        if vb.sceneBoundingRect().contains(ev.scenePos()):
            x = vb.mapSceneToView(ev.scenePos()).x()
            self.frameClicked.emit(int(np.clip(round(x), 0, self.res.n_frames - 1)))


class InfoPanel(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        self.text = html_browser()
        lay.addWidget(self.text)
        self.text.setHtml("<p>No recording loaded.</p>")

    def set_result(self, res: PipelineResult) -> None:
        self.text.setHtml(info_html(res))


class SummaryView(QtWidgets.QWidget):
    """Recording-level metrics and distributions."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        lay.addWidget(split)
        self.text = html_browser()
        split.addWidget(self.text)
        self.glw = pg.GraphicsLayoutWidget()
        split.addWidget(self.glw)
        split.setSizes([380, 820])
        self.phist = self.glw.addPlot(row=0, col=0, title="Per-frame FSB height (present frames)")
        self.phist.setLabel("bottom", "height (mm)")
        self.phist.setLabel("left", "frames")
        self.psup = self.glw.addPlot(row=0, col=1, title="Cluster support (zones per frame)")
        self.psup.setLabel("bottom", "zones in rim cluster")
        self.pmap = self.glw.addPlot(row=1, col=0, title="How often each zone is in the rim cluster (%)")
        self.pmap2 = self.glw.addPlot(row=1, col=1, title="How often each zone is fitted but rejected (%)")
        self.map = self.map2 = None
        self._items: list = []

    def set_result(self, res: PipelineResult) -> None:
        self.text.setHtml(summary_html(res))
        for p, it in self._items:
            p.removeItem(it)
        self._items = []
        d = res.frames
        H = d.loc[d["present"], "H_fit"].dropna().to_numpy()
        if len(H):
            lo, hi = np.floor(H.min()) - 1, np.ceil(H.max()) + 1
            y, x = np.histogram(H, bins=np.arange(lo, hi + 1, 1.0))
            self._add(self.phist, pg.PlotDataItem(x, y, stepMode="center", fillLevel=0, brush=(49, 130, 189, 120),
                                                  pen=pen("frame", 1)))
        for key, col, name in [("H_out", "uq", "output median"), ("H_fit", "frame", "per-frame median")]:
            v = d.loc[d["uq_present"] if key == "H_out" else d["present"], key].dropna()
            if len(v):
                self._add(self.phist, pg.InfiniteLine(pos=float(v.median()), angle=90, pen=pen(col, 2),
                                                      label=f"{name} {v.median():.1f}",
                                                      labelOpts={"position": 0.9, "color": C[col]}))
        lab = res.rec.label_height_mm
        if np.isfinite(lab) and lab > 0:
            self._add(self.phist, pg.InfiniteLine(pos=lab, angle=90, pen=pen("label", 2, True),
                                                  label=f"label {lab:.0f}",
                                                  labelOpts={"position": 0.7, "color": C["label"]}))
        sup = d["support"].to_numpy(int)
        if len(sup):
            cnt = np.bincount(sup)
            self._add(self.psup, pg.BarGraphItem(x=np.arange(len(cnt)), height=cnt, width=0.8,
                                                 brush=(49, 130, 189)))
        _, R, Cn, _ = res.rec.hist.shape
        if self.map is None:
            self.map = ZoneMap(self.pmap, R, Cn, "How often each zone is in the rim cluster (%)")
            self.map2 = ZoneMap(self.pmap2, R, Cn, "How often each zone is fitted but rejected (%)")
        n = max(res.n_frames, 1)
        inc = (res.fate >= FATE_CLUSTER).sum(0) / n * 100
        rej = (res.fate == FATE_REJECTED).sum(0) / n * 100
        self.map.set(colorize(inc, "viridis", 0, 100), fmt_labels(inc, "{:.0f}"))
        self.map2.set(colorize(rej, "magma", 0, 100), fmt_labels(rej, "{:.0f}"))

    def _add(self, p, it):
        p.addItem(it)
        self._items.append((p, it))


class ParamsPanel(QtWidgets.QWidget):
    """Editable algorithm parameters, empty references and calibration source."""

    rerunRequested = QtCore.pyqtSignal(object)

    def __init__(self, settings: ViewerSettings, parent=None):
        super().__init__(parent)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(2, 2, 2, 2)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll, 1)
        inner = QtWidgets.QWidget()
        scroll.setWidget(inner)
        lay = QtWidgets.QVBoxLayout(inner)
        self.widgets: dict[str, dict[str, QtWidgets.QWidget]] = {}
        for key, title, cfg in [("fsb", "FSB (first significant return)", settings.fsb),
                                ("presence", "Presence (χ² vs empty)", settings.presence),
                                ("temporal", "Temporal outputs", settings.temporal)]:
            box = QtWidgets.QGroupBox(title)
            form = QtWidgets.QFormLayout(box)
            self.widgets[key] = {}
            for fdef in fields(cfg):
                if fdef.name == "device":
                    continue
                w = self._make_widget(getattr(cfg, fdef.name))
                w.setToolTip(TOOLTIPS.get(fdef.name, ""))
                lab = QtWidgets.QLabel(fdef.name)
                lab.setToolTip(TOOLTIPS.get(fdef.name, ""))
                form.addRow(lab, w)
                self.widgets[key][fdef.name] = w
            lay.addWidget(box)

        box = QtWidgets.QGroupBox("FSB fit batching")
        f = QtWidgets.QFormLayout(box)
        self.fit_mode = QtWidgets.QComboBox()
        self.fit_mode.addItem("whole recording (as in the report)", "recording")
        self.fit_mode.addItem("each frame separately (as in the live viewer)", "frame")
        self.fit_mode.setCurrentIndex(max(self.fit_mode.findData(settings.fit_mode), 0))
        self.fit_mode.setToolTip("The library fit solves all zones of a batch jointly, so results depend slightly "
                                 "on batching. Live processing fits every frame on its own; choose that here to "
                                 "replay a live session exactly.")
        f.addRow("fit_mode", self.fit_mode)
        lay.addWidget(box)

        box = self.refs_box = QtWidgets.QGroupBox("Empty-scene references and calibration")
        v = QtWidgets.QVBoxLayout(box)
        self.refs_label = QtWidgets.QLabel()
        self.refs_label.setWordWrap(True)
        v.addWidget(self.refs_label)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Choose empty recordings…")
        b.clicked.connect(self._choose_refs)
        row.addWidget(b)
        b = QtWidgets.QPushButton("Default (base_black_*)")
        b.clicked.connect(self._default_refs)
        row.addWidget(b)
        v.addLayout(row)
        self.calib_combo = QtWidgets.QComboBox()
        self.calib_combo.addItems(["Build calibration from the references (as in the report)",
                                   "Load saved calibration (.npz)…"])
        self.calib_combo.activated.connect(self._calib_choice)
        v.addWidget(self.calib_combo)
        lay.addWidget(box)
        lay.addStretch(1)

        btns = QtWidgets.QHBoxLayout()
        self.reset_btn = QtWidgets.QPushButton("Reset to report defaults")
        self.reset_btn.clicked.connect(self.reset)
        self.run_btn = QtWidgets.QPushButton("Re-run")
        self.run_btn.setDefault(True)
        self.run_btn.clicked.connect(lambda: self.rerunRequested.emit(self.settings()))
        btns.addWidget(self.reset_btn)
        btns.addWidget(self.run_btn)
        outer.addLayout(btns)
        self.reference_paths = list(settings.reference_paths)
        self.calib_path = settings.calib_path
        self._update_refs_label()

    @staticmethod
    def _make_widget(value) -> QtWidgets.QWidget:
        if isinstance(value, bool):
            w = QtWidgets.QCheckBox()
            w.setChecked(value)
        elif isinstance(value, int):
            w = QtWidgets.QSpinBox()
            w.setRange(0, 100000)
            w.setValue(value)
        else:
            w = QtWidgets.QDoubleSpinBox()
            w.setDecimals(3)
            w.setRange(-1e6, 1e6)
            w.setSingleStep(max(abs(float(value)) * 0.1, 0.01))
            w.setValue(float(value))
        return w

    @staticmethod
    def _read(w):
        if isinstance(w, QtWidgets.QCheckBox):
            return w.isChecked()
        return w.value()

    @staticmethod
    def _write(w, value) -> None:
        if isinstance(w, QtWidgets.QCheckBox):
            w.setChecked(bool(value))
        elif isinstance(w, QtWidgets.QSpinBox):
            w.setValue(int(value))
        else:
            w.setValue(float(value))

    def settings(self) -> ViewerSettings:
        vals = {k: {n: self._read(w) for n, w in ws.items()} for k, ws in self.widgets.items()}
        return ViewerSettings(fsb=FSBConfig(**vals["fsb"]), presence=PresenceConfig(**vals["presence"]),
                              temporal=TemporalConfig(**vals["temporal"]),
                              reference_paths=list(self.reference_paths), calib_path=self.calib_path,
                              fit_mode=self.fit_mode.currentData())

    def set_settings(self, s: ViewerSettings) -> None:
        for key, cfg in (("fsb", s.fsb), ("presence", s.presence), ("temporal", s.temporal)):
            for n, w in self.widgets[key].items():
                self._write(w, getattr(cfg, n))
        self.reference_paths = list(s.reference_paths)
        self.calib_path = s.calib_path
        self.fit_mode.setCurrentIndex(max(self.fit_mode.findData(s.fit_mode), 0))
        self.calib_combo.setCurrentIndex(0 if s.calib_path is None else 1)
        self._update_refs_label()

    def reset(self) -> None:
        self.set_settings(ViewerSettings())

    def _update_refs_label(self) -> None:
        names = ", ".join(Path(p).name for p in self.reference_paths) or "<b>none</b>"
        cal = "built from references" if self.calib_path is None else Path(self.calib_path).name
        self.refs_label.setText(f"References: {names}<br>Calibration: {cal}<br><small>If the opened file is one "
                                "of the references it is excluded automatically (leave-one-out).</small>")

    def _choose_refs(self) -> None:
        start = str(Path(self.reference_paths[0]).parent) if self.reference_paths else ""
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Empty-tray recordings", start,
                                                          "HDF5 (*.h5 *.hdf5)")
        if paths:
            self.reference_paths = [Path(p) for p in paths]
            self._update_refs_label()

    def _default_refs(self) -> None:
        self.reference_paths = default_reference_paths()
        self._update_refs_label()

    def _calib_choice(self, idx: int) -> None:
        if idx == 0:
            self.calib_path = None
        else:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Saved calibration", "", "NumPy (*.npz)")
            if path:
                self.calib_path = Path(path)
            else:
                self.calib_combo.setCurrentIndex(0 if self.calib_path is None else 1)
        self._update_refs_label()
