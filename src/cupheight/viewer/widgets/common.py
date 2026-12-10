"""Shared Qt/pyqtgraph setup, colours and the reusable 8x8 zone-map plot."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets  # noqa: F401  (imported before pyqtgraph so it binds to PyQt6)

import pyqtgraph as pg  # isort: skip

from ..pipeline import (FATE_CHANGED, FATE_CLUSTER, FATE_FAR, FATE_QUIET, FATE_REJECTED, FATE_SURFACE,
                        FATE_TOP)

pg.setConfigOptions(antialias=True, background="w", foreground="k", imageAxisOrder="row-major")

FATE_COLORS = {
    FATE_FAR: (170, 170, 170), FATE_QUIET: (242, 242, 242), FATE_CHANGED: (253, 212, 158),
    FATE_REJECTED: (194, 165, 207), FATE_SURFACE: (158, 202, 225), FATE_CLUSTER: (49, 130, 189),
    FATE_TOP: (230, 85, 13),
}
FATE_SHORT = {FATE_FAR: "far", FATE_QUIET: "·", FATE_CHANGED: "χ²", FATE_REJECTED: "✗", FATE_SURFACE: "S",
              FATE_CLUSTER: "C", FATE_TOP: "★"}
C = {  # line colours
    "measured": (20, 20, 20), "empty": (130, 130, 130), "early": (215, 48, 39), "tray": (69, 117, 180),
    "template": (140, 81, 10), "const": (150, 150, 150), "total": (27, 158, 119), "pre": (255, 230, 120, 70),
    "uq": (230, 85, 13), "settled": (117, 107, 177), "b1": (120, 120, 120), "frame": (49, 130, 189),
    "label": (26, 152, 80), "marker": (200, 0, 0),
}
NAN_RGB = (215, 215, 215)


def pen(key_or_rgb, width: float = 1.5, dash: bool = False) -> QtGui.QPen:
    col = C[key_or_rgb] if isinstance(key_or_rgb, str) else key_or_rgb
    p = pg.mkPen(col, width=width)
    if dash:
        p.setStyle(QtCore.Qt.PenStyle.DashLine)
    return p


def brush(key_or_rgb) -> QtGui.QBrush:
    return pg.mkBrush(C[key_or_rgb] if isinstance(key_or_rgb, str) else key_or_rgb)


def text_color(rgb) -> tuple[int, int, int]:
    r, g, b = (int(v) for v in rgb[:3])
    return (0, 0, 0) if 0.299 * r + 0.587 * g + 0.114 * b > 140 else (255, 255, 255)


def tint(rgb, amount: float = 0.45) -> QtGui.QColor:
    """Blend ``rgb`` with white (``amount`` = share of the colour)."""
    r, g, b = (int(255 - amount * (255 - v)) for v in rgb[:3])
    return QtGui.QColor(r, g, b)


def colorize(values: np.ndarray, cmap: str = "viridis", vmin: float | None = None, vmax: float | None = None,
             log: bool = False, gray: np.ndarray | None = None) -> np.ndarray:
    """(R,C) values -> (R,C,4) uint8 RGBA; NaN (and ``gray`` cells) are light gray."""
    v = np.asarray(values, dtype=float)
    if log:
        v = np.log10(np.clip(v, 1e-3, None))
        vmin = None if vmin is None else float(np.log10(max(vmin, 1e-3)))
        vmax = None if vmax is None else float(np.log10(max(vmax, 1e-3)))
    fin = np.isfinite(v)
    lo = vmin if vmin is not None else (float(np.nanmin(v)) if fin.any() else 0.0)
    hi = vmax if vmax is not None else (float(np.nanmax(v)) if fin.any() else 1.0)
    x = np.clip((np.where(fin, v, lo) - lo) / max(hi - lo, 1e-9), 0, 1)
    rgba = np.asarray(pg.colormap.get(cmap).map(x.ravel(), mode="byte"), dtype=np.ubyte)
    rgba = rgba.reshape(*v.shape, rgba.shape[-1])
    if rgba.shape[-1] == 3:
        rgba = np.concatenate([rgba, np.full((*v.shape, 1), 255, np.ubyte)], -1)
    bad = ~fin if gray is None else (~fin | gray)
    rgba[bad] = (*NAN_RGB, 255)
    return np.ascontiguousarray(rgba)


def categorical(codes: np.ndarray, colors: dict[int, tuple]) -> np.ndarray:
    """(R,C) integer codes -> (R,C,4) uint8 RGBA."""
    out = np.zeros((*codes.shape, 4), np.ubyte)
    for k, rgb in colors.items():
        out[codes == k] = (*rgb[:3], 255)
    return out


def rect_path(cells, inset: float = 0.06) -> tuple[np.ndarray, np.ndarray]:
    """Polyline (NaN-separated) outlining zone cells given as (row, col) pairs."""
    xs, ys = [], []
    for r, c in cells:
        a, b = c + inset, c + 1 - inset
        t, u = r + inset, r + 1 - inset
        xs += [a, b, b, a, a, np.nan]
        ys += [t, t, u, u, t, np.nan]
    return np.array(xs, float), np.array(ys, float)


def zone_axes(plot: pg.PlotItem, rows: int, cols: int) -> None:
    plot.getAxis("left").setTicks([[(r + 0.5, str(r)) for r in range(rows)]])
    plot.getAxis("bottom").setTicks([[(c + 0.5, str(c)) for c in range(cols)]])


class ZoneMap:
    """One 8x8 heat map (ImageItem + printed values + outlines + selected-zone box) inside a PlotItem.

    Image pixel (row, col) covers x in [col, col+1], y in [row, row+1]; y is inverted so row 0 is on top.
    """

    def __init__(self, plot: pg.PlotItem, rows: int, cols: int, title: str = ""):
        self.plot, self.R, self.C = plot, rows, cols
        plot.setTitle(title, size="9pt")
        plot.setMouseEnabled(x=False, y=False)
        plot.hideButtons()
        plot.setMenuEnabled(False)
        plot.invertY(True)
        plot.setAspectLocked(True)
        plot.setXRange(0, cols, padding=0.02)
        plot.setYRange(0, rows, padding=0.02)
        zone_axes(plot, rows, cols)
        self.img = pg.ImageItem()
        plot.addItem(self.img)
        self.texts = [[pg.TextItem("", anchor=(0.5, 0.5)) for _ in range(cols)] for _ in range(rows)]
        for r in range(rows):
            for c in range(cols):
                self.texts[r][c].setPos(c + 0.5, r + 0.5)
                plot.addItem(self.texts[r][c])
        self.outline = pg.PlotDataItem(pen=pen((0, 0, 0), 2.2), connect="finite")
        self.outline2 = pg.PlotDataItem(pen=pen((230, 85, 13), 2.8), connect="finite")
        self.sel = pg.PlotDataItem(pen=pen((255, 0, 255), 3.0, dash=True), connect="finite")
        for it in (self.outline, self.outline2, self.sel):
            plot.addItem(it)

    def set(self, rgba: np.ndarray, labels: list[list[str]] | None = None, outline=None, outline2=None,
            title: str | None = None) -> None:
        """Show an RGBA image with per-cell labels and up to two outlined cell sets ((R,C) bool masks)."""
        self.img.setImage(rgba, levels=(0, 255), autoLevels=False)
        for r in range(self.R):
            for c in range(self.C):
                t = self.texts[r][c]
                t.setText(labels[r][c] if labels is not None else "")
                t.setColor(pg.mkColor(*text_color(rgba[r, c])))
        for item, mask in ((self.outline, outline), (self.outline2, outline2)):
            if mask is not None and np.any(mask):
                item.setData(*rect_path(np.argwhere(mask)))
                item.setVisible(True)
            else:
                item.setVisible(False)
        if title is not None:
            self.plot.setTitle(title, size="9pt")

    def set_selected(self, row: int, col: int) -> None:
        self.sel.setData(*rect_path([(row, col)], inset=0.0))

    def cell_at(self, scene_pos) -> tuple[int, int] | None:
        vb = self.plot.getViewBox()
        if not vb.sceneBoundingRect().contains(scene_pos):
            return None
        p = vb.mapSceneToView(scene_pos)
        r, c = int(np.floor(p.y())), int(np.floor(p.x()))
        return (r, c) if 0 <= r < self.R and 0 <= c < self.C else None


def fmt_labels(values: np.ndarray, fmt: Callable[[float], str] | str = "{:.0f}") -> list[list[str]]:
    f = fmt if callable(fmt) else (lambda x: fmt.format(x))
    return [[f(v) if np.isfinite(v) else "" for v in row] for row in np.asarray(values, float)]


def auto_fmt(v: float) -> str:
    a = abs(v)
    return f"{v:.0f}" if a >= 100 else (f"{v:.1f}" if a >= 10 else f"{v:.2f}")


def html_browser() -> QtWidgets.QTextBrowser:
    tb = QtWidgets.QTextBrowser()
    tb.setOpenExternalLinks(False)
    tb.setStyleSheet("QTextBrowser { font-size: 10pt; }")
    return tb
