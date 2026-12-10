"""Cup localisation from the standard-ranging signal map."""

from __future__ import annotations

import numpy as np

from .geometry import DEFAULT_FOV_DEG


def excess_signal(signal: np.ndarray, bg_signal: np.ndarray) -> np.ndarray:
    """Positive signal excess over the empty scene, (N,R,C). ``signal`` is (N,R,C) or (N,R,C,T)."""
    s = signal[..., 0] if signal.ndim == 4 else signal
    return np.clip(s - bg_signal[None], 0, None)


def centroid_zones(excess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Excess-weighted centroid (row, col) in zone-index units per frame; also total excess."""
    R, C = excess.shape[1:]
    r, c = np.indices((R, C))
    tot = excess.sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        cy = (excess * r).sum((1, 2)) / tot
        cx = (excess * c).sum((1, 2)) / tot
    return np.stack([cy, cx], -1), tot


def zones_to_tray_mm(rc: np.ndarray, depth_mm: float, rows: int = 8, cols: int = 8,
                     fov_deg: float = DEFAULT_FOV_DEG) -> np.ndarray:
    """Convert fractional zone-index (row, col) to lateral (x, y) mm on a plane at ``depth_mm``."""
    t = np.tan(np.radians(fov_deg) / 2)
    y = ((rc[..., 0] + 0.5) / rows * 2 - 1) * t * depth_mm
    x = ((rc[..., 1] + 0.5) / cols * 2 - 1) * t * depth_mm
    return np.stack([x, y], -1)


def zones_to_tan(rc: np.ndarray, rows: int = 8, cols: int = 8, fov_deg: float = DEFAULT_FOV_DEG) -> np.ndarray:
    """Convert fractional zone-index (row, col) to tangent-plane coordinates (u=x/z, v=y/z)."""
    t = np.tan(np.radians(fov_deg) / 2)
    v = ((rc[..., 0] + 0.5) / rows * 2 - 1) * t
    u = ((rc[..., 1] + 0.5) / cols * 2 - 1) * t
    return np.stack([u, v], -1)
