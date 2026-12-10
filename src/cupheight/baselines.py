"""Baseline height estimators B0-B3 (per frame).

All return a DataFrame with ``recording, frame, t, H_hat, present`` (+ diagnostics).
Presence (cup detected) for B1-B3 uses the total positive ``signal_per_spad`` excess
over the empty scene, thresholded at ``presence_excess``.

* **B0** constant: always 99 mm, always present (reference; MAE=0 by construction).
* **B1** standard ranging: ``max_z (bg_dist_z - dist_z)`` over valid cup zones (label-free).
* **B2** CNH leading edge: constant-fraction (CFD) crossing per zone vs the empty scene,
  ``max_z (edge_bg_z - edge_z) * mm_per_bin * cos(theta_z)`` (label-free).
* **B3** early-bin residual energy over the empty scene, scaled to mm with a single
  factor fitted on *training* recordings (label-calibrated; one height only).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .calib import SensorCalib
from .geometry import zone_center_dirs
from .io import Recording
from .localize import centroid_zones, excess_signal, zones_to_tray_mm

DEFAULT_PRESENCE_EXCESS = 20000.0  # kcps/spad summed over zones


def _frame_df(rec: Recording, H: np.ndarray, present: np.ndarray, calib: SensorCalib | None = None,
              **extra) -> pd.DataFrame:
    """Assemble per-frame output; adds the excess-signal centroid (mm at rim-like depth 150 mm) for gating."""
    pos = np.full((rec.n_frames, 2), np.nan)
    if calib is not None:
        c, _ = centroid_zones(excess_signal(rec.signal, calib.bg_signal))
        pos = zones_to_tray_mm(c, 150.0, *rec.shape, calib.fov_deg)
    return pd.DataFrame({"recording": rec.name, "frame": np.arange(rec.n_frames), "t": rec.t,
                         "H_fit": H, "present": present, "H_hat": np.where(present, H, 0.0),
                         "cx": pos[:, 0], "cy": pos[:, 1], **extra})


def presence(rec: Recording, calib: SensorCalib, thresh: float = DEFAULT_PRESENCE_EXCESS) -> tuple[np.ndarray, np.ndarray]:
    """(present (N,), excess map (N,R,C))."""
    ex = excess_signal(rec.signal, calib.bg_signal)
    return ex.sum((1, 2)) > thresh, ex


def b0_constant(rec: Recording, value: float = 99.0) -> pd.DataFrame:
    n = rec.n_frames
    return _frame_df(rec, np.full(n, value), np.ones(n, bool))


def b1_standard_ranging(rec: Recording, calib: SensorCalib, base_distance: np.ndarray,
                        min_excess: float = 500.0, thresh: float = DEFAULT_PRESENCE_EXCESS) -> pd.DataFrame:
    """``base_distance`` (R,C): median empty-scene ``distance_mm`` (valid, near zones)."""
    present, ex = presence(rec, calib, thresh)
    d = rec.distance[..., 0]
    ok = rec.valid[..., 0] & (ex > min_excess) & (base_distance[None] < 600)
    dh = np.where(ok, base_distance[None] - d, -np.inf)
    H = dh.reshape(rec.n_frames, -1).max(1)
    H = np.where(np.isfinite(H), H, 0.0)
    return _frame_df(rec, H, present, calib)


def cfd_edge(h: np.ndarray, frac: float = 0.3) -> np.ndarray:
    """Sub-bin leading-edge position (bin coordinate) at ``frac`` of each histogram's max. h (...,B)."""
    m = h.max(-1, keepdims=True)
    thr = frac * m
    above = h >= thr
    k = above.argmax(-1)
    km1 = np.clip(k - 1, 0, None)
    hk = np.take_along_axis(h, k[..., None], -1)[..., 0]
    hk1 = np.take_along_axis(h, km1[..., None], -1)[..., 0]
    t = thr[..., 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        fr = np.where(hk > hk1, (t - hk1) / (hk - hk1), 0.0)
    return km1 + 0.5 + np.clip(fr, 0, 1)


def b2_leading_edge(rec: Recording, calib: SensorCalib, frac: float = 0.3, min_excess: float = 500.0,
                    thresh: float = DEFAULT_PRESENCE_EXCESS) -> pd.DataFrame:
    present, ex = presence(rec, calib, thresh)
    e_bg = cfd_edge(calib.bg_hist, frac)
    e = cfd_edge(rec.hist, frac)
    cosz = zone_center_dirs(*rec.shape, calib.fov_deg)[..., 2]
    ok = (ex > min_excess) & ~calib.far_mask[None]
    dh = np.where(ok, (e_bg[None] - e) * calib.mm_per_bin * cosz[None], -np.inf)
    H = dh.reshape(rec.n_frames, -1).max(1)
    H = np.where(np.isfinite(H), H, 0.0)
    return _frame_df(rec, H, present, calib)


def early_energy(rec: Recording, calib: SensorCalib) -> np.ndarray:
    """Positive CNH residual vs the empty scene in bins before the tray onset, summed over zones (N,)."""
    k_tray = int(np.floor(calib.onset_from_range(calib.tray_depth_mm)))
    r = np.clip(rec.hist[..., :k_tray] - calib.bg_hist[None, ..., :k_tray], 0, None)
    return r.sum((1, 2, 3))


def b3_residual_energy(rec: Recording, calib: SensorCalib, scale: float,
                       thresh: float = DEFAULT_PRESENCE_EXCESS) -> pd.DataFrame:
    """``scale`` (mm per unit energy) must be fitted on training recordings (see :func:`fit_b3_scale`)."""
    present, _ = presence(rec, calib, thresh)
    E = early_energy(rec, calib)
    return _frame_df(rec, scale * E, present, calib, early_energy=E)


def fit_b3_scale(train: list[Recording], calib: SensorCalib) -> float:
    """Single-point scale: mean label / mean early energy over training cup frames."""
    E = np.concatenate([early_energy(r, calib) for r in train])
    L = np.concatenate([np.full(r.n_frames, r.label_height_mm) for r in train])
    return float(L.mean() / E.mean())
