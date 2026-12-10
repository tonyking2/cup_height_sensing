"""Rim-circle fit (method C): geometric consistency of first-surface detections with a rim circle.

Hypothesis ``theta = (cx, cy, rho, H)`` (tray frame, mm): a horizontal circle of radius
``rho`` at height ``H`` above the tray centred at ``(cx, cy)``. Projected through the
calibrated geometry (tray tilt, zone grid, per-zone timing offsets), it predicts the
earliest rim onset in every zone it crosses (``inf`` elsewhere). These predictions
are pre-computed for a grid of hypotheses (frame independent).

Observations are the two-pulse first-surface detections of :mod:`cupheight.fsb`
(zone, onset ``s1``, amplitude ``a1``). The cost of a hypothesis is

* ``r^2`` (truncated at ``c^2``) for detections in rim-crossed zones, ``r`` = timing
  residual / sigma(a1);
* ``c^2`` for detections clearly *below* the hypothesised rim (inner wall, floor,
  hand, tray texture) or in zones the rim does not cross;
* ``above_penalty`` for detections clearly *above* the rim (nothing on a vessel is
  higher than its rim).

The rim radius is free (material-agnostic). Costs of several frames can be summed
(static settled window) so that intermittent glass glints accumulate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch

from .calib import SensorCalib
from .fsb import FSBEstimator
from .geometry import zone_tan_edges
from .io import Recording


@dataclass
class RimCircleConfig:
    xy_half: float = 70.0  # mm, half-width of the centre search box around the sensor axis
    xy_step: float = 4.0
    rho_grid: tuple[float, ...] = (37.0, 39.0, 41.0, 43.0, 45.0)
    h_min: float = 20.0
    h_max: float = 200.0
    h_step: float = 1.0
    n_phi: int = 360
    sigma0: float = 0.06  # bins, timing floor
    sigma_amp: float = 0.8  # bins * sqrt(amp): timing noise term
    trunc: float = 3.0  # truncation c (in sigmas)
    above_margin_bins: float = 0.35
    above_penalty: float = 4.0  # multiples of c^2
    device: str = "cuda"

    def to_dict(self) -> dict:
        return asdict(self)


class RimCircleFitter:
    """Grid-search rim-circle fit on first-surface detections."""

    def __init__(self, calib: SensorCalib, fsb: FSBEstimator, config: RimCircleConfig | None = None):
        self.calib, self.fsb = calib, fsb
        self.cfg = cfg = config or RimCircleConfig()
        dev = torch.device(cfg.device)
        R, C, _ = calib.bg_hist.shape
        self.R, self.C = R, C
        N = np.array([-calib.tilt_gx, -calib.tilt_gy, 1.0])
        Nn = np.linalg.norm(N)
        from .forward_model import _rotation_to_z

        rot = torch.as_tensor(_rotation_to_z(N / Nn), device=dev, dtype=torch.float32)  # sensor -> tray
        D = float(calib.tray_depth_mm / Nn)
        xs = torch.arange(-cfg.xy_half, cfg.xy_half + 1e-6, cfg.xy_step, device=dev)
        Hs = torch.arange(cfg.h_min, cfg.h_max + 1e-6, cfg.h_step, device=dev)
        rhos = torch.as_tensor(cfg.rho_grid, device=dev)
        self.xs, self.Hs, self.rhos = xs, Hs, rhos
        phi = torch.linspace(0, 2 * np.pi, cfg.n_phi + 1, device=dev)[:-1]
        te = torch.as_tensor(zone_tan_edges(R, calib.fov_deg), device=dev, dtype=torch.float32)
        pitch = float(te[1] - te[0])
        zoff = torch.as_tensor(calib.zone_onset_offset, device=dev, dtype=torch.float32).reshape(-1)
        nX, nH, nR = len(xs), len(Hs), len(rhos)
        table = torch.full((nX, nX, nR, nH, R * C), float("inf"), device=dev)
        CX, CY = torch.meshgrid(xs, xs, indexing="ij")
        for ih, H in enumerate(Hs):
            for ir, rho in enumerate(rhos):
                px = CX[..., None] + rho * torch.cos(phi)  # nX,nX,P
                py = CY[..., None] + rho * torch.sin(phi)
                pz = torch.full_like(px, D - float(H))
                p_t = torch.stack([px, py, pz], -1)
                p_s = p_t @ rot  # tray -> sensor (rot is orthonormal: sensor = rot^T tray)
                rng = p_s.norm(dim=-1)
                u = p_s[..., 0] / p_s[..., 2]
                v = p_s[..., 1] / p_s[..., 2]
                col = torch.floor((u - te[0]) / pitch).long()
                row = torch.floor((v - te[0]) / pitch).long()
                ok = (col >= 0) & (col < C) & (row >= 0) & (row < R)
                z = (row.clamp(0, R - 1) * C + col.clamp(0, C - 1))
                on = calib.k0 + rng / calib.mm_per_bin
                on = torch.where(ok, on, torch.full_like(on, float("inf")))
                t = torch.full((nX, nX, R * C), float("inf"), device=dev)
                t = t.scatter_reduce(-1, z, on, reduce="amin")
                table[:, :, ir, ih] = t + zoff
        self.table = table.reshape(-1, R * C)  # (K, Z)
        self.hyp = torch.stack(torch.meshgrid(xs, xs, rhos, Hs, indexing="ij"), -1).reshape(-1, 4)
        # onset of a surface at height H along each zone-centre ray (for "above the rim" tests)
        cosz = torch.as_tensor(fsb.cosz.reshape(-1), device=dev, dtype=torch.float32)
        self.plane_onset = calib.k0 + (calib.tray_depth_mm - Hs[:, None]) / cosz[None] / calib.mm_per_bin + zoff[None]

    def frame_costs(self, det: pd.DataFrame) -> torch.Tensor:
        """Cost of every hypothesis for a set of detections (rows: row, col, s1, a1). Returns (K,)."""
        cfg = self.cfg
        dev = self.table.device
        K = self.table.shape[0]
        c2 = cfg.trunc**2
        if len(det) == 0:
            return torch.zeros(K, device=dev)
        z = torch.as_tensor((det["row"] * self.C + det["col"]).to_numpy(), device=dev)
        s1 = torch.as_tensor(det["s1"].to_numpy(), device=dev, dtype=torch.float32)
        a1 = torch.as_tensor(det["a1"].to_numpy(), device=dev, dtype=torch.float32)
        sig = torch.sqrt(cfg.sigma0**2 + cfg.sigma_amp**2 / a1.clamp_min(1.0))
        pred = self.table[:, z]  # K, n
        r2 = ((s1[None] - pred) / sig[None]) ** 2
        cost = torch.where(torch.isfinite(pred), r2.clamp_max(c2), torch.full_like(r2, c2))
        # detections clearly above the hypothesised rim
        nH = len(self.Hs)
        h_idx = torch.arange(K, device=dev) % nH
        above = s1[None] < self.plane_onset[h_idx][:, z] - cfg.above_margin_bins
        cost = torch.where(above & ~(r2 < c2), torch.full_like(cost, cfg.above_penalty * c2), cost)
        return cost.sum(-1)

    def best(self, cost: torch.Tensor) -> dict:
        """Best hypothesis and the H profile (min over cx, cy, rho)."""
        nH = len(self.Hs)
        k = int(torch.argmin(cost))
        prof = cost.view(-1, nH).min(0).values
        cmin = float(prof.min())
        ok = (prof <= cmin + 1.0).nonzero().flatten()
        h = self.hyp[k].tolist()
        return {"cx": h[0], "cy": h[1], "rho": h[2], "H": h[3], "cost": cmin,
                "H_lo": float(self.Hs[ok.min()]), "H_hi": float(self.Hs[ok.max()])}

    def predict(self, rec: Recording, window: int = 1) -> pd.DataFrame:
        """Per-frame fits; ``window`` > 1 sums costs over the trailing window (static cups)."""
        zf = self.fsb.zone_fits(rec.hist)
        zf = zf[zf["valid"].astype(bool)] if len(zf) else zf
        costs = []
        n_det = np.zeros(rec.n_frames, int)
        for f in range(rec.n_frames):
            d = zf[zf["frame"] == f] if len(zf) else zf
            n_det[f] = len(d)
            costs.append(self.frame_costs(d))
        rows = []
        for f in range(rec.n_frames):
            lo = max(0, f - window + 1)
            nd = int(n_det[lo:f + 1].sum())
            if nd == 0:
                rows.append({"H_fit": np.nan, "cx": np.nan, "cy": np.nan, "rho": np.nan, "cost": np.nan,
                             "H_lo": np.nan, "H_hi": np.nan, "n_det": 0})
                continue
            b = self.best(torch.stack(costs[lo:f + 1]).sum(0))
            b["n_det"] = nd
            b["H_fit"] = b.pop("H")
            rows.append(b)
        df = pd.DataFrame(rows)
        df.insert(0, "t", rec.t)
        df.insert(0, "frame", np.arange(rec.n_frames))
        df.insert(0, "recording", rec.name)
        df["present"] = df["H_fit"].notna()
        df["H_hat"] = df["H_fit"].fillna(0.0)
        df["sigma_H"] = (df["H_hi"] - df["H_lo"]) / 2 + 0.5
        return df


def support_hybrid(fsb_df: pd.DataFrame, rc_df: pd.DataFrame, support_thr: int = 3) -> pd.DataFrame:
    """Per-frame hybrid: FSB cluster median when the top surface is supported by >= ``support_thr``
    zones (dense ring, e.g. opaque cup), otherwise the rim-circle geometric fit (sparse glints).

    The switch uses only an observable (number of supporting zones), not a material label.
    """
    f = fsb_df.set_index(["recording", "frame"]).copy()
    r = rc_df.set_index(["recording", "frame"])
    sparse = (f["support"] < support_thr) & f["present"].astype(bool)
    idx = f.index[sparse].intersection(r.index)
    f.loc[idx, "H_fit"] = r.loc[idx, "H_fit"]
    f["H_hat"] = np.where(f["present"].astype(bool) & f["H_fit"].notna(), f["H_fit"], 0.0)
    f["source"] = np.where(f.index.isin(idx), "rimcircle", "fsb")
    return f.reset_index()
