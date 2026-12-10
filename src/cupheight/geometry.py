"""Sensor geometry: zone ray directions for the 8x8 multizone array.

Coordinates: sensor at the origin, +z points down (towards the tray), +x along
increasing column index, +y along increasing row index. The physical
orientation of rows/cols relative to the dispenser is not established; the cup
model is rotationally symmetric so this does not affect height.
"""

from __future__ import annotations

import math

import numpy as np
import torch

DEFAULT_FOV_DEG = 45.0


def zone_tan_edges(n: int, fov_deg: float = DEFAULT_FOV_DEG) -> np.ndarray:
    """Tangent-plane edges of ``n`` zones spanning ``fov_deg`` (pinhole, uniform pitch)."""
    t = math.tan(math.radians(fov_deg) / 2)
    return np.linspace(-t, t, n + 1)


def zone_center_dirs(rows: int = 8, cols: int = 8, fov_deg: float = DEFAULT_FOV_DEG) -> np.ndarray:
    """(R,C,3) unit ray directions through zone centres."""
    ty = zone_tan_edges(rows, fov_deg)
    tx = zone_tan_edges(cols, fov_deg)
    cy = 0.5 * (ty[:-1] + ty[1:])
    cx = 0.5 * (tx[:-1] + tx[1:])
    X, Y = np.meshgrid(cx, cy)
    d = np.stack([X, Y, np.ones_like(X)], -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def zone_sub_rays(
    rows: int = 8,
    cols: int = 8,
    fov_deg: float = DEFAULT_FOV_DEG,
    n_sub: int = 8,
    blur_zones: float = 0.0,
    margin_zones: float = 0.0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Supersampled rays for every zone.

    Each zone is sampled on an ``n_sub x n_sub`` grid in tangent space spanning the
    zone plus ``margin_zones`` on each side. Sample weights are a unit box
    (the zone) convolved with a Gaussian of std ``blur_zones`` (optical cross-talk /
    PSF), separable in x and y and normalised to sum to 1 per zone.

    Returns ``dirs`` (R,C,S,3) unit vectors and ``w`` (R,C,S) weights, S = n_sub**2.
    """
    t = math.tan(math.radians(fov_deg) / 2)
    pitch_y = 2 * t / rows
    pitch_x = 2 * t / cols
    half = 0.5 + margin_zones
    u = (torch.arange(n_sub, dtype=torch.float64) + 0.5) / n_sub * 2 * half - half  # zone units
    if blur_zones > 0:
        nd = torch.distributions.Normal(0.0, blur_zones)
        w1 = nd.cdf(u + 0.5) - nd.cdf(u - 0.5)
    else:
        w1 = ((u >= -0.5) & (u < 0.5)).to(torch.float64)
    cy = (torch.arange(rows, dtype=torch.float64) + 0.5) * pitch_y - t
    cx = (torch.arange(cols, dtype=torch.float64) + 0.5) * pitch_x - t
    ty = cy[:, None, None, None] + u[None, None, :, None] * pitch_y  # R,1,n,1
    tx = cx[None, :, None, None] + u[None, None, None, :] * pitch_x  # 1,C,1,n
    ty, tx = torch.broadcast_tensors(ty, tx)
    d = torch.stack([tx, ty, torch.ones_like(tx)], -1).reshape(rows, cols, n_sub * n_sub, 3)
    d = d / d.norm(dim=-1, keepdim=True)
    w = (w1[:, None] * w1[None, :]).reshape(1, 1, -1).expand(rows, cols, -1).clone()
    w = w / w.sum(-1, keepdim=True)
    return d.to(device=device, dtype=dtype), w.to(device=device, dtype=dtype)


def plane_range(dirs: torch.Tensor, depth_mm: float | torch.Tensor, gx=0.0, gy=0.0) -> torch.Tensor:
    """Ray length to the plane ``z = depth + gx*x + gy*y`` (small tilt slopes gx, gy)."""
    return depth_mm / (dirs[..., 2] - gx * dirs[..., 0] - gy * dirs[..., 1])
