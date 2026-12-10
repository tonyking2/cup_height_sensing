"""Parametric CNH impulse response (IRF) in bin coordinates.

The pulse is a box of width ``W`` bins convolved with a timing kernel ``K``:
a narrow Gaussian (weight ``w``) plus an exponentially-modified Gaussian tail.
A return whose box starts at bin coordinate ``s`` contributes to CNH bin ``k``
(covering ``[k, k+1)``) the bin-integrated value ``mean_j T(k + u_j - s)``.

Bin coordinate convention: ``s = k0 + range_mm / mm_per_bin`` where ``k0`` is a
calibrated offset (see :mod:`cupheight.calib`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch.special import log_ndtr, ndtr

_N_INTEGRATION = 8


@dataclass
class IRFParams:
    """IRF shape parameters (bins)."""

    width: float = 7.0  # box width W
    w_narrow: float = 0.5  # weight of narrow Gaussian component
    sigma_narrow: float = 0.3
    sigma_tail: float = 0.3
    tau_tail: float = 1.0  # exponential tail constant

    def to_dict(self) -> dict:
        return asdict(self)

    def tensor(self, device=None, dtype=torch.float64) -> torch.Tensor:
        return torch.tensor(
            [self.width, self.w_narrow, self.sigma_narrow, self.sigma_tail, self.tau_tail],
            device=device,
            dtype=dtype,
        )

    @classmethod
    def from_tensor(cls, p: torch.Tensor) -> "IRFParams":
        return cls(*[float(v) for v in p.detach().cpu()])


def emg_cdf(x: torch.Tensor, sigma: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """CDF of an exponentially-modified Gaussian (mu=0), numerically stable."""
    z = x / sigma
    a = -x / tau + sigma**2 / (2 * tau**2)
    return ndtr(z) - torch.exp(a + log_ndtr(z - sigma / tau))


def kernel_cdf(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """CDF of the timing kernel; ``p`` = [width, w_narrow, sigma_narrow, sigma_tail, tau_tail]."""
    w = p[..., 1]
    return w * ndtr(x / p[..., 2]) + (1 - w) * emg_cdf(x, p[..., 3], p[..., 4])


def pulse(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Unit-height pulse ``T(x) = F(x) - F(x - W)`` evaluated at bin coordinate ``x``."""
    return kernel_cdf(x, p) - kernel_cdf(x - p[..., 0], p)


def binned_pulse(onset: torch.Tensor, n_bins: int, p: torch.Tensor) -> torch.Tensor:
    """Bin-integrated pulse for onsets of any shape ``(...)``; returns ``(..., n_bins)``."""
    dev, dt = onset.device, onset.dtype
    k = torch.arange(n_bins, device=dev, dtype=dt)
    u = (torch.arange(_N_INTEGRATION, device=dev, dtype=dt) + 0.5) / _N_INTEGRATION
    x = k[:, None] + u[None, :] - onset[..., None, None]  # (..., B, J)
    return pulse(x, p.to(dt)).mean(-1)
