"""Small CNN for cup height from CNH histograms (trained on synthetic data only)."""

from __future__ import annotations

import torch
from torch import nn


def signed_log(x: torch.Tensor, s: float = 10.0) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs() / s)


class HeightNet(nn.Module):
    """CoordConv CNN: input (N,R,C,B) histograms (+ empty-scene background) -> H, log_sigma, presence logit."""

    def __init__(self, bg: torch.Tensor, width: int = 48, depth: int = 3, dropout: float = 0.1):
        super().__init__()
        R, C, B = bg.shape
        self.register_buffer("bg", bg.clone())
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, R), torch.linspace(-1, 1, C), indexing="ij")
        self.register_buffer("coords", torch.stack([yy, xx])[None])
        layers, cin = [], 2 * B + 2
        for _ in range(depth):
            layers += [nn.Conv2d(cin, width, 3, padding=1), nn.GroupNorm(4, width), nn.GELU()]
            cin = width
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, 3))

    def features(self, h: torch.Tensor) -> torch.Tensor:
        x = torch.cat([signed_log(h), signed_log(h - self.bg[None])], -1)  # N,R,C,2B
        x = x.permute(0, 3, 1, 2)
        return torch.cat([x, self.coords.expand(x.shape[0], -1, -1, -1)], 1)

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.conv(self.features(h))
        z = torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1)
        o = self.head(z)
        return {"H": 100.0 + 50.0 * o[:, 0], "log_sigma": o[:, 1].clamp(-3, 4) + 1.0, "logit": o[:, 2]}


def loss_fn(out: dict, H: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """BCE on presence + heteroscedastic Gaussian NLL on H (cup samples only)."""
    bce = nn.functional.binary_cross_entropy_with_logits(out["logit"], present.float())
    m = present.bool()
    if m.any():
        ls = out["log_sigma"][m]
        nll = (0.5 * ((out["H"][m] - H[m]) / ls.exp()) ** 2 + ls).mean()
        l1 = (out["H"][m] - H[m]).abs().mean() / 10.0
    else:
        nll = l1 = torch.zeros((), device=H.device)
    return bce + nll + l1
