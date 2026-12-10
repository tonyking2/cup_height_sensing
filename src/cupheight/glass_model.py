"""Phenomenological dielectric (clear-glass) forward model.

Extends :class:`~cupheight.forward_model.CupForwardModel` (same ray tracing, soft
classification, IRF splatting, halo, likelihood) with glass-specific components:

* ``glint``: specular reflection from the rounded rim lip. The lip cross-section is a
  half-circle across the rim width, so its normal tilts from inward-horizontal to
  outward-horizontal across the lip, but always lies in the radial-vertical plane. A
  ray returns light only if the normal at its hit point is close to the reverse ray
  direction (Gaussian lobe ``lobe_deg``). This reproduces the observed sparse glints on
  the line through the sensor nadir and the cup axis.
* ``base``: specular reflection from the flat glass base top surface (height
  ``floor_recess`` = base thickness) for rays near vertical (lobe ``base_lobe_deg``).
* ``through``: tray light seen *through* the glass (rays intercepted by the vessel),
  i.e. the empty-scene histogram delayed by ``through_delay`` bins; its gain
  (``through_gain``) absorbs transmission losses and refocusing (observed 1-3x).
* ``cav``: diffuse multi-bounce light inside the vessel (delayed, as for paper).

Rays not intercepted by the vessel see the empty scene unchanged. All four component
amplitudes are linear and solved in closed form (:func:`solve_albedos`).
"""

from __future__ import annotations

import math

import torch

from .calib import SensorCalib
from .forward_model import GLASS_MUG, CupForwardModel, CupSpec, Nuisance

GLASS_NUISANCE_SPEC: dict[str, tuple[float, float, float]] = {
    "rho_glint": (500.0, 0.0, 50000.0),
    "rho_base": (500.0, 0.0, 50000.0),
    "through_gain": (1.5, 0.0, 6.0),
    "rho_cav": (20.0, 0.0, 2000.0),
    "lobe_deg": (5.0, 0.5, 25.0),
    "base_lobe_deg": (4.0, 0.5, 20.0),
    "through_delay": (0.15, 0.0, 1.0),
    "mp_tau": (1.5, 0.05, 6.0),
    "mp_delay0": (0.3, 0.0, 4.0),
    "taper": (0.08, 0.0, 0.4),
    "floor_recess": (7.0, 1.0, 20.0),
    "eta": (0.05, 0.0, 0.6),
    "sigma_halo": (1.0, 0.3, 8.0),
    "model_err": (0.05, 0.002, 0.3),
}
GLASS_NONLINEAR = ("lobe_deg", "base_lobe_deg", "through_delay", "mp_tau", "mp_delay0", "taper",
                   "floor_recess", "eta", "sigma_halo")


def shift_bins(h: torch.Tensor, delay: torch.Tensor) -> torch.Tensor:
    """Delay histograms (..., B) by a fractional number of bins (linear interpolation, zero fill)."""
    B = h.shape[-1]
    k = torch.arange(B, device=h.device, dtype=h.dtype)
    x = k - delay
    i0 = torch.floor(x)
    f = x - i0
    i0 = i0.long()

    def take(i):
        ok = (i >= 0) & (i < B)
        return torch.where(ok, h[..., i.clamp(0, B - 1)], torch.zeros_like(h[..., :1]).expand_as(h))

    return (1 - f) * take(i0) + f * take(i0 + 1)


class GlassForwardModel(CupForwardModel):
    """Clear-glass vessel forward model (see module docstring)."""

    ALBEDO_MAP = {"glint": "rho_glint", "base": "rho_base", "through": "through_gain", "cav": "rho_cav"}
    SPEC = GLASS_NUISANCE_SPEC
    material = "glass"

    def __init__(self, calib: SensorCalib, cup: CupSpec | None = None, **kw):
        super().__init__(calib, cup or GLASS_MUG, **kw)

    def components(self, state: torch.Tensor, nu: Nuisance) -> dict[str, torch.Tensor]:
        state = state.to(self.dev, self.dt)
        tr = self.trace(state, nu)
        cup = self.cup
        d = self.dirs[None]
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        cx = state[:, 0].view(-1, 1, 1, 1)
        cy = state[:, 1].view(-1, 1, 1, 1)
        w = self.w[None]
        k0, mpb = self.calib.k0, self.calib.mm_per_bin
        zo = self.zone_off[None, :, :, None]
        G = self.G[None, :, :, None]

        def splat(t, a):
            return self._splat(k0 + t / mpb + zo, w * G * a / t**2)

        # rim-lip normal: half-circle profile across the lip width, in the radial-vertical plane
        t = tr["t_lip"]
        px, py = t * dx - cx, t * dy - cy
        rho = torch.sqrt((px**2 + py**2).clamp_min(1e-8))
        r_mid = 0.5 * (cup.r_top_inner + cup.r_top_outer)
        hw = max(0.5 * (cup.r_top_outer - cup.r_top_inner), 0.25)
        xi = ((rho - r_mid) / hw).clamp(-1, 1) * (math.pi / 2)
        nr = torch.sin(xi)
        nz = -torch.cos(xi)  # +z points down (towards the tray); the lip faces up
        cos_a = -(nr * (px * dx + py * dy) / rho + nz * dz)  # n . (-d)
        lobe = torch.deg2rad(nu["lobe_deg"])
        ang = torch.acos(cos_a.clamp(-1 + 1e-6, 1 - 1e-6))
        glint_w = torch.exp(-0.5 * (ang / lobe) ** 2)
        # flat base: normal straight up
        base_ang = torch.acos(dz.clamp(-1 + 1e-6, 1 - 1e-6)).expand_as(tr["t_floor"])
        base_w = torch.exp(-0.5 * (base_ang / torch.deg2rad(nu["base_lobe_deg"])) ** 2)

        M_cav = self.cavity_matrix(nu["mp_delay0"], nu["mp_tau"])
        comps = {
            "glint": splat(tr["t_lip"], tr["p_lip"] * glint_w) @ self.M,
            "base": splat(tr["t_floor"], tr["p_floor"] * base_w) @ self.M,
            "cav": (splat(tr["t_wall"], tr["p_wall"]) + splat(tr["t_floor"], tr["p_floor"])) @ M_cav,
        }
        comps = {k: self._halo(v, nu["eta"], nu["sigma_halo"]) for k, v in comps.items()}
        vis = (w * tr["p_bg"]).sum(-1)
        comps["through"] = (1 - vis)[..., None] * shift_bins(self.bg_sig, nu["through_delay"])[None]
        comps["bg"] = vis[..., None] * self.bg_sig[None]
        comps["vis"] = vis
        comps["tr"] = tr
        return comps
