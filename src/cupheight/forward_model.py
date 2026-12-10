"""Differentiable forward model of the CNH histograms of a cup on the tray.

Scene (tray frame: +z down, tray plane at ``z = D``; sensor at the origin):

* **Background**: the measured empty-scene histogram of each zone, scaled by the
  fraction of the zone's rays that are not intercepted by the cup (occlusion).
  This reproduces walls, tray edge and far zones without modelling them.
* **Cup**: upright truncated cone with outer top radius ``r_top`` (from
  ``cup_dimensions.txt``), rim height ``H`` above the tray, taper slope
  ``dr/dz`` (nuisance), wall thickness, rolled lip (OD-ID) and a floor recessed
  ``floor_recess`` above the tray. Ray hits are classified as rim lip, outer wall,
  inner wall or floor.
* **Radiometry**: four cup components, each linear in its albedo (ST reflectance-% units):

  - ``out``: rim lip + outer wall, direct Lambertian ``G_z * cos(theta_i) / t^2``;
  - ``wall``: inner wall, direct Lambertian;
  - ``floor``: cup floor, direct Lambertian;
  - ``cav``: cavity (multi-bounce) light from all interior surfaces, uniform radiance
    (``G_z / t^2``, no cosine) with a time delay ``mp_delay0 + Exp(mp_tau)`` bins.

  ``G_z`` is a smooth sensor gain fitted to empty-tray amplitudes normalised by ST
  reflectance. Albedos can be solved in closed form (:func:`solve_albedos`).
* **Glare halo**: a fraction ``eta`` of the cup signal is spread spatially with a
  Gaussian of ``sigma_halo`` zones.
* **Timing**: ``onset = k0 + t/mm_per_bin + zone_offset``; CNH bins are generated
  with the calibrated IRF via onset splatting onto a fine grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .calib import SensorCalib
from .geometry import zone_sub_rays
from .pulse import binned_pulse

GRID_STEP = 0.05  # bins
GRID_MIN, GRID_MAX = -2.0, 20.0
_MP_QUAD = 12


@dataclass
class CupSpec:
    """Known vessel dimensions (mm). Defaults: paper cup (OD 90 / ID 87)."""

    r_top_outer: float = 45.0  # OD 90
    r_top_inner: float = 43.5  # ID 87
    wall: float = 0.5
    base: float = 0.5  # base thickness
    height: float = 99.0  # nominal height (tape measure), for reference only


PAPER_CUP = CupSpec()  # noqa: E305
# Clear glass mug: OD 82 / ID 78 at the rim, H 103, ~2.5 mm wall, ~7 mm base, tapered, with a handle.
GLASS_MUG = CupSpec(r_top_outer=41.0, r_top_inner=39.0, wall=2.5, base=7.0, height=103.0)


# name -> (default, lower, upper)
ALBEDOS = ("rho_out", "rho_wall", "rho_floor", "rho_cav")
NUISANCE_SPEC: dict[str, tuple[float, float, float]] = {
    "rho_out": (80.0, 0.0, 2000.0),  # rim lip + outer wall, ST reflectance-% units
    "rho_wall": (80.0, 0.0, 2000.0),  # inner wall (direct)
    "rho_floor": (80.0, 0.0, 2000.0),  # floor (direct)
    "rho_cav": (80.0, 0.0, 2000.0),  # cavity multi-bounce light
    "mp_tau": (1.0, 0.05, 6.0),  # cavity delay exponential constant (bins)
    "mp_delay0": (0.5, 0.0, 4.0),  # cavity minimum extra delay (bins)
    "taper": (0.15, 0.0, 0.4),  # outer radius decrease per mm of depth
    "floor_recess": (7.0, 0.0, 25.0),  # mm above tray
    "eta": (0.05, 0.0, 0.6),  # glare halo fraction
    "sigma_halo": (1.0, 0.3, 8.0),  # zones
    "model_err": (0.03, 0.002, 0.3),  # fractional model error in the likelihood
}


class Nuisance(torch.nn.Module):
    """Box-constrained nuisance parameters (sigmoid reparametrisation)."""

    def __init__(self, init: dict[str, float] | None = None, fixed: set[str] | None = None,
                 spec: dict[str, tuple[float, float, float]] | None = None):
        super().__init__()
        init = init or {}
        self.fixed = set(fixed or ())
        self.spec = spec or NUISANCE_SPEC
        self.raw = torch.nn.ParameterDict()
        for k, (d, lo, hi) in self.spec.items():
            v = float(np.clip(init.get(k, d), lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo)))
            u = (v - lo) / (hi - lo)
            self.raw[k] = torch.nn.Parameter(torch.tensor(math.log(u / (1 - u)), dtype=torch.float32),
                                             requires_grad=k not in self.fixed)

    def __getitem__(self, k: str) -> torch.Tensor:
        _, lo, hi = self.spec[k]
        return lo + (hi - lo) * torch.sigmoid(self.raw[k])

    def set(self, k: str, v: float) -> None:
        """Set a parameter value (clipped inside its bounds)."""
        _, lo, hi = self.spec[k]
        vv = min(max(float(v), lo + 1e-4 * (hi - lo)), hi - 1e-4 * (hi - lo))
        u = (vv - lo) / (hi - lo)
        self.raw[k].data.fill_(math.log(u / (1 - u)))

    def as_dict(self) -> dict[str, float]:
        return {k: float(self[k]) for k in self.spec}


def _rotation_to_z(n: np.ndarray) -> np.ndarray:
    """Rotation matrix mapping unit vector ``n`` to +z (Rodrigues)."""
    n = n / np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    s, c = np.linalg.norm(v), float(n @ z)
    if s < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)


class CupForwardModel(torch.nn.Module):
    """Renders (F,R,C,B) CNH histograms for per-frame cup states ``(cx, cy, H)``."""

    # component name -> linear albedo parameter (solved in closed form by solve_albedos)
    ALBEDO_MAP = {"out": "rho_out", "wall": "rho_wall", "floor": "rho_floor", "cav": "rho_cav"}
    SPEC = NUISANCE_SPEC
    material = "paper"

    def new_nuisance(self, init: dict[str, float] | None = None, fixed: set[str] | None = None) -> "Nuisance":
        """Nuisance parameter set matching this model."""
        return Nuisance(init, fixed, spec=self.SPEC).to(self.dev)

    def __init__(self, calib: SensorCalib, cup: CupSpec | None = None, n_sub: int = 12,
                 device: str | torch.device = "cuda", dtype: torch.dtype = torch.float32,
                 softness: float = 0.7, robust_c: float | None = None):
        super().__init__()
        self.robust_c = robust_c
        # soft ray classification: sigmoid width = softness * sub-ray spacing at the surface depth
        self.spacing_tan = 2 * math.tan(math.radians(calib.fov_deg) / 2) / calib.bg_hist.shape[0] / n_sub
        self.softness = softness
        self.calib = calib
        self.cup = cup or CupSpec()
        self.dev, self.dt = torch.device(device), dtype
        R, C, B = calib.bg_hist.shape
        self.R, self.C, self.B = R, C, B
        d, w = zone_sub_rays(R, C, calib.fov_deg, n_sub, device="cpu", dtype=torch.float64)
        N = np.array([-calib.tilt_gx, -calib.tilt_gy, 1.0])
        Nn = np.linalg.norm(N)
        rot = torch.as_tensor(_rotation_to_z(N / Nn))
        self.D = float(calib.tray_depth_mm / Nn)  # perpendicular sensor-tray distance
        d_t = d @ rot.T  # tray-frame ray directions
        self.register_buffer("dirs", d_t.to(device, dtype))
        self.register_buffer("w", w.to(device, dtype))
        self.register_buffer("rot", rot.to(device, dtype))
        # Sensor gain: tray amplitude / (ST reflectance * <cos/t^2>) is nearly flat (tray texture removed);
        # model it smoothly as G0 * cos(theta)^k so it extrapolates to zones without clean tray returns.
        # Albedos rho are therefore in ST reflectance-% units.
        t_tray = self.D / d_t[..., 2]
        geo = ((d_t[..., 2] / t_tray**2) * w).sum(-1).numpy()  # (R,C)
        known = np.isfinite(calib.bg_amp) & (calib.bg_reflectance > 5)
        Gk = calib.bg_amp[known] / (calib.bg_reflectance[known] * geo[known])
        cos_c = d[..., 2].mean(-1).numpy()
        X = np.stack([np.ones_like(cos_c), np.log(cos_c)], -1)
        coef, *_ = np.linalg.lstsq(X[known], np.log(Gk), rcond=None)
        self.register_buffer("G", torch.as_tensor(np.exp(X @ coef), device=device, dtype=dtype))
        self.gain_fit_coef = coef
        bg = calib.bg_hist
        ped = bg[..., :2].mean(-1, keepdims=True)
        self.register_buffer("bg_sig", torch.as_tensor(bg - ped, device=device, dtype=dtype))
        self.register_buffer("zone_off", torch.as_tensor(calib.zone_onset_offset, device=device, dtype=dtype))
        grid = torch.arange(GRID_MIN, GRID_MAX + 1e-9, GRID_STEP, dtype=torch.float64)
        self.register_buffer("grid", grid.to(device, dtype))
        self.irf_p = calib.irf.tensor(dtype=torch.float64)
        M = binned_pulse(grid, B, self.irf_p)  # (G,B)
        self.register_buffer("M", M.to(device, dtype))
        u = (torch.arange(_MP_QUAD, dtype=torch.float64) + 0.5) / _MP_QUAD
        self.mp_q = (-torch.log1p(-u)).to(device, dtype)  # Exp(1) quantiles
        self._M_mp_cache: tuple | None = None

    # ------------------------------------------------------------ multipath
    def cavity_matrix(self, delay0: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """(G,B) pulse matrix for cavity returns delayed by ``delay0 + Exp(tau)`` bins."""
        key = (float(delay0), float(tau))
        grad = delay0.requires_grad or tau.requires_grad
        if not grad and self._M_mp_cache is not None and self._M_mp_cache[0] == key:
            return self._M_mp_cache[1]
        delays = delay0 + tau * self.mp_q  # (Q,)
        on = self.grid[:, None] + delays[None, :]  # (G,Q)
        out = binned_pulse(on, self.B, self.irf_p.to(self.dev, self.dt)).mean(1)  # (G,B)
        if not grad:
            self._M_mp_cache = (key, out.detach())
        return out

    # ------------------------------------------------------------ geometry
    def trace(self, state: torch.Tensor, nu: Nuisance) -> dict[str, torch.Tensor]:
        """Soft ray classification for states (F,3)=[cx,cy,H]. All outputs (F,R,C,S).

        Returns per-type membership weights ``p_*`` (lip, wall, floor, outer, bg; summing
        to 1), ray lengths ``t_*`` and incidence cosines ``cos_*``. Memberships are
        sigmoids of signed radial distances with width ``softness * ray spacing``, so the
        rendered histograms are smooth in (cx, cy, H) and the nuisance geometry.
        """
        cup = self.cup
        d = self.dirs[None]  # 1,R,C,S,3
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        cx = state[:, 0].view(-1, 1, 1, 1)
        cy = state[:, 1].view(-1, 1, 1, 1)
        H = state[:, 2].view(-1, 1, 1, 1)
        D = self.D
        z_top = D - H
        z_floor = D - torch.minimum(nu["floor_recess"], 0.8 * H)  # floor stays below the rim for tiny H
        taper = nu["taper"]
        b = -taper  # dr/dz

        def radial(t):
            return torch.sqrt(((t * dx - cx) ** 2 + (t * dy - cy) ** 2).clamp_min(1e-8))

        def soft(x, width):
            return torch.sigmoid(x / width)

        t_top = z_top / dz
        rho_top = radial(t_top)
        s_top = self.softness * self.spacing_tan * z_top
        p_in = soft(cup.r_top_inner - rho_top, s_top)
        p_outside = soft(rho_top - cup.r_top_outer, s_top)
        p_lip = (1 - p_in - p_outside).clamp_min(0)

        def cone_quadratic(r0):
            c0 = r0 - b * z_top  # r(t) = c0 + c1 t
            c1 = b * dz
            A = dx**2 + dy**2 - c1**2
            Bh = cx * dx + cy * dy + c0 * c1
            Cc = cx**2 + cy**2 - c0**2
            return A, Bh, Cc, c0, c1

        def first_root_after(A, Bh, Cc, t_min, t_fallback):
            disc = Bh**2 - A * Cc
            sq = torch.sqrt(disc.clamp_min(1e-8))
            A_safe = torch.where(A.abs() < 1e-9, torch.full_like(A, 1e-9), A)
            t1, t2 = (Bh - sq) / A_safe, (Bh + sq) / A_safe
            lo, hi = torch.minimum(t1, t2), torch.maximum(t1, t2)
            eps = 1e-3
            t = torch.where(lo > t_min + eps, lo, torch.where(hi > t_min + eps, hi, t_fallback))
            return torch.where(disc > 0, t, t_fallback)

        # ---- inside the opening: inner wall vs floor
        t_floor = z_floor / dz
        r_in_floor = cup.r_top_inner + b * (z_floor - z_top)
        s_floor = self.softness * self.spacing_tan * z_floor
        p_floor_in = soft(r_in_floor - radial(t_floor), s_floor)
        A, Bh, Cc, _, _ = cone_quadratic(cup.r_top_inner)
        t_wall = first_root_after(A, Bh, Cc, t_top, t_floor)
        t_wall = torch.minimum(t_wall, t_floor)
        # ---- outside the rim: outer wall (near side, off-axis cups) vs background
        t_tray = D / dz
        A, Bh, Cc, c0, c1 = cone_quadratic(cup.r_top_outer)

        def fq(t):
            return A * t**2 - 2 * Bh * t + Cc  # rho^2 - r^2

        t_star = torch.where(A > 1e-9, Bh / A.clamp_min(1e-9), t_top).clamp(t_top, t_tray)
        f_min = torch.minimum(torch.minimum(fq(t_top), fq(t_tray)), fq(t_star))
        r_mid = (c0 + c1 * t_star).clamp_min(1.0)
        p_outer_out = soft(-f_min / (2 * r_mid), s_top)
        t_outer = first_root_after(A, Bh, Cc, t_top, t_star)

        def wall_cos(t):
            px, py = t * dx - cx, t * dy - cy
            rr = torch.sqrt((px**2 + py**2).clamp_min(1e-8))
            nz = taper.expand_as(rr)
            n = torch.stack([px / rr, py / rr, nz], -1)
            n = n / n.norm(dim=-1, keepdim=True)
            return (d * n).sum(-1).abs()

        return {
            "p_lip": p_lip, "p_wall": p_in * (1 - p_floor_in), "p_floor": p_in * p_floor_in,
            "p_outer": p_outside * p_outer_out, "p_bg": p_outside * (1 - p_outer_out),
            "t_lip": t_top, "t_wall": t_wall, "t_floor": t_floor, "t_outer": t_outer,
            "cos_flat": dz.expand_as(t_top), "cos_wall": wall_cos(t_wall), "cos_outer": wall_cos(t_outer),
        }

    # ------------------------------------------------------------ rendering
    def _splat(self, onset: torch.Tensor, amp: torch.Tensor) -> torch.Tensor:
        """Linear splat of per-ray (F,R,C,S) onsets/amps onto the onset grid -> (F,R,C,G)."""
        onset, amp = torch.broadcast_tensors(onset, amp)
        F, R, C, S = onset.shape
        G = self.grid.numel()
        x = torch.nan_to_num((onset - GRID_MIN) / GRID_STEP, nan=0.0).clamp(0, G - 1.001)
        amp = torch.nan_to_num(amp, nan=0.0, posinf=0.0, neginf=0.0)
        i0 = x.floor()
        fr = x - i0
        i0 = i0.long()
        out = torch.zeros(F * R * C, G, device=onset.device, dtype=onset.dtype)
        a = amp.reshape(F * R * C, S)
        out.scatter_add_(1, i0.reshape(F * R * C, S), a * (1 - fr).reshape(F * R * C, S))
        out.scatter_add_(1, (i0 + 1).reshape(F * R * C, S), a * fr.reshape(F * R * C, S))
        return out.view(F, R, C, G)

    def _halo(self, h: torch.Tensor, eta: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Spatial glare: (1-eta)*h + eta*GaussianBlur(h) over the zone grid (zero outside FoV)."""
        F, R, C, B = h.shape
        k = torch.arange(-3, 4, device=h.device, dtype=h.dtype)
        g = torch.exp(-0.5 * (k / sigma) ** 2)
        g = g / g.sum()
        x = h.permute(0, 3, 1, 2).reshape(F * B, 1, R, C)
        x = torch.nn.functional.conv2d(x, g.view(1, 1, -1, 1), padding=(3, 0))
        x = torch.nn.functional.conv2d(x, g.view(1, 1, 1, -1), padding=(0, 3))
        blur = x.view(F, B, R, C).permute(0, 2, 3, 1)
        return (1 - eta) * h + eta * blur

    def components(self, state: torch.Tensor, nu: Nuisance) -> dict[str, torch.Tensor]:
        """Unit-albedo cup components (after halo) and the visible-background term.

        Returns dict with ``out``, ``wall``, ``floor``, ``cav`` (F,R,C,B), ``bg`` (F,R,C,B)
        = vis * empty-scene signal, ``vis`` (F,R,C) and the trace dict ``tr``.
        """
        state = state.to(self.dev, self.dt)
        tr = self.trace(state, nu)
        w = self.w[None]
        k0, mpb = self.calib.k0, self.calib.mm_per_bin
        zo = self.zone_off[None, :, :, None]
        G = self.G[None, :, :, None]

        def splat(t, a):
            return self._splat(k0 + t / mpb + zo, w * G * a / t**2)

        M_cav = self.cavity_matrix(nu["mp_delay0"], nu["mp_tau"])
        comps = {
            "out": (splat(tr["t_lip"], tr["p_lip"] * tr["cos_flat"])
                    + splat(tr["t_outer"], tr["p_outer"] * tr["cos_outer"])) @ self.M,
            "wall": splat(tr["t_wall"], tr["p_wall"] * tr["cos_wall"]) @ self.M,
            "floor": splat(tr["t_floor"], tr["p_floor"] * tr["cos_flat"]) @ self.M,
            "cav": (splat(tr["t_wall"], tr["p_wall"]) + splat(tr["t_floor"], tr["p_floor"])) @ M_cav,
        }
        comps = {k: self._halo(v, nu["eta"], nu["sigma_halo"]) for k, v in comps.items()}
        vis = (w * tr["p_bg"]).sum(-1)
        comps["bg"] = vis[..., None] * self.bg_sig[None]
        comps["vis"] = vis
        comps["tr"] = tr
        return comps

    def combine(self, comps: dict, nu: Nuisance, pedestal: torch.Tensor | None = None) -> torch.Tensor:
        """Sum components with the nuisance albedos (+ pedestal)."""
        h = comps["bg"]
        for k, a in self.ALBEDO_MAP.items():
            h = h + nu[a] * comps[k]
        if pedestal is not None:
            h = h + pedestal[..., None]
        return h

    def forward(self, state: torch.Tensor, nu: Nuisance, pedestal: torch.Tensor | None = None,
                return_parts: bool = False):
        """Render histograms for states (F,3). ``pedestal`` (F,R,C) is added if given."""
        comps = self.components(state, nu)
        h = self.combine(comps, nu, pedestal)
        if return_parts:
            return h, comps
        return h

    # ------------------------------------------------------------ likelihood
    def nll(self, h_obs: torch.Tensor, h_mod: torch.Tensor, nu: Nuisance,
            zone_weight: torch.Tensor | None = None) -> torch.Tensor:
        """Per-frame negative log-likelihood (F,).

        Gaussian per bin with variance = noise model + (model_err * m)^2. If
        ``self.robust_c`` is set, each zone's chi^2 is passed through
        ``c * log(1 + chi2 / c)`` so zones the model cannot explain (e.g. a hand) are
        down-weighted.
        """
        nm = self.calib.noise
        m = h_mod.clamp_min(0)
        var = nm.a * m + nm.b * m**2 + nm.c + (nu["model_err"] * m) ** 2 + 0.05
        chi2 = ((h_obs - h_mod) ** 2 / var).sum(-1)  # F,R,C
        if self.robust_c:
            chi2 = self.robust_c * torch.log1p(chi2 / self.robust_c)
        z = 0.5 * (chi2 + torch.log(var).sum(-1))
        if zone_weight is not None:
            z = z * zone_weight[None]
        return z.sum((1, 2))


def frame_pedestal(h: torch.Tensor) -> torch.Tensor:
    """Per-zone pedestal estimate from the first two CNH bins (empty for any rim deeper than ~90 mm)."""
    return h[..., :2].mean(-1)


@torch.no_grad()
def solve_albedos(fm: CupForwardModel, h_obs: torch.Tensor, state: torch.Tensor, nu: Nuisance,
                  pedestal: torch.Tensor | None = None, n_iter: int = 3) -> dict[str, float]:
    """Global non-negative weighted least-squares albedos (shared by all frames), set into ``nu``.

    Weights are inverse noise variance evaluated at the current model (iterated).
    """
    ped = frame_pedestal(h_obs) if pedestal is None else pedestal
    comps = fm.components(state, nu)
    keys = list(fm.ALBEDO_MAP)
    A = torch.stack([comps[k].reshape(-1) for k in keys], 1).double()
    base = (ped[..., None] + comps["bg"]).reshape(-1).double()
    y = h_obs.reshape(-1).double() - base
    h_mod = fm.combine(comps, nu, ped).reshape(-1).double()
    for _ in range(n_iter):
        nm = fm.calib.noise
        var = nm.a * h_mod.clamp_min(0) + nm.b * h_mod.clamp_min(0) ** 2 + nm.c
        var = var + (nu["model_err"].double() * h_mod.clamp_min(0)) ** 2 + 0.05
        wts = 1 / var.sqrt()
        active = torch.ones(len(keys), dtype=torch.bool, device=A.device)
        x = torch.zeros(len(keys), dtype=torch.float64, device=A.device)
        for _ in range(len(keys)):
            sol = torch.linalg.lstsq(A[:, active] * wts[:, None], y * wts).solution
            x = torch.zeros_like(x)
            x[active] = sol
            if (x[active] >= 0).all():
                break
            active &= x > 0
        h_mod = A @ x + base
    names = [fm.ALBEDO_MAP[k] for k in keys]
    for k, v in zip(names, x.tolist()):
        nu.set(k, v)
    return {k: float(v) for k, v in zip(names, x.tolist())}
