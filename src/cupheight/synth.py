"""Synthetic CNH data from the calibrated forward model (sensitivity study and ML training).

Everything runs on the GPU. Randomisation covers cup position/height, nuisance
parameters (around a calibrated set), sensor noise (measured noise model),
per-zone pedestal and optional hand-like clutter (bright near returns in the
front rows, as seen in the motion recordings).
"""

from __future__ import annotations

import numpy as np
import torch

from .fit import uvh_to_state
from .forward_model import GRID_MIN, GRID_STEP, NUISANCE_SPEC, CupForwardModel, Nuisance

# multiplicative (log-normal sigma) or additive jitter per nuisance parameter
NUISANCE_JITTER = {
    "rho_out": ("mul", 0.5), "rho_wall": ("add", 10.0), "rho_floor": ("mul", 0.3), "rho_cav": ("mul", 0.3),
    "mp_tau": ("mul", 0.3), "mp_delay0": ("add", 0.3), "taper": ("add", 0.04), "floor_recess": ("add", 4.0),
    "eta": ("mul", 0.3), "sigma_halo": ("mul", 0.3),
}


GLASS_NUISANCE_JITTER = {
    "rho_glint": ("mul", 0.8), "rho_base": ("mul", 0.6), "through_gain": ("mul", 0.3), "rho_cav": ("mul", 0.5),
    "lobe_deg": ("mul", 0.4), "base_lobe_deg": ("mul", 0.4), "through_delay": ("add", 0.1),
    "mp_tau": ("mul", 0.3), "mp_delay0": ("add", 0.3), "taper": ("add", 0.04), "floor_recess": ("add", 2.0),
    "eta": ("mul", 0.3), "sigma_halo": ("mul", 0.3),
}


def sample_nuisance(base: dict[str, float], rng: np.random.Generator, scale: float = 1.0,
                    spec: dict | None = None, jitter: dict | None = None) -> dict[str, float]:
    """Jittered copy of ``base`` within the spec bounds (default: paper model)."""
    spec = spec or NUISANCE_SPEC
    jitter = jitter or NUISANCE_JITTER
    out = dict(base)
    for k, (kind, s) in jitter.items():
        _, lo, hi = spec[k]
        v = base[k] * np.exp(rng.normal(0, s * scale)) if kind == "mul" else base[k] + rng.normal(0, s * scale)
        out[k] = float(np.clip(v, lo, hi))
    return out


def make_nuisance(values: dict[str, float], device, spec: dict | None = None) -> Nuisance:
    nu = Nuisance(init=values, spec=spec).to(device)
    for p in nu.parameters():
        p.requires_grad_(False)
    return nu


@torch.no_grad()
def add_noise(fm: CupForwardModel, h: torch.Tensor, gen: torch.Generator, gain_jitter: float = 0.01) -> torch.Tensor:
    """Gaussian noise with the measured variance model plus a per-frame global gain jitter."""
    nm = fm.calib.noise
    g = 1 + gain_jitter * torch.randn(h.shape[0], 1, 1, 1, device=h.device, generator=gen, dtype=h.dtype)
    m = h * g
    var = nm.a * m.clamp_min(0) + nm.b * m.clamp_min(0) ** 2 + nm.c
    return m + var.sqrt() * torch.randn(h.shape, device=h.device, generator=gen, dtype=h.dtype)


@torch.no_grad()
def pedestal(fm: CupForwardModel, n: int, gen: torch.Generator, sd: float = 0.15) -> torch.Tensor:
    """Per-zone pedestal (n,R,C) around the empty-scene pedestal."""
    base = torch.as_tensor(fm.calib.bg_hist[..., :2].mean(-1), device=fm.dev, dtype=fm.dt)
    return base[None] + sd * torch.randn(n, *base.shape, device=fm.dev, generator=gen, dtype=fm.dt)


@torch.no_grad()
def add_hand(fm: CupForwardModel, h: torch.Tensor, gen: torch.Generator, prob: float = 0.5,
             rows: tuple[int, int] = (4, 8)) -> tuple[torch.Tensor, torch.Tensor]:
    """Add hand-like clutter to a random subset of frames.

    A rectangle of zones within ``rows`` receives a bright planar return at 190-250 mm
    (amplitude 5-25x the tray return), occluding a random fraction of the background.
    Returns (histograms, hand mask (n,) bool).
    """
    n, R, C, B = h.shape
    has = torch.rand(n, device=h.device, generator=gen) < prob
    out = h.clone()
    bg = fm.bg_sig
    for i in torch.nonzero(has).flatten().tolist():
        r0 = int(torch.randint(rows[0], rows[1], (1,), generator=gen, device=h.device))
        c0 = int(torch.randint(0, C, (1,), generator=gen, device=h.device))
        hh = int(torch.randint(1, rows[1] - r0 + 1, (1,), generator=gen, device=h.device))
        ww = int(torch.randint(1, 5, (1,), generator=gen, device=h.device))
        r1, c1 = min(R, r0 + hh), min(C, c0 + ww)
        dist = 190 + 60 * torch.rand(1, device=h.device, generator=gen, dtype=h.dtype)
        onset = fm.calib.k0 + dist / fm.calib.mm_per_bin
        gi = int(((onset - GRID_MIN) / GRID_STEP).round().clamp(0, fm.M.shape[0] - 1))
        amp = 80 * (5 + 20 * torch.rand(1, device=h.device, generator=gen, dtype=h.dtype))
        frac = 0.3 + 0.7 * torch.rand(1, device=h.device, generator=gen, dtype=h.dtype)
        out[i, r0:r1, c0:c1] += frac * (amp * fm.M[gi] - bg[r0:r1, c0:c1])
    return out, has


@torch.no_grad()
def render(fm: CupForwardModel, nu: Nuisance, uvh: torch.Tensor, gen: torch.Generator,
           noise: bool = True, batch: int = 256) -> torch.Tensor:
    """Render (with pedestal and optional noise) histograms for (n,3) [u,v,H]; H<=0 means no cup."""
    out = []
    for i in range(0, uvh.shape[0], batch):
        s = uvh_to_state(fm, uvh[i:i + batch])
        empty = uvh[i:i + batch, 2] <= 0
        s[empty, 0] = 1e4
        s[empty, 2] = 50.0
        ped = pedestal(fm, s.shape[0], gen)
        h = fm(s, nu, ped)
        out.append(add_noise(fm, h, gen) if noise else h)
    return torch.cat(out)


def crb_height(fm: CupForwardModel, nu: Nuisance, uvh: torch.Tensor) -> np.ndarray:
    """Cramér-Rao bound on H (mm) for each (u,v,H) under the *sensor* noise model only.

    Fisher information over (u, v, H) from the autograd Jacobian of the noiseless
    model; nuisance parameters are treated as known (a lower bound).
    """
    nm = fm.calib.noise
    out = []
    for s in uvh:
        x = s.clone().double().requires_grad_(True)

        def f(xx):
            return fm(uvh_to_state(fm, xx[None]).to(fm.dt), nu)[0].reshape(-1)

        J = torch.autograd.functional.jacobian(f, x).double()  # (N,3)
        with torch.no_grad():
            m = f(x).double()
            var = nm.a * m.clamp_min(0) + nm.b * m.clamp_min(0) ** 2 + nm.c
            I = (J / var[:, None]).T @ J
            cov = torch.linalg.pinv(I)
        out.append(float(cov[2, 2].clamp_min(0).sqrt()))
    return np.array(out)


# ----------------------------------------------------------------------------- glass synthesis
GLASS_PRIOR = {
    # label-free statistics of the real glass recordings (FSB amplitudes, tray gains): wide ranges
    "glint_amp_log10": (0.5, 2.3),  # 3 .. 200 counts per glint
    "glint_prob": 0.75,  # each meridian glint present
    "extra_glints": (0, 3),  # additional weaker glints below the rim (handle, wall, base edge)
    "extra_amp_log10": (0.3, 1.6),
    "through_gain": (0.8, 3.0),
    "zone_gain_sigma": 0.35,  # per-zone log-normal variation of the through-glass light
    "rho_base_log10": (0.5, 2.5),
    "rho_cav_log10": (-0.5, 1.0),
    "spill": (0.0, 0.25),  # fraction of a glint leaking into a neighbouring zone
}


@torch.no_grad()
def render_glass(gfm, uvh: torch.Tensor, gen: torch.Generator, rng: np.random.Generator,
                 ref: dict[str, float] | None = None, noise: bool = True) -> torch.Tensor:
    """Synthetic clear-glass frames for (n,3) [u, v, H] (H > 0).

    Smooth components (through-glass tray light, base specular, cavity tail) come from
    :class:`~cupheight.glass_model.GlassForwardModel` with its ray-sampled glint switched
    off; rim glints are rendered analytically at the two rim points on the line through
    the sensor nadir and the cup axis (where a rounded lip is specular), plus random
    weaker glints below the rim. Priors: :data:`GLASS_PRIOR`.
    """
    from .fit import uvh_to_state
    from .glass_model import GLASS_NUISANCE_SPEC
    from .pulse import binned_pulse

    P = GLASS_PRIOR
    n = uvh.shape[0]
    R, C, B = gfm.R, gfm.C, gfm.B
    ref = dict(ref or {k: v[0] for k, v in GLASS_NUISANCE_SPEC.items()})
    out = torch.empty(n, R, C, B, device=gfm.dev, dtype=gfm.dt)
    te = torch.as_tensor(np.linspace(-1, 1, R + 1) * np.tan(np.radians(gfm.calib.fov_deg) / 2), device=gfm.dev)
    pitch = float(te[1] - te[0])
    irf = gfm.calib.irf.tensor().to(gfm.dev)
    zoff = gfm.zone_off
    for i in range(n):
        vals = sample_nuisance(ref, rng, 1.0, GLASS_NUISANCE_SPEC, GLASS_NUISANCE_JITTER)
        vals.update(rho_glint=0.0, through_gain=float(rng.uniform(*P["through_gain"])),
                    rho_base=float(10 ** rng.uniform(*P["rho_base_log10"])),
                    rho_cav=float(10 ** rng.uniform(*P["rho_cav_log10"])))
        nu = make_nuisance(vals, gfm.dev, GLASS_NUISANCE_SPEC)
        s = uvh_to_state(gfm, uvh[i:i + 1])
        comps = gfm.components(s, nu)
        zg = torch.exp(P["zone_gain_sigma"] * torch.randn(R, C, device=gfm.dev, generator=gen))
        comps["through"] = comps["through"] * zg[None, :, :, None]
        h = gfm.combine(comps, nu)[0]
        cx, cy, H = (float(x) for x in s[0])
        rr = np.hypot(cx, cy)
        dirn = np.array([cx, cy]) / rr if rr > 1e-3 else np.array([np.cos(rng.uniform(0, 2 * np.pi)),
                                                                    np.sin(rng.uniform(0, 2 * np.pi))])
        rho_mid = 0.5 * (gfm.cup.r_top_inner + gfm.cup.r_top_outer)
        pts = []
        for sgn in (-1.0, 1.0):
            if rng.uniform() < P["glint_prob"]:
                pts.append((cx + sgn * rho_mid * dirn[0], cy + sgn * rho_mid * dirn[1], gfm.D - H,
                            10 ** rng.uniform(*P["glint_amp_log10"])))
        for _ in range(rng.integers(P["extra_glints"][0], P["extra_glints"][1] + 1)):
            phi = rng.uniform(0, 2 * np.pi)
            hh = H * rng.uniform(0.2, 0.9)
            rad = gfm.cup.r_top_outer - gfm.cup.wall - rng.uniform(0, 10)
            pts.append((cx + rad * np.cos(phi), cy + rad * np.sin(phi), gfm.D - hh,
                        10 ** rng.uniform(*P["extra_amp_log10"])))
        for (x, y, z, a) in pts:
            p_t = torch.tensor([x, y, z], device=gfm.dev, dtype=gfm.dt)
            p_s = p_t @ gfm.rot
            u, v = float(p_s[0] / p_s[2]), float(p_s[1] / p_s[2])
            col = int(np.floor((u - float(te[0])) / pitch))
            row = int(np.floor((v - float(te[0])) / pitch))
            if not (0 <= row < R and 0 <= col < C):
                continue
            onset = gfm.calib.k0 + float(p_s.norm()) / gfm.calib.mm_per_bin + float(zoff[row, col])
            pulse = binned_pulse(torch.tensor([onset], device=gfm.dev, dtype=torch.float64), B, irf)[0].to(gfm.dt)
            spill = rng.uniform(*P["spill"])
            h[row, col] += (1 - spill) * a * pulse
            dr, dc = [(0, 1), (0, -1), (1, 0), (-1, 0)][rng.integers(4)]
            if 0 <= row + dr < R and 0 <= col + dc < C:
                h[row + dr, col + dc] += spill * a * pulse
        out[i] = h
    out = out + pedestal(gfm, n, gen)[..., None]
    return add_noise(gfm, out, gen) if noise else out
