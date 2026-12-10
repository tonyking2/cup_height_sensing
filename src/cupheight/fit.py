"""Analysis-by-synthesis fitting of the cup forward model to CNH frames.

Per-frame free parameters are optimised as ``(u, v, H)`` where ``(u, v)`` are the
tray-frame tangent coordinates of the rim centre (``cx = u*(D-H)``,
``cy = v*(D-H)``). This decorrelates lateral position from height: changing H
keeps the image of the rim fixed, as the data do.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .forward_model import CupForwardModel, Nuisance, frame_pedestal, solve_albedos

H_BOUNDS = (0.0, 230.0)
UV_BOUND = 0.8


@dataclass
class FitResult:
    """Per-frame fit results (numpy)."""

    state: np.ndarray  # (F,3) cx, cy, H  [mm, tray frame]
    uv: np.ndarray  # (F,2) rim-centre tangent coordinates
    nll: np.ndarray  # (F,)
    nll_per_start: np.ndarray  # (K,F)
    h_per_start: np.ndarray  # (K,F)
    starts: np.ndarray  # (K,)
    nuisance: dict


def sensor_tan_to_tray_tan(fm: CupForwardModel, uv_sensor: np.ndarray) -> np.ndarray:
    """Rotate sensor-frame tangent coordinates into the tray frame used by the model."""
    d = np.concatenate([uv_sensor, np.ones_like(uv_sensor[..., :1])], -1)
    rot = fm.rot.detach().cpu().double().numpy()
    dt = d @ rot.T
    return dt[..., :2] / dt[..., 2:3]


def uvh_to_state(fm: CupForwardModel, uvh: torch.Tensor) -> torch.Tensor:
    """(F,3) [u,v,H] -> (F,3) [cx,cy,H] (tray frame, mm)."""
    u = uvh[:, 0].clamp(-UV_BOUND, UV_BOUND)
    v = uvh[:, 1].clamp(-UV_BOUND, UV_BOUND)
    H = uvh[:, 2].clamp(*H_BOUNDS)
    z = fm.D - H
    return torch.stack([u * z, v * z, H], 1)


def optimise(
    fm: CupForwardModel, h_obs: torch.Tensor, uvh0: torch.Tensor, nu: Nuisance,
    n_steps: int = 150, lr_uv: float = 0.01, lr_h: float = 2.0, fit_nuisance: bool = False,
    lr_nu: float = 0.03, zone_weight: torch.Tensor | None = None, chunk: int = 96,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adam optimisation of per-frame (u,v,H) and optionally the nuisance. Returns (uvh, nll)."""
    ped = frame_pedestal(h_obs)
    uv = uvh0[:, :2].clone().requires_grad_(True)
    hh = uvh0[:, 2:3].clone().requires_grad_(lr_h > 0)
    groups = [{"params": [uv], "lr": lr_uv}]
    if lr_h > 0:
        groups.append({"params": [hh], "lr": lr_h})
    if fit_nuisance:
        groups.append({"params": [p for p in nu.parameters() if p.requires_grad], "lr": lr_nu})
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps, eta_min=0.0)
    F = h_obs.shape[0]
    for _ in range(n_steps):
        opt.zero_grad()
        for i in range(0, F, chunk):
            s = uvh_to_state(fm, torch.cat([uv[i:i + chunk], hh[i:i + chunk]], 1))
            loss = fm.nll(h_obs[i:i + chunk], fm(s, nu, ped[i:i + chunk]), nu, zone_weight).sum()
            loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        uvh = torch.cat([uv.clamp(-UV_BOUND, UV_BOUND), hh.clamp(*H_BOUNDS)], 1)
        nll = torch.cat([
            fm.nll(h_obs[i:i + chunk], fm(uvh_to_state(fm, uvh[i:i + chunk]), nu, ped[i:i + chunk]), nu, zone_weight)
            for i in range(0, F, chunk)
        ])
    return uvh.detach(), nll.detach()


@torch.no_grad()
def grid_search(
    fm: CupForwardModel, h_obs: torch.Tensor, uv0: torch.Tensor, nu: Nuisance,
    h_grid: tuple[float, ...], du: float = 0.2, step: float = 0.05, batch: int = 384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exhaustive coarse search of (u, v, H) around ``uv0`` per frame.

    Returns hypotheses (F,K,3) and their NLL (F,K) with K = n_u * n_v * len(h_grid).
    """
    F = h_obs.shape[0]
    offs = torch.arange(-du, du + 1e-9, step, device=fm.dev, dtype=fm.dt)
    U, V, Hh = torch.meshgrid(offs, offs, torch.as_tensor(h_grid, device=fm.dev, dtype=fm.dt), indexing="ij")
    hyp = torch.stack([U.reshape(-1), V.reshape(-1), Hh.reshape(-1)], 1)  # K,3
    K = hyp.shape[0]
    cand = hyp[None].repeat(F, 1, 1)
    cand[..., :2] += uv0[:, None, :]
    flat = cand.reshape(-1, 3)
    fidx = torch.arange(F, device=fm.dev).repeat_interleave(K)
    ped = frame_pedestal(h_obs)
    nll = torch.empty(F * K, device=fm.dev, dtype=fm.dt)
    for i in range(0, F * K, batch):
        sl = slice(i, i + batch)
        fi = fidx[sl]
        nll[sl] = fm.nll(h_obs[fi], fm(uvh_to_state(fm, flat[sl]), nu, ped[fi]), nu)
    return cand, nll.view(F, K)


def fit_frames(
    fm: CupForwardModel, h_obs: np.ndarray | torch.Tensor, uv0: np.ndarray, nu: Nuisance,
    h_starts: tuple[float, ...] = (50.0, 90.0, 130.0, 170.0), n_steps: int = 150,
    zone_weight: torch.Tensor | None = None, top_k: int = 3, grid_du: float = 0.2,
) -> FitResult:
    """Per-frame fit with fixed nuisance: coarse (u,v,H) grid search, then Adam refinement of
    the best hypothesis for each H start (``top_k`` best starts). Label-free: the H starts are a grid.
    """
    h = torch.as_tensor(h_obs, device=fm.dev, dtype=fm.dt)
    F = h.shape[0]
    uv0_t = torch.as_tensor(uv0, device=fm.dev, dtype=fm.dt)
    cand, gnll = grid_search(fm, h, uv0_t, nu, h_starts, du=grid_du)
    nH = len(h_starts)
    gnll_h = gnll.view(F, -1, nH)  # positions x H
    best_pos = gnll_h.argmin(1)  # F,nH
    per_h = gnll_h.min(1).values  # F,nH
    order = per_h.argsort(1)[:, :top_k]  # F,k
    res, nlls = [], []
    cand_h = cand.view(F, -1, nH, 3)
    for j in range(min(top_k, nH)):
        hj = order[:, j]
        pj = best_pos[torch.arange(F, device=fm.dev), hj]
        s0 = cand_h[torch.arange(F, device=fm.dev), pj, hj]
        uvh, nll = optimise(fm, h, s0, nu, n_steps=n_steps, zone_weight=zone_weight)
        res.append(uvh)
        nlls.append(nll)
    U = torch.stack(res)  # k,F,3
    L = torch.stack(nlls)  # k,F
    best = L.argmin(0)
    uvh = U[best, torch.arange(F, device=fm.dev)]
    st = uvh_to_state(fm, uvh)
    return FitResult(
        state=st.cpu().numpy(), uv=uvh[:, :2].cpu().numpy(), nll=L.min(0).values.cpu().numpy(),
        nll_per_start=L.cpu().numpy(), h_per_start=U[..., 2].cpu().numpy(),
        starts=np.array(h_starts), nuisance=nu.as_dict(),
    )


def fit_nuisance(
    fm: CupForwardModel, h_obs: np.ndarray | torch.Tensor, uv0: np.ndarray, nu: Nuisance,
    h_init: np.ndarray | float, n_steps: int = 400, fix_h: bool = False,
    zone_weight: torch.Tensor | None = None, lr_nu: float = 0.03,
) -> tuple[Nuisance, torch.Tensor, torch.Tensor]:
    """Jointly fit nuisance parameters and per-frame states on a calibration set of frames.

    If ``fix_h`` the per-frame H is held at ``h_init`` (label-anchored calibration);
    otherwise H is free (label-free self-calibration). Returns (nuisance, uvh, nll).
    """
    h = torch.as_tensor(h_obs, device=fm.dev, dtype=fm.dt)
    F = h.shape[0]
    uv = torch.as_tensor(uv0, device=fm.dev, dtype=fm.dt)
    H0 = torch.as_tensor(np.broadcast_to(np.asarray(h_init, float), (F,)).copy(), device=fm.dev, dtype=fm.dt)
    uvh0 = torch.cat([uv, H0[:, None]], 1)
    uvh, nll = optimise(fm, h, uvh0, nu, n_steps=n_steps, lr_h=0.0 if fix_h else 2.0,
                        fit_nuisance=True, lr_nu=lr_nu, zone_weight=zone_weight)
    return nu, uvh, nll


def profile_h(
    fm: CupForwardModel, h_obs: np.ndarray | torch.Tensor, uv0: np.ndarray, nu: Nuisance,
    h_grid: np.ndarray, n_steps: int = 100,
) -> np.ndarray:
    """Profile NLL over a grid of fixed H (u, v re-optimised). Returns (len(h_grid), F)."""
    h = torch.as_tensor(h_obs, device=fm.dev, dtype=fm.dt)
    F = h.shape[0]
    uv = torch.as_tensor(uv0, device=fm.dev, dtype=fm.dt)
    out = []
    for Hv in h_grid:
        s0 = torch.cat([uv, torch.full((F, 1), float(Hv), device=fm.dev, dtype=fm.dt)], 1)
        _, nll = optimise(fm, h, s0, nu, n_steps=n_steps, lr_h=0.0)
        out.append(nll.cpu().numpy())
    return np.array(out)


NONLINEAR_NUISANCE = ("taper", "floor_recess", "mp_tau", "mp_delay0", "eta", "sigma_halo")


def calibrate_nuisance(
    fm: CupForwardModel, h_obs: np.ndarray | torch.Tensor, uv0: np.ndarray, nu: Nuisance,
    h_init: np.ndarray | float, fix_h: bool = False, rounds: int = 8, steps_per_round: int = 60,
    free: tuple[str, ...] = NONLINEAR_NUISANCE, lr_nu: float = 0.03, lr_uv: float = 0.003,
    zone_weight: torch.Tensor | None = None, init_grid: bool = True,
) -> tuple[Nuisance, torch.Tensor, torch.Tensor, list[dict]]:
    """Alternating calibration: closed-form albedos <-> Adam on states + nonlinear nuisance.

    ``fix_h=True`` holds every frame's H at ``h_init`` (label-anchored); otherwise H is
    free (label-free self-calibration). Round 0 fits only albedos and position so the
    nonlinear parameters start from a sensible amplitude scale. Returns
    (nuisance, uvh, nll, history).
    """
    h = torch.as_tensor(h_obs, device=fm.dev, dtype=fm.dt)
    F = h.shape[0]
    uv = torch.as_tensor(uv0, device=fm.dev, dtype=fm.dt)
    H0 = torch.as_tensor(np.broadcast_to(np.asarray(h_init, float), (F,)).copy(), device=fm.dev, dtype=fm.dt)
    uvh = torch.cat([uv, H0[:, None]], 1)
    ped = frame_pedestal(h)
    hist = []
    if init_grid:
        alb = solve_albedos(fm, h, uvh_to_state(fm, uvh), nu, ped)
        cand, gnll = grid_search(fm, h, uv, nu, (float(H0.mean()),), du=0.2)
        uvh = cand[torch.arange(F, device=fm.dev), gnll.argmin(1)]
        uvh[:, 2] = H0
    for k, p in nu.raw.items():
        p.requires_grad_(False)
    nll = None
    for r in range(rounds):
        alb = solve_albedos(fm, h, uvh_to_state(fm, uvh), nu, ped)
        for k in free:
            nu.raw[k].requires_grad_(r > 0)
        uvh, nll = optimise(fm, h, uvh, nu, n_steps=steps_per_round, lr_uv=lr_uv,
                            lr_h=0.0 if fix_h else 2.0, fit_nuisance=r > 0, lr_nu=lr_nu,
                            zone_weight=zone_weight)
        hist.append({"round": r, "nll": float(nll.sum()), "H_mean": float(uvh[:, 2].mean()), **nu.as_dict()})
    solve_albedos(fm, h, uvh_to_state(fm, uvh), nu, ped)
    for k in free:
        nu.raw[k].requires_grad_(False)
    return nu, uvh, nll, hist
