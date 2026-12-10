"""Synthetic-data training loop for :class:`~cupheight.ml.model.HeightNet`."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from ..forward_model import CupForwardModel
from ..synth import add_hand, add_noise, make_nuisance, render, sample_nuisance
from .model import HeightNet, loss_fn


@dataclass
class TrainConfig:
    n_samples: int = 60000
    steps: int = 3000
    batch: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-4
    width: int = 48
    depth: int = 3
    dropout: float = 0.1
    nuisance_scale: float = 1.0
    hand_prob: float = 0.4
    empty_prob: float = 0.15
    H_range: tuple[float, float] = (20.0, 200.0)
    u_range: tuple[float, float] = (-0.45, 0.35)
    v_range: tuple[float, float] = (-0.45, 0.3)
    nuisance_every: int = 32
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@torch.no_grad()
def synth_batch(fm: CupForwardModel, ref_nuisance: dict, cfg: TrainConfig, n: int,
                rng: np.random.Generator, gen: torch.Generator, noise: bool = True,
                chunk: int = 2048) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Domain-randomised synthetic batch: (hist, H, present). ``noise=False`` keeps pedestal/clutter only."""
    if n > chunk:
        parts = [synth_batch(fm, ref_nuisance, cfg, min(chunk, n - i), rng, gen, noise) for i in range(0, n, chunk)]
        return tuple(torch.cat(x) for x in zip(*parts))
    u = rng.uniform(*cfg.u_range, n)
    v = rng.uniform(*cfg.v_range, n)
    H = rng.uniform(*cfg.H_range, n)
    present = rng.uniform(size=n) > cfg.empty_prob
    H = np.where(present, H, 0.0)
    uvh = torch.tensor(np.stack([u, v, H], 1), device=fm.dev, dtype=fm.dt)
    hs = []
    for i in range(0, n, cfg.nuisance_every):
        nu = make_nuisance(sample_nuisance(ref_nuisance, rng, cfg.nuisance_scale), fm.dev)
        hs.append(render(fm, nu, uvh[i:i + cfg.nuisance_every], gen, noise=False))
    h = torch.cat(hs)
    if cfg.hand_prob > 0:
        h, _ = add_hand(fm, h, gen, cfg.hand_prob)
    if noise:
        h = add_noise(fm, h, gen)
    return h, torch.as_tensor(H, device=fm.dev, dtype=fm.dt), torch.as_tensor(present, device=fm.dev)


def make_dataset(fm: CupForwardModel, ref_nuisance: dict, cfg: TrainConfig) -> tuple:
    """Noiseless (pedestal + clutter) synthetic training set kept on the GPU."""
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator(device=fm.dev).manual_seed(cfg.seed)
    return synth_batch(fm, ref_nuisance, cfg, cfg.n_samples, rng, gen, noise=False)


def train(fm: CupForwardModel, cfg: TrainConfig, data: tuple, val: tuple | None = None,
          log_every: int = 500) -> tuple[HeightNet, list[dict]]:
    """Train on a pre-generated synthetic set; fresh sensor noise is drawn for every minibatch."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device=fm.dev).manual_seed(cfg.seed + 1)
    h_all, H_all, p_all = data
    bg = fm.bg_sig + torch.as_tensor(fm.calib.bg_hist[..., :2].mean(-1, keepdims=True), device=fm.dev, dtype=fm.dt)
    net = HeightNet(bg, cfg.width, cfg.depth, cfg.dropout).to(fm.dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.steps)
    hist = []
    n = h_all.shape[0]
    for step in range(cfg.steps):
        idx = torch.randint(0, n, (cfg.batch,), device=fm.dev, generator=gen)
        h = add_noise(fm, h_all[idx], gen)
        net.train()
        loss = loss_fn(net(h), H_all[idx], p_all[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if val is not None and ((step + 1) % log_every == 0 or step + 1 == cfg.steps):
            hist.append({"step": step + 1, "loss": float(loss), **evaluate_synth(net, *val)})
    return net, hist


@torch.no_grad()
def predict(net: HeightNet, h: torch.Tensor, batch: int = 512) -> dict[str, np.ndarray]:
    net.eval()
    outs = [net(h[i:i + batch]) for i in range(0, h.shape[0], batch)]
    return {k: torch.cat([o[k] for o in outs]).cpu().numpy() for k in outs[0]}


@torch.no_grad()
def evaluate_synth(net: HeightNet, h: torch.Tensor, H: torch.Tensor, present: torch.Tensor) -> dict:
    o = predict(net, h)
    p = present.cpu().numpy().astype(bool)
    Hn = H.cpu().numpy()
    err = o["H"][p] - Hn[p]
    acc = float(((o["logit"] > 0) == p).mean())
    return {"val_mae": float(np.abs(err).mean()), "val_bias": float(err.mean()), "val_presence_acc": acc}
