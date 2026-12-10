"""Study 2, Phase g-ml: mixed-material sim-to-real CNN (paper + clear glass + empty, with hand clutter).

* Paper synthesis: Study 1 forward model; reference nuisance self-calibrated (label-free)
  on the paper static recordings not held out (LORO folds as in Study 1).
* Glass synthesis: :func:`cupheight.synth.render_glass` with label-free priors
  (:data:`GLASS_PRIOR`); generated once and shared by all folds (no glass recording or
  label is used to build it).
* Empty frames and hand clutter as in Study 1.
* Architecture / optimiser: Study 1 Optuna best (no re-tuning on real data).

Folds: ``wo_paper_static_i`` (tests that recording), ``all`` (tests every other
recording, including all glass recordings). Writes ``experiments/<date>_ml_v2/predictions.csv``
and ``models/ml_v2_*.pt``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import pandas as pd
import torch

from cupheight import PROJECT_ROOT, RECORDINGS_DIR
from cupheight.calib import build_sensor_calib
from cupheight.forward_model import CupForwardModel
from cupheight.glass_model import GlassForwardModel
from cupheight.io import load_all
from cupheight.ml.train import TrainConfig, make_dataset, predict, train
from cupheight.physics import PhysicsConfig, PhysicsEstimator
from cupheight.synth import GLASS_PRIOR, add_hand, render_glass
from cupheight.utils import EXPERIMENTS_DIR, make_run_dir, provenance, seed_everything, write_json


def study1_hparams() -> dict:
    """Best Study 1 Optuna parameters (falls back to defaults)."""
    cands = sorted(EXPERIMENTS_DIR.glob("*_ml_loro/config.json"))
    if not cands:
        return {}
    cfg = json.loads(cands[-1].read_text())["final_config"]
    return {k: cfg[k] for k in ("lr", "width", "depth", "dropout", "weight_decay")}


@torch.no_grad()
def glass_dataset(gfm: GlassForwardModel, n: int, seed: int, cfg: TrainConfig) -> tuple:
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=gfm.dev).manual_seed(seed)
    u = rng.uniform(*cfg.u_range, n)
    v = rng.uniform(*cfg.v_range, n)
    H = rng.uniform(*cfg.H_range, n)
    uvh = torch.tensor(np.stack([u, v, H], 1), device=gfm.dev, dtype=gfm.dt)
    hs = [render_glass(gfm, uvh[i:i + 256], gen, rng, noise=False) for i in range(0, n, 256)]
    h = torch.cat(hs)
    if cfg.hand_prob > 0:
        h, _ = add_hand(gfm, h, gen, cfg.hand_prob)
    return h, torch.as_tensor(H, device=gfm.dev, dtype=gfm.dt), torch.ones(n, dtype=torch.bool, device=gfm.dev)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_paper", type=int, default=40000)
    ap.add_argument("--n_glass", type=int, default=30000)
    ap.add_argument("--steps", type=int, default=5000)
    args = ap.parse_args()
    seed_everything(0)
    out = make_run_dir("ml_v2")
    recs = load_all(vessels=("none", "paper", "glass"))
    base = [r for n, r in recs.items() if n.startswith("base_")]
    pstatic = [r for n, r in recs.items() if n.startswith("paper_static")]
    cal = build_sensor_calib(base, noise_recs=base + pstatic)
    cfg = dataclasses.replace(TrainConfig(steps=args.steps, n_samples=args.n_paper, empty_prob=0.2), **study1_hparams())
    gfm = GlassForwardModel(cal, n_sub=8)
    t0 = time.time()
    g_data = glass_dataset(gfm, args.n_glass, seed=1, cfg=cfg)
    print(f"glass synthetic set: {args.n_glass} in {time.time() - t0:.0f}s", flush=True)

    folds = {"all": [r for r in recs.values() if not r.name.startswith("paper_static")]}
    for s in pstatic:
        folds[f"wo_{s.name}"] = [s]
    preds, infos = [], {}
    for fold, test in folds.items():
        train_paper = [s for s in pstatic if s not in test]
        est = PhysicsEstimator(cal, PhysicsConfig())
        info = est.calibrate(train_paper, "selfcal")
        fm = CupForwardModel(cal, n_sub=8)
        p_data = make_dataset(fm, info["nuisance"], cfg)
        data = tuple(torch.cat([a, b]) for a, b in zip(p_data, g_data))
        net, _ = train(fm, cfg, data)
        torch.save({"state_dict": net.state_dict(), "config": cfg.to_dict(), "paper_reference": info["nuisance"],
                    "glass_prior": GLASS_PRIOR}, PROJECT_ROOT / "models" / f"ml_v2_{fold}.pt")
        infos[fold] = {"paper_train": [r.name for r in train_paper], "paper_reference": info["nuisance"]}
        for r in test:
            o = predict(net, torch.as_tensor(r.hist, device=fm.dev, dtype=fm.dt))
            pres = o["logit"] > 0
            preds.append(pd.DataFrame({
                "recording": r.name, "frame": np.arange(r.n_frames), "t": r.t, "H_fit": o["H"],
                "sigma_H": np.exp(o["log_sigma"]), "present": pres, "H_hat": np.where(pres, o["H"], 0.0),
                "label_height_mm": r.label_height_mm, "fold": fold}))
        done = pd.concat(preds)
        print(fold, done[done.fold == fold].groupby("recording")["H_fit"].median().round(1).to_dict(), flush=True)
    pred = pd.concat(preds)
    pred["estimator"] = "ml_v2_cnn"
    pred.to_csv(out / "predictions.csv", index=False)
    write_json(out / "config.json", {"train_config": cfg.to_dict(), "glass_prior": GLASS_PRIOR, "folds": infos,
                                     "provenance": provenance([RECORDINGS_DIR / f"{r.name}.h5" for r in recs.values()])})
    print("wrote", out)


if __name__ == "__main__":
    main()
