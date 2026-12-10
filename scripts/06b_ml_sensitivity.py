"""Phase 6b: height sensitivity of the sim-trained CNN on a synthetic sweep (40-180 mm).

Uses the same sweep design as ``05_sensitivity.py`` (12 positions x 2 repeats per
height, nuisance jittered at scale 1 every 16 frames), with and without hand clutter.
Writes ``experiments/<date>_ml_sensitivity/{sweep.csv, summary.csv}``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from cupheight import PROJECT_ROOT
from cupheight.calib import SensorCalib
from cupheight.forward_model import CupForwardModel
from cupheight.ml.model import HeightNet
from cupheight.ml.train import predict
from cupheight.synth import add_hand, make_nuisance, render, sample_nuisance
from cupheight.utils import make_run_dir, seed_everything

HEIGHTS = (40.0, 60.0, 80.0, 99.0, 120.0, 140.0, 160.0, 180.0)


def main() -> None:
    seed_everything(0)
    out = make_run_dir("ml_sensitivity")
    ck = torch.load(PROJECT_ROOT / "models" / "ml_all_static.pt", weights_only=False)
    cal = SensorCalib.load(PROJECT_ROOT / "models" / "sensor_calib.npz")
    fm = CupForwardModel(cal, n_sub=12)
    cfg = ck["config"]
    net = HeightNet(torch.zeros_like(fm.bg_sig), cfg["width"], cfg["depth"], cfg["dropout"]).to(fm.dev)
    net.load_state_dict(ck["state_dict"])
    ref = ck["reference_nuisance"]
    rng = np.random.default_rng(0)
    gen = torch.Generator(device=fm.dev).manual_seed(0)
    U, V = rng.uniform(-0.25, 0.2, 12), rng.uniform(-0.3, 0.1, 12)
    meta = pd.DataFrame([(U[p], V[p], H) for H in HEIGHTS for p in range(12) for _ in range(2)], columns=["u", "v", "H"])
    uvh = torch.tensor(meta.to_numpy(), device=fm.dev, dtype=fm.dt)
    rows = []
    for hand in (0.0, 1.0):
        hs = []
        for i in range(0, len(uvh), 16):
            nu = make_nuisance(sample_nuisance(ref, rng, 1.0), fm.dev)
            hs.append(render(fm, nu, uvh[i:i + 16], gen))
        h = torch.cat(hs)
        if hand > 0:
            h, _ = add_hand(fm, h, gen, hand)
        o = predict(net, h)
        d = meta.copy()
        d["hand"] = hand > 0
        d["H_ml"] = o["H"]
        d["present"] = o["logit"] > 0
        rows.append(d)
    sweep = pd.concat(rows, ignore_index=True)
    sweep.to_csv(out / "sweep.csv", index=False)
    summ = []
    for hand, g in sweep.groupby("hand"):
        slope, icpt = np.polyfit(g["H"], g["H_ml"], 1)
        err = g["H_ml"] - g["H"]
        per = g.groupby("H")["H_ml"].agg(["mean", "std"])
        summ.append({"hand_clutter": hand, "slope": slope, "intercept": icpt, "mae": err.abs().mean(),
                     "bias": err.mean(), "rmse": float(np.sqrt((err**2).mean())), "presence_rate": g["present"].mean(),
                     **{f"bias@{int(H)}": per.loc[H, "mean"] - H for H in HEIGHTS},
                     **{f"std@{int(H)}": per.loc[H, "std"] for H in HEIGHTS}})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "summary.csv", index=False)
    print(summ.round(2).T)


if __name__ == "__main__":
    main()
