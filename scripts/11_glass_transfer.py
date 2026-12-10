"""Study 2, Phase g-transfer: apply the Study 1 (paper-only) estimators unchanged to the glass mug.

All Study 1 estimators are calibrated on paper/empty recordings only, so no glass
recording is ever in a training set (no leakage). Uses:

* B0 constant 99 mm, B1 standard ranging, B2 CNH leading edge, B3 residual energy (paper-scaled);
* physics forward model (paper cup geometry), selfcal and anchored on the 4 paper statics;
* the sim-to-real CNN ``models/ml_all_static.pt``.

Writes ``experiments/<date>_glass_transfer/{predictions.csv, metrics.csv}``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from cupheight import PROJECT_ROOT, RECORDINGS_DIR
from cupheight.baselines import b0_constant, b1_standard_ranging, b2_leading_edge, b3_residual_energy, fit_b3_scale
from cupheight.calib import build_sensor_calib
from cupheight.evaluate import evaluate
from cupheight.forward_model import CupForwardModel
from cupheight.io import load_all
from cupheight.ml.model import HeightNet
from cupheight.ml.train import predict
from cupheight.physics import PhysicsConfig, PhysicsEstimator
from cupheight.utils import make_run_dir, provenance, seed_everything, write_json


def main() -> None:
    seed_everything(0)
    out = make_run_dir("glass_transfer")
    recs = load_all(vessels=("none", "paper", "glass"))
    base = [r for n, r in recs.items() if n.startswith("base_")]
    pstatic = [r for n, r in recs.items() if n.startswith("paper_static")]
    glass = [r for n, r in recs.items() if n.startswith("glass")]
    cal = build_sensor_calib(base, noise_recs=base + pstatic)
    base_dist = np.median(np.concatenate([b.distance[..., 0] for b in base]), 0)
    scale = fit_b3_scale(pstatic, cal)
    rows = []

    def add(df, name, rec):
        df["estimator"] = name
        df["label_height_mm"] = rec.label_height_mm
        rows.append(df)

    for r in glass:
        add(b0_constant(r), "B0_constant", r)
        add(b1_standard_ranging(r, cal, base_dist), "B1_std_ranging", r)
        add(b2_leading_edge(r, cal), "B2_leading_edge", r)
        add(b3_residual_energy(r, cal, scale), "B3_residual_energy", r)

    infos = {}
    for mode in ("selfcal", "anchored"):
        est = PhysicsEstimator(cal, PhysicsConfig())
        infos[mode] = est.calibrate(pstatic, mode)
        for r in glass:
            add(est.predict(r), f"physics_{mode}", r)
            print(mode, r.name, flush=True)

    ck = torch.load(PROJECT_ROOT / "models" / "ml_all_static.pt", weights_only=False)
    fm = CupForwardModel(cal, n_sub=8)
    c = ck["config"]
    net = HeightNet(torch.zeros_like(fm.bg_sig), c["width"], c["depth"], c["dropout"]).to(fm.dev)
    net.load_state_dict(ck["state_dict"])
    for r in glass:
        o = predict(net, torch.as_tensor(r.hist, device=fm.dev, dtype=fm.dt))
        pres = o["logit"] > 0
        add(pd.DataFrame({"recording": r.name, "frame": np.arange(r.n_frames), "t": r.t, "H_fit": o["H"],
                          "sigma_H": np.exp(o["log_sigma"]), "present": pres, "H_hat": np.where(pres, o["H"], 0.0)}),
            "ml_cnn_sim2real", r)

    pred = pd.concat(rows, ignore_index=True)
    pred.to_csv(out / "predictions.csv", index=False)
    m = evaluate(pred)
    m.to_csv(out / "metrics.csv", index=False)
    med = pred[pred.present].groupby(["estimator", "recording"])["H_hat"].median().unstack(0).round(1)
    med.to_csv(out / "per_recording_median.csv")
    write_json(out / "info.json", {"physics_calibrations": infos, "b3_scale": scale,
                                   "provenance": provenance([RECORDINGS_DIR / f"{r.name}.h5" for r in glass])})
    print(m[["estimator", "subset", "bias", "mae", "p95_abs", "within_rec_std", "abstain_rate"]].round(1).to_string(index=False))
    print(med)


if __name__ == "__main__":
    main()
