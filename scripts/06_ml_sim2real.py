"""Phase 6: sim-to-real ML arm (CNN trained on synthetic data only), LORO-consistent.

The simulator's reference nuisance is self-calibrated (label-free) on the static
recordings not held out, exactly as in the physics LORO. Folds:
``static_i`` held out -> reference from the other 3 statics; motion and empty-tray
recordings -> reference from all 4 statics. No real labels are used for training or
model selection.

Optuna (``--trials``) tunes architecture/optimisation hyper-parameters on the all-static
fold with a label-free objective: synthetic validation MAE + the frame-to-frame
jitter of predictions on the real static recordings.

Writes ``experiments/<date>_ml_loro/`` (predictions, optuna.db, histories) and ``models/ml_*.pt``.
"""

from __future__ import annotations

import argparse
import dataclasses

import numpy as np
import optuna
import pandas as pd
import torch

from cupheight import PROJECT_ROOT, RECORDINGS_DIR
from cupheight.calib import build_sensor_calib
from cupheight.forward_model import CupForwardModel
from cupheight.io import STUDY1_VESSELS, load_all
from cupheight.ml.train import TrainConfig, make_dataset, predict, synth_batch, train
from cupheight.physics import PhysicsConfig, PhysicsEstimator
from cupheight.utils import make_run_dir, provenance, seed_everything, write_json


def real_predictions(net, fm, recs) -> pd.DataFrame:
    rows = []
    for r in recs:
        o = predict(net, torch.as_tensor(r.hist, device=fm.dev, dtype=fm.dt))
        present = o["logit"] > 0
        rows.append(pd.DataFrame({
            "recording": r.name, "frame": np.arange(r.n_frames), "t": r.t, "H_fit": o["H"],
            "sigma_H": np.exp(o["log_sigma"]), "present": present, "H_hat": np.where(present, o["H"], 0.0),
            "p_present": 1 / (1 + np.exp(-o["logit"])), "label_height_mm": r.label_height_mm,
        }))
    return pd.concat(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--trial_steps", type=int, default=1500)
    ap.add_argument("--final_steps", type=int, default=4000)
    args = ap.parse_args()
    seed_everything(0)
    out = make_run_dir("ml_loro")
    recs = load_all(vessels=STUDY1_VESSELS)
    base = [r for n, r in recs.items() if n.startswith("base_")]
    static = [r for n, r in recs.items() if n.startswith("paper_static")]
    cal = build_sensor_calib(base, noise_recs=base + static)

    def reference(train_recs):
        est = PhysicsEstimator(cal, PhysicsConfig())
        info = est.calibrate(train_recs, "selfcal")
        fm = CupForwardModel(cal, n_sub=8, robust_c=est.config.robust_c)  # lighter renderer for synthesis
        return fm, info["nuisance"]

    folds = {"all_static": [r for r in recs.values() if not r.name.startswith("paper_static")]}
    for s in static:
        folds[f"wo_{s.name}"] = [s]

    fm_all, ref_all = reference(static)
    rng = np.random.default_rng(123)
    gen = torch.Generator(device=fm_all.dev).manual_seed(123)
    val = synth_batch(fm_all, ref_all, TrainConfig(hand_prob=0.3), 2048, rng, gen)
    data_all = make_dataset(fm_all, ref_all, TrainConfig())

    def objective(trial: optuna.Trial) -> float:
        cfg = TrainConfig(
            steps=args.trial_steps, lr=trial.suggest_float("lr", 5e-4, 5e-3, log=True),
            width=trial.suggest_categorical("width", [32, 48, 64]), depth=trial.suggest_int("depth", 2, 4),
            dropout=trial.suggest_float("dropout", 0.0, 0.3),
            weight_decay=trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True), seed=trial.number,
        )
        net, hist = train(fm_all, cfg, data_all, val=val, log_every=args.trial_steps)
        p = real_predictions(net, fm_all, static)
        jitter = float(p.groupby("recording")["H_fit"].std().mean())
        trial.set_user_attr("val_mae", hist[-1]["val_mae"])
        trial.set_user_attr("real_static_jitter", jitter)
        return hist[-1]["val_mae"] + jitter

    best_params = {}
    if args.trials > 0:
        study = optuna.create_study(direction="minimize", study_name="ml_hparams",
                                    storage=f"sqlite:///{out / 'optuna.db'}", load_if_exists=True,
                                    sampler=optuna.samplers.TPESampler(seed=0))
        study.optimize(objective, n_trials=args.trials)
        best_params = study.best_params
        study.trials_dataframe().to_csv(out / "optuna_trials.csv", index=False)
        print("best", study.best_value, best_params)

    final_cfg = dataclasses.replace(TrainConfig(steps=args.final_steps), **best_params)
    preds, hists = [], {}
    for fold, test in folds.items():
        if fold == "all_static":
            fm, ref, data = fm_all, ref_all, data_all
        else:
            fm, ref = reference([s for s in static if s.name != test[0].name])
            data = make_dataset(fm, ref, final_cfg)
        net, hist = train(fm, final_cfg, data, val=val if fold == "all_static" else None)
        hists[fold] = hist
        torch.save({"state_dict": net.state_dict(), "config": final_cfg.to_dict(), "reference_nuisance": ref},
                   PROJECT_ROOT / "models" / f"ml_{fold}.pt")
        p = real_predictions(net, fm, test)
        p["fold"] = fold
        preds.append(p)
        print(fold, p[p.present].groupby("recording")["H_fit"].median().round(1).to_dict(), flush=True)
    pred = pd.concat(preds)
    pred["estimator"] = "ml_cnn_sim2real"
    pred.to_csv(out / "predictions.csv", index=False)
    write_json(out / "config.json", {"final_config": final_cfg.to_dict(), "histories": hists,
                                     "provenance": provenance([RECORDINGS_DIR / f"{r.name}.h5" for r in recs.values()])})
    print("wrote", out)


if __name__ == "__main__":
    main()
