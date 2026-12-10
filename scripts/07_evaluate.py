"""Phase 7/8: combine all LORO predictions, add temporal estimates, compute metrics and figures.

Reads the latest ``experiments/*_{physics_loro,baselines_loro,ml_loro}/predictions.csv``,
applies the settled-window estimator and the Kalman tracker, and writes
``experiments/<date>_evaluation/{metrics.csv, metrics.json, all_predictions.csv}``,
``reports/metrics_table.md`` and ``reports/figures/eval_*.png``.
"""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from cupheight import PROJECT_ROOT
from cupheight.calib import SensorCalib
from cupheight.evaluate import evaluate
from cupheight.io import load_recording
from cupheight.localize import centroid_zones, excess_signal, zones_to_tray_mm
from cupheight.tracking import kalman_track, settled_estimate
from cupheight.utils import EXPERIMENTS_DIR, FIGURES_DIR, REPORTS_DIR, make_run_dir, write_json
from cupheight.viz import plt, savefig

SOURCES = ("physics_loro", "baselines_loro", "ml_loro")
LABEL = 99.0


def latest(name: str) -> str | None:
    c = sorted(glob.glob(str(EXPERIMENTS_DIR / f"*_{name}" / "predictions.csv")))
    return c[-1] if c else None


def main() -> None:
    out = make_run_dir("evaluation")
    dfs = []
    used = {}
    for s in SOURCES:
        p = latest(s)
        if p:
            d = pd.read_csv(p)
            dfs.append(d)
            used[s] = p
    df = pd.concat(dfs, ignore_index=True)
    df["present"] = df["present"].astype(bool)
    # estimators without a position output get the excess-signal centroid for stillness gating
    cal = SensorCalib.load(PROJECT_ROOT / "models" / "sensor_calib.npz")
    pos = []
    for name in df["recording"].unique():
        r = load_recording(f"{name}.h5")
        c, _ = centroid_zones(excess_signal(r.signal, cal.bg_signal))
        xy = zones_to_tray_mm(c, 150.0, *r.shape, cal.fov_deg)
        pos.append(pd.DataFrame({"recording": name, "frame": np.arange(r.n_frames), "cx_c": xy[:, 0], "cy_c": xy[:, 1]}))
    df = df.merge(pd.concat(pos), on=["recording", "frame"], how="left")
    if "cx" not in df:
        df["cx"], df["cy"] = np.nan, np.nan
    df["cx"] = df["cx"].fillna(df["cx_c"])
    df["cy"] = df["cy"].fillna(df["cy_c"])
    parts = []
    for est, g in df.groupby("estimator"):
        has_pos = "cx" in g and g["cx"].notna().any()
        g = settled_estimate(g, pos_cols=("cx", "cy") if has_pos else None)
        g = kalman_track(g, sigma_col="sigma_H" if "sigma_H" in g and g["sigma_H"].notna().any() else None)
        parts.append(g)
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out / "all_predictions.csv", index=False)

    m_frame = evaluate(df, "H_hat", "present").assign(output="per_frame")
    m_settled = evaluate(df.assign(settled_present=df["settled_present"].astype(bool)),
                         "H_settled", "settled_present").assign(output="settled")
    m_kf = evaluate(df, "H_kf", "present").assign(output="kalman")
    metrics = pd.concat([m_frame, m_settled, m_kf], ignore_index=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    write_json(out / "metrics.json", {"sources": used, "metrics": metrics.to_dict(orient="records")})

    cols = ["estimator", "output", "subset", "bias", "mae", "rmse", "median_abs", "p95_abs",
            "within_rec_std", "between_rec_bias_std", "abstain_rate", "empty_false_positive_rate"]
    tab = metrics[cols].copy()
    for c in ["bias_ci95", "mae_ci95"]:
        tab[c] = metrics[c].apply(lambda x: f"[{x[0]:.1f}, {x[1]:.1f}]" if isinstance(x, (tuple, list)) and np.isfinite(x[0]) else "")
    tab = tab.sort_values(["output", "subset", "estimator"])
    (REPORTS_DIR / "metrics_table.md").write_text(
        "# LORO metrics (all heights 99 mm; empty-tray false-positive rate from base_black_*)\n\n"
        + tab.round(2).to_markdown(index=False) + "\n")
    print(tab[tab.output != "kalman"].round(2).to_string(index=False))

    # per-recording medians
    med = (df[df.present & (df.label_height_mm > 0)].groupby(["estimator", "recording"])["H_hat"].median()
           .unstack(0).round(1))
    med.to_csv(out / "per_recording_median.csv")
    print(med)

    # figures: traces per recording for main estimators
    ests = [e for e in ["physics_selfcal", "physics_anchored", "ml_cnn_sim2real", "B2_leading_edge",
                        "B1_std_ranging"] if e in df.estimator.unique()]
    recs = sorted(df.recording.unique())
    fig, axs = plt.subplots(2, 5, figsize=(20, 7), sharey=True)
    for ax, r in zip(axs.ravel(), recs):
        for e in ests:
            g = df[(df.estimator == e) & (df.recording == r)]
            ax.plot(g["t"], g["H_hat"], lw=1, label=e)
        ax.axhline(LABEL if "paper" in r else 0, color="k", ls="--", lw=0.8)
        ax.set_title(r, fontsize=8)
        ax.set_xlabel("t (s)")
    axs[0, 0].set_ylabel("H estimate (mm)")
    axs[0, 0].legend(fontsize=6)
    savefig(fig, FIGURES_DIR / "eval_traces.png")

    sub = metrics[(metrics.output == "per_frame") & (metrics.subset != "all_cup")]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col in zip(axs, ["bias", "within_rec_std"]):
        piv = sub.pivot(index="estimator", columns="subset", values=col)
        piv.plot.bar(ax=ax)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"per-frame {col} (mm)", fontsize=9)
        ax.tick_params(axis="x", labelsize=7, rotation=30)
    savefig(fig, FIGURES_DIR / "eval_bias_precision.png")
    print("wrote", out)


if __name__ == "__main__":
    main()
