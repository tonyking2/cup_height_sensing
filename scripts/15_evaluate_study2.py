"""Study 2, Phase g-eval: LORO evaluation of all estimators on paper, glass and empty recordings.

Sources (latest run of each):

* Study 2: ``*_fsb_loro`` (FSB default / nested, rim-circle, presence), the support-switched
  FSB/rim-circle hybrid (computed here from those LORO predictions), ``*_ml_v2`` (CNN v2);
* Phase 1 estimators: Study 1 LORO predictions on paper/empty (``*_baselines_loro``,
  ``*_physics_loro``, ``*_ml_loro``) + their glass transfer run (``*_glass_transfer``);
* B0' constant 101 mm (mean of the two labels).

Outputs per estimator: per-frame, rolling 1 s upper-quantile (``H_uq``) and settled
(0.5 s, gated) estimates. Writes ``experiments/<date>_evaluation2/``,
``reports/metrics_table_study2.md`` and ``reports/figures/eval2_*.png``.
"""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from cupheight.evaluate import evaluate
from cupheight.io import load_all
from cupheight.rimring import support_hybrid
from cupheight.tracking import settled_estimate, upper_quantile_track
from cupheight.utils import EXPERIMENTS_DIR, FIGURES_DIR, REPORTS_DIR, make_run_dir, write_json
from cupheight.viz import plt, savefig

COLS = ["recording", "frame", "t", "H_fit", "H_hat", "present", "sigma_H", "estimator", "label_height_mm"]


def latest(name: str) -> str | None:
    c = sorted(glob.glob(str(EXPERIMENTS_DIR / f"*_{name}" / "predictions.csv")))
    return c[-1] if c else None


def main() -> None:
    out = make_run_dir("evaluation2")
    used, dfs = {}, []
    for name in ("fsb_loro", "ml_v2", "glass_transfer", "baselines_loro", "physics_loro", "ml_loro"):
        p = latest(name)
        if p is None:
            continue
        d = pd.read_csv(p)
        if name == "fsb_loro":
            d = d[d.estimator != "presence_only"]
            hyb = support_hybrid(d[d.estimator == "fsb_default"], d[d.estimator == "rimcircle"], 3)
            d = pd.concat([d, hyb.assign(estimator="fsb_rimcircle_hybrid")], ignore_index=True)
        if name == "glass_transfer":
            d = d[d.estimator != "B0_constant"]
        if name in ("baselines_loro",):
            d = d[d.estimator != "B0_constant"]
        used[name] = p
        dfs.append(d.reindex(columns=COLS))
    recs = load_all(vessels=("none", "paper", "glass"))
    b0 = []
    for r in recs.values():
        b0.append(pd.DataFrame({"recording": r.name, "frame": np.arange(r.n_frames), "t": r.t, "H_fit": 101.0,
                                "H_hat": 101.0, "present": True, "estimator": "B0_constant_101",
                                "label_height_mm": r.label_height_mm}))
    df = pd.concat(dfs + [pd.concat(b0)], ignore_index=True)
    df["present"] = df["present"].astype(bool)
    df = df.drop_duplicates(["estimator", "recording", "frame"])

    parts = []
    for _, g in df.groupby("estimator"):
        g = upper_quantile_track(g, window_s=1.0, q=0.75)
        g = settled_estimate(g, pos_cols=None)
        parts.append(g)
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out / "all_predictions.csv", index=False)

    m = pd.concat([
        evaluate(df, "H_hat", "present").assign(output="per_frame"),
        evaluate(df.assign(uq_present=df["H_uq"].notna() & df["present"]), "H_uq", "uq_present").assign(output="upper_q_1s"),
        evaluate(df.assign(sp=df["settled_present"].astype(bool)), "H_settled", "sp").assign(output="settled"),
    ], ignore_index=True)
    m.to_csv(out / "metrics.csv", index=False)
    write_json(out / "metrics.json", {"sources": used, "metrics": m.to_dict(orient="records")})
    cols = ["estimator", "output", "subset", "bias", "mae", "rmse", "p95_abs", "within_rec_std", "abstain_rate",
            "empty_false_positive_rate"]
    tab = m[cols].sort_values(["output", "subset", "mae"])
    for c in ["bias_ci95", "mae_ci95"]:
        tab[c] = m.loc[tab.index, c].apply(
            lambda x: f"[{x[0]:.1f}, {x[1]:.1f}]" if isinstance(x, (tuple, list)) and np.isfinite(x[0]) else "")
    (REPORTS_DIR / "metrics_table_study2.md").write_text(
        "# Study 2 LORO metrics (paper 99 mm, glass 103 mm; empty-tray FP from base_black_*)\n\n"
        + tab.round(2).to_markdown(index=False) + "\n")
    key = tab[(tab.subset.isin(["paper_static", "paper_motion", "glass_static", "glass_motion"]))]
    piv = key.pivot_table(index=["output", "estimator"], columns="subset", values="mae").round(1)
    print(piv.to_string())
    med = df[df.present & (df.label_height_mm > 0)].groupby(["estimator", "recording"])["H_hat"].median().unstack(0)
    med.round(1).to_csv(out / "per_recording_median.csv")

    ests = [e for e in ["fsb_default", "fsb_rimcircle_hybrid", "ml_v2_cnn", "ml_cnn_sim2real", "physics_selfcal"]
            if e in df.estimator.unique()]
    rlist = sorted(df.recording.unique())
    fig, axs = plt.subplots(3, 6, figsize=(26, 11), sharey=True)
    for ax, r in zip(axs.ravel(), rlist):
        for e in ests:
            g = df[(df.estimator == e) & (df.recording == r)]
            ax.plot(g["t"], g["H_uq"] if e in ("fsb_default", "fsb_rimcircle_hybrid", "ml_v2_cnn") else g["H_hat"],
                    lw=1, label=e)
        lab = df.loc[df.recording == r, "label_height_mm"].iloc[0]
        ax.axhline(lab, color="k", ls="--", lw=0.8)
        ax.set_ylim(-5, 160)
        ax.set_title(r, fontsize=8)
    axs[0, 0].legend(fontsize=6)
    savefig(fig, FIGURES_DIR / "eval2_traces.png")
    print("wrote", out)


if __name__ == "__main__":
    main()
