"""Evaluation metrics (grouped by recording) for per-frame and settled estimates."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _bootstrap_ci(values_by_rec: list[np.ndarray], stat, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Percentile CI of ``stat`` over a recording-level bootstrap (resample recordings)."""
    rng = np.random.default_rng(seed)
    k = len(values_by_rec)
    if k < 2:
        return (np.nan, np.nan)
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, k, k)
        bs.append(stat(np.concatenate([values_by_rec[i] for i in idx])))
    return tuple(np.percentile(bs, [2.5, 97.5]).tolist())


def height_metrics(df: pd.DataFrame, col: str = "H_hat", present_col: str = "present",
                   label_col: str = "label_height_mm") -> dict:
    """Metrics on cup recordings (label > 0). Abstained = not present or NaN estimate."""
    d = df[df[label_col] > 0]
    ok = d[present_col].astype(bool) & d[col].notna()
    e = (d.loc[ok, col] - d.loc[ok, label_col]).to_numpy()
    by_rec = [(g.loc[g[present_col].astype(bool) & g[col].notna(), col] - g[label_col]).to_numpy()
              for _, g in d.groupby("recording")]
    by_rec = [b for b in by_rec if len(b)]
    within_std = [np.std(b) for b in by_rec if len(b) > 1]
    rec_bias = [np.mean(b) for b in by_rec]
    if len(e) == 0:
        return {"n_frames": int(len(d)), "abstain_rate": 1.0}
    return {
        "n_frames": int(len(d)),
        "n_recordings": int(d["recording"].nunique()),
        "abstain_rate": float(1 - ok.mean()),
        "bias": float(e.mean()),
        "bias_ci95": _bootstrap_ci(by_rec, np.mean),
        "mae": float(np.abs(e).mean()),
        "mae_ci95": _bootstrap_ci(by_rec, lambda x: np.abs(x).mean()),
        "rmse": float(np.sqrt((e**2).mean())),
        "median_abs": float(np.median(np.abs(e))),
        "p95_abs": float(np.percentile(np.abs(e), 95)),
        "within_rec_std": float(np.mean(within_std)) if within_std else np.nan,
        "between_rec_bias_std": float(np.std(rec_bias)) if len(rec_bias) > 1 else np.nan,
    }


def negative_control(df: pd.DataFrame, col: str = "H_hat", present_col: str = "present",
                     label_col: str = "label_height_mm") -> dict:
    """False-detection rate on empty-tray recordings (label == 0)."""
    d = df[df[label_col] == 0]
    if len(d) == 0:
        return {}
    pres = d[present_col].astype(bool) & d[col].notna() & (d[col] > 0)
    return {"empty_n_frames": int(len(d)), "empty_false_positive_rate": float(pres.mean()),
            "empty_H_p95": float(np.percentile(d[col].fillna(0), 95))}


def material_of(recording: pd.Series) -> pd.Series:
    """Vessel material from the recording name prefix (paper / glass / none)."""
    return recording.str.extract(r"^(paper|glass|base)")[0].replace({"base": "none"})


def evaluate(df: pd.DataFrame, col: str = "H_hat", present_col: str = "present") -> pd.DataFrame:
    """Metrics per estimator x subset (<material>_static / _motion / _all, and all_cup) plus the
    empty-tray negative control. Labels come from ``label_height_mm`` per row."""
    rows = []
    for est, g in df.groupby("estimator"):
        neg = negative_control(g, col, present_col)
        mat = material_of(g["recording"])
        empty = g["label_height_mm"] == 0
        subsets = []
        for m in sorted(set(mat[~empty].dropna())):
            subsets += [(f"{m}_static", (mat == m) & g["recording"].str.contains("static")),
                        (f"{m}_motion", (mat == m) & g["recording"].str.contains("motion")),
                        (f"{m}_all", mat == m)]
        subsets.append(("all_cup", ~empty))
        for subset, mask in subsets:
            if not (mask & ~empty).any():
                continue
            m = height_metrics(g[mask | empty], col, present_col)
            rows.append({"estimator": est, "subset": subset, **m, **neg})
    return pd.DataFrame(rows)
