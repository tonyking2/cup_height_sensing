"""Temporal estimation: settled-window estimate and 1-D Kalman tracking with gating."""

from __future__ import annotations

import numpy as np
import pandas as pd


def settled_estimate(df: pd.DataFrame, window_s: float = 0.5, max_motion_mm: float = 5.0,
                     max_spread_mm: float = 3.0, pos_cols: tuple[str, str] | None = ("cx", "cy")) -> pd.DataFrame:
    """Rolling robust "settled" estimate per recording.

    At each frame, take the frames within the last ``window_s``. A settled estimate
    (median of ``H_hat`` over present frames) is emitted only if all frames are
    present, the cup position moved less than ``max_motion_mm`` (if position columns
    exist) and the IQR of H in the window is below ``max_spread_mm``; otherwise the
    frame abstains (NaN).
    """
    out = []
    for _, g in df.sort_values(["recording", "frame"]).groupby("recording", sort=False):
        t = g["t"].to_numpy()
        H = g["H_hat"].to_numpy()
        pres = g["present"].to_numpy().astype(bool)
        has_pos = pos_cols is not None and all(c in g for c in pos_cols)
        P = g[list(pos_cols)].to_numpy() if has_pos else None
        settled = np.full(len(g), np.nan)
        present_w = np.zeros(len(g), bool)
        for i in range(len(g)):
            sel = (t <= t[i]) & (t > t[i] - window_s)
            if sel.sum() < 2:
                continue
            if not pres[sel].any():
                present_w[i] = False
                settled[i] = 0.0  # confidently "no cup"
                continue
            if not pres[sel].all():
                continue
            if has_pos:
                span = np.ptp(P[sel], axis=0).max()
                if span > max_motion_mm:
                    continue
            q75, q25 = np.percentile(H[sel], [75, 25])
            if q75 - q25 > max_spread_mm:
                continue
            settled[i] = np.median(H[sel])
            present_w[i] = True
        gg = g.copy()
        gg["H_settled"] = settled
        gg["settled_present"] = present_w
        out.append(gg)
    return pd.concat(out)


def kalman_track(df: pd.DataFrame, q_mm2_per_s: float = 4.0, r_floor_mm: float = 1.5,
                 gate_sigma: float = 4.0, sigma_col: str | None = "sigma_H") -> pd.DataFrame:
    """1-D random-walk Kalman filter on ``H_hat`` over present frames, with innovation gating.

    Measurement variance = sigma_H^2 + r_floor^2 (sigma_H from the estimator if
    available). Measurements whose innovation exceeds ``gate_sigma`` are rejected
    (flagged ``kf_rejected``). The filter resets when the cup is absent.
    """
    out = []
    for _, g in df.sort_values(["recording", "frame"]).groupby("recording", sort=False):
        t = g["t"].to_numpy()
        z = g["H_hat"].to_numpy()
        pres = g["present"].to_numpy().astype(bool)
        sig = g[sigma_col].to_numpy() if sigma_col and sigma_col in g else np.zeros(len(g))
        sig = np.where(np.isfinite(sig), sig, 50.0)
        x, P = np.nan, np.inf
        xs, Ps, rej = np.full(len(g), np.nan), np.full(len(g), np.nan), np.zeros(len(g), bool)
        for i in range(len(g)):
            if not pres[i]:
                x, P = np.nan, np.inf
                xs[i] = 0.0
                continue
            R = sig[i] ** 2 + r_floor_mm**2
            if not np.isfinite(x):
                x, P = z[i], R
            else:
                dt = max(t[i] - t[i - 1], 1e-3) if i else 0.066
                P = P + q_mm2_per_s * dt
                innov = z[i] - x
                S = P + R
                if innov**2 > gate_sigma**2 * S:
                    rej[i] = True
                else:
                    K = P / S
                    x = x + K * innov
                    P = (1 - K) * P
            xs[i], Ps[i] = x, P
        gg = g.copy()
        gg["H_kf"] = xs
        gg["H_kf_sd"] = np.sqrt(Ps)
        gg["kf_rejected"] = rej
        out.append(gg)
    return pd.concat(out)


def upper_quantile_track(df: pd.DataFrame, window_s: float = 1.0, q: float = 0.75, min_frac: float = 0.5,
                         max_iqr_mm: float | None = None) -> pd.DataFrame:
    """Rolling upper-quantile of per-frame heights (``H_hat`` over present frames).

    Rationale: a vessel's rim is its highest surface, so per-frame failures of a
    first-surface estimator (missed glass glints, rim hidden by a hand) produce
    *lower* heights. The q-quantile over the trailing window discards them. Emits
    NaN (abstain) if fewer than ``min_frac`` of the window's frames are present or the
    window IQR exceeds ``max_iqr_mm``. Adds ``H_uq`` and ``uq_iqr``.
    """
    out = []
    for _, g in df.sort_values(["recording", "frame"]).groupby("recording", sort=False):
        t = g["t"].to_numpy()
        H = g["H_hat"].to_numpy()
        pres = g["present"].to_numpy().astype(bool)
        Hq = np.full(len(g), np.nan)
        iqr = np.full(len(g), np.nan)
        for i in range(len(g)):
            sel = (t <= t[i]) & (t > t[i] - window_s)
            ps = sel & pres
            if sel.sum() == 0 or ps.sum() < min_frac * sel.sum() or ps.sum() < 2:
                continue
            h = H[ps]
            iqr[i] = np.subtract(*np.percentile(h, [75, 25]))
            if max_iqr_mm is not None and iqr[i] > max_iqr_mm:
                continue
            Hq[i] = np.quantile(h, q)
        gg = g.copy()
        gg["H_uq"] = Hq
        gg["uq_iqr"] = iqr
        out.append(gg)
    return pd.concat(out)
