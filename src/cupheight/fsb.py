"""First-Significant-Return (FSB) estimator: earliest surface from a two-pulse fit per zone.

Material-agnostic cue A. For each zone, the CNH bins that are empty in the
empty scene ("pre-tray" bins) can only contain light from surfaces above the
tray: the paper rim/inner wall, or the specular glints of a glass rim lip. In
zones with significant pre-tray energy a two-pulse model

    h = a1 * P(s1) + a2 * P(s2) + c        (P = calibrated IRF, s1 < s2)

is fitted. ``s1`` gives the radial range of the earliest surface; converting to
perpendicular depth (zone-centre angle, tray tilt ignored) gives a per-zone
height ``H_z = D - d_z``. The rim is the highest surface of the vessel, so the
frame height is taken from the *highest* cluster of validated zones (validation:
amplitude, onset window): the median of all zones within ``agree_mm`` of the highest
one. For an opaque cup the cluster contains many rim zones (the median removes the
upward bias of a plain maximum); for clear glass it is usually a single specular glint.

Hands (motion recordings) give early returns too, but at 200-245 mm, i.e. lower
"heights"; they do not affect the max rule unless they are above the rim.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch

from .calib import SensorCalib
from .geometry import zone_center_dirs
from .io import Recording
from .pulse import binned_pulse


@dataclass
class FSBConfig:
    """Robustness parameters (no height offsets)."""

    pre_frac: float = 0.02  # pre-tray bins: empty-scene profile below this fraction of its max
    min_pre_energy: float = 1.5  # min positive pre-tray residual energy (vs empty scene) to fit a zone
    empty_k: float = 3.0  # per-zone threshold >= empty_k * (max empty-frame residual energy) if empty stats given
    min_amp: float = 3.0  # min fitted early-pulse amplitude
    onset_margin: float = 0.6  # early onset must precede the zone's tray onset by this many bins
    h_min: float = 15.0  # ignore "surfaces" lower than this (tray texture, hand at the tray)
    h_max: float = 230.0
    agree_mm: float = 8.0  # zones within this of the highest zone form the "rim cluster" (~2 sigma timing+angle)
    min_support: int = 1
    single_zone_snr: float = 0.0  # extra SNR requirement when only one zone supports (0 = off)
    top_k: int = 99  # height = median of the top-k heights of the highest cluster (99 = whole cluster)
    use_template: bool = True  # model fixed empty-scene structure with a scaled template
    walk_coef: float = 0.0  # amplitude-dependent onset correction (bins per ln amplitude), 0 = label-free
    walk_ref_amp: float = 50.0
    device: str = "cuda"

    def to_dict(self) -> dict:
        return asdict(self)


def pre_tray_mask(calib: SensorCalib, frac: float = 0.02) -> np.ndarray:
    """(R,C,B) bool: bins where the pedestal-removed empty-scene histogram is < frac * its max."""
    bg = calib.bg_hist - calib.bg_hist[..., :2].mean(-1, keepdims=True)
    return bg < frac * bg.max(-1, keepdims=True)


def fit_two_pulse(h: torch.Tensor, irf_p: torch.Tensor, noise, s1_init: torch.Tensor,
                  s2_init: torch.Tensor, n_iter: int = 60, template: torch.Tensor | None = None
                  ) -> dict[str, torch.Tensor]:
    """Batched weighted LS fit of ``a1 P(s1) + a2 P(s2) [+ g T] + c`` to (N,B) histograms.

    ``template`` (N,B) is the zone's pedestal-free empty-scene histogram; with it the
    second pulse only models *extra* tray-depth light, and fixed empty-scene structure
    (e.g. the row-0 wall/edge) is not mistaken for a surface. Amplitudes are >= 0.
    """
    N, B = h.shape
    p = irf_p.to(h)
    w = 1.0 / (noise.a * h.clamp_min(0) + noise.b * h.clamp_min(0) ** 2 + noise.c + 0.02)
    s1 = s1_init.clone().requires_grad_(True)
    s2 = s2_init.clone().requires_grad_(True)
    la1 = torch.log(h.amax(-1).clamp_min(1.0) * 0.3).requires_grad_(True)
    la2 = torch.log(h.amax(-1).clamp_min(1.0) * (0.3 if template is not None else 1.0)).requires_grad_(True)
    lg = torch.zeros(N, dtype=h.dtype, device=h.device).requires_grad_(template is not None)
    c = h[:, :2].mean(-1).clone().requires_grad_(True)
    params = [s1, s2, la1, la2, c] + ([lg] if template is not None else [])
    opt = torch.optim.LBFGS(params, lr=1, max_iter=n_iter, line_search_fn="strong_wolfe")

    def model():
        m = la1.exp()[:, None] * binned_pulse(s1, B, p) + la2.exp()[:, None] * binned_pulse(s2, B, p) + c[:, None]
        if template is not None:
            m = m + lg.exp()[:, None] * template
        return m

    def closure():
        opt.zero_grad()
        loss = (w * (model() - h) ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        m = model()
        chi2 = (w * (m - h) ** 2).sum(-1)
    return {"s1": s1.detach(), "a1": la1.detach().exp(), "s2": s2.detach(), "a2": la2.detach().exp(),
            "g": lg.detach().exp(), "c": c.detach(), "chi2": chi2}


class FSBEstimator:
    """First-significant-return height estimator (label-free)."""

    def __init__(self, calib: SensorCalib, config: FSBConfig | None = None):
        self.calib = calib
        self.cfg = config or FSBConfig()
        self.pre = pre_tray_mask(calib, self.cfg.pre_frac)
        R, C, _ = self.pre.shape
        self.first_tray = np.argmax(~self.pre, -1).astype(float)  # (R,C)
        self.cosz = zone_center_dirs(R, C, calib.fov_deg)[..., 2]
        self.tray_onset = calib.onset_from_range(calib.tray_depth_mm / self.cosz) + calib.zone_onset_offset
        self.bgp = calib.bg_hist - calib.bg_hist[..., :2].mean(-1, keepdims=True)
        self.threshold = np.full(self.pre.shape[:2], self.cfg.min_pre_energy)

    def pre_energy(self, hist: np.ndarray) -> np.ndarray:
        """(N,R,C) positive pre-tray residual energy relative to the empty scene."""
        hp = hist - hist[..., :2].mean(-1, keepdims=True)
        return np.where(self.pre[None], hp - self.bgp[None], 0).clip(0).sum(-1)

    def fit_empty_stats(self, empty_recs: list[Recording]) -> np.ndarray:
        """Per-zone thresholds from empty-scene frames: max(min_pre_energy, empty_k * max residual energy)."""
        E = np.concatenate([self.pre_energy(r.hist) for r in empty_recs])
        self.threshold = np.maximum(self.cfg.min_pre_energy, self.cfg.empty_k * E.max(0))
        return self.threshold

    def zone_fits(self, hist: np.ndarray) -> pd.DataFrame:
        """Two-pulse fits for every (frame, zone) with enough pre-tray energy. hist (N,R,C,B)."""
        cfg = self.cfg
        hp = hist - hist[..., :2].mean(-1, keepdims=True)
        E = self.pre_energy(hist)  # (N,R,C)
        idx = np.argwhere(E > self.threshold[None])
        if len(idx) == 0:
            return pd.DataFrame(columns=["frame", "row", "col", "E", "s1", "a1", "s2", "a2", "H_z", "valid",
                                         "g", "c", "chi2", "s1_init", "range_mm", "ok_amp", "ok_onset",
                                         "ok_height"])
        f, r, c = idx.T
        h = torch.as_tensor(hist[f, r, c], device=cfg.device, dtype=torch.float64)
        s1_0 = torch.as_tensor(np.argmax(hp[f, r, c] > 0.5, -1) - 0.3, device=cfg.device, dtype=torch.float64)
        s2_0 = torch.as_tensor(self.tray_onset[r, c], device=cfg.device, dtype=torch.float64)
        tmpl = torch.as_tensor(self.bgp[r, c], device=cfg.device, dtype=torch.float64) if cfg.use_template else None
        out = {k: v.cpu().numpy() for k, v in fit_two_pulse(h, self.calib.irf.tensor(), self.calib.noise,
                                                            s1_0, s2_0, template=tmpl).items()}
        s1c = out["s1"] + cfg.walk_coef * np.log(np.maximum(out["a1"], 1e-3) / cfg.walk_ref_amp)
        rng = self.calib.range_from_onset(s1c - self.calib.zone_onset_offset[r, c])
        H_z = self.calib.tray_depth_mm - rng * self.cosz[r, c]
        ok_amp = out["a1"] >= cfg.min_amp
        ok_onset = out["s1"] < self.tray_onset[r, c] - cfg.onset_margin
        ok_height = (H_z >= cfg.h_min) & (H_z <= cfg.h_max)
        valid = ok_amp & ok_onset & ok_height
        # Diagnostic columns (g, c, chi2, ...) after the original ones; ``valid`` is their conjunction.
        return pd.DataFrame({"frame": f, "row": r, "col": c, "E": E[f, r, c], "s1": out["s1"], "a1": out["a1"],
                             "s2": out["s2"], "a2": out["a2"], "H_z": H_z, "valid": valid,
                             "g": out["g"], "c": out["c"], "chi2": out["chi2"], "s1_init": s1_0.cpu().numpy(),
                             "range_mm": rng, "ok_amp": ok_amp, "ok_onset": ok_onset, "ok_height": ok_height})

    def aggregate(self, zf: pd.DataFrame, n_frames: int) -> pd.DataFrame:
        """Per-frame height from zone fits: highest cluster of agreeing zones."""
        cfg = self.cfg
        H = np.full(n_frames, np.nan)
        support = np.zeros(n_frames, int)
        amp = np.zeros(n_frames)
        n_early = np.zeros(n_frames, int)
        if len(zf) == 0:
            return pd.DataFrame({"H_fit": H, "support": support, "early_amp": amp, "n_early_zones": n_early})
        v = zf[zf["valid"].astype(bool)]
        for fr, g in v.groupby("frame"):
            hz = np.sort(g["H_z"].to_numpy())[::-1]
            a = g.set_index("H_z")["a1"]
            n_early[fr] = len(hz)
            for i, top in enumerate(hz):
                cl = hz[(hz <= top) & (hz >= top - cfg.agree_mm)]
                if len(cl) >= cfg.min_support:
                    H[fr] = float(np.median(cl[: cfg.top_k]))
                    support[fr] = len(cl)
                    amp[fr] = float(a.loc[cl[: cfg.top_k]].max()) if len(cl) else 0.0
                    break
        return pd.DataFrame({"H_fit": H, "support": support, "early_amp": amp, "n_early_zones": n_early})

    def predict(self, rec: Recording) -> pd.DataFrame:
        """Per-frame estimates. ``present`` here means 'a rim-height surface was found'."""
        zf = self.zone_fits(rec.hist)
        agg = self.aggregate(zf, rec.n_frames)
        df = pd.DataFrame({"recording": rec.name, "frame": np.arange(rec.n_frames), "t": rec.t})
        df = pd.concat([df, agg], axis=1)
        df["present"] = df["H_fit"].notna()
        df["H_hat"] = df["H_fit"].fillna(0.0)
        self.last_zone_fits = zf
        return df
