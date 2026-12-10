"""Sensor calibration from empty-tray recordings.

Produces a :class:`SensorCalib` holding:

* the IRF shape (:class:`~cupheight.pulse.IRFParams`),
* the range->onset mapping ``onset = k0 + range_mm / mm_per_bin`` (CNH timing is
  *radial* range; validated on the flat tray),
* a per-zone timing-offset map,
* per-zone empty-scene background histograms and signal map,
* a per-bin noise model,
* zone masks.

The perpendicular tray distance (absolute anchor) is taken from standard
ranging of the centre zones. Heights are differences of ranges in the same
calibrated frame, so an error in this anchor largely cancels.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .geometry import DEFAULT_FOV_DEG, plane_range, zone_sub_rays
from .pulse import IRFParams, binned_pulse


# --------------------------------------------------------------------------- IRF
@dataclass
class IRFFit:
    """Result of a joint IRF fit over many zones."""

    irf: IRFParams
    onset: np.ndarray  # (Z,) bin coordinate of the box start
    amp: np.ndarray  # (Z,)
    offset: np.ndarray  # (Z,) constant pedestal
    model: np.ndarray  # (Z,B)
    rms_resid_rel: float  # RMS residual / mean peak


def fit_irf(hist: np.ndarray, init: IRFParams | None = None, n_iter: int = 400) -> IRFFit:
    """Fit a shared parametric IRF plus per-zone onset, amplitude and offset.

    ``hist`` is (Z,B) mean histograms of single-surface zones. Residuals are
    normalised by each zone's peak so all zones contribute equally.
    """
    h = torch.as_tensor(hist, dtype=torch.float64)
    Z, B = h.shape
    peak = h.max(-1).values.clamp_min(1e-6)
    W = (1.0 / peak[:, None] ** 2).expand(Z, B)
    init = init or IRFParams()
    p_raw = torch.tensor(
        [np.log(init.width), np.log(init.w_narrow / (1 - init.w_narrow)), np.log(init.sigma_narrow),
         np.log(init.sigma_tail), np.log(init.tau_tail)],
        dtype=torch.float64, requires_grad=True,
    )
    first = (h >= 0.5 * peak[:, None]).double().argmax(-1).double()
    onset = (first - 0.5).clone().requires_grad_(True)
    amp = peak.clone().requires_grad_(True)
    off = h[:, :3].mean(-1).clone().requires_grad_(True)

    def unpack(pr):
        return torch.stack([pr[0].exp(), torch.sigmoid(pr[1]), pr[2].exp(), pr[3].exp(), pr[4].exp()])

    def model():
        return amp[:, None] * binned_pulse(onset, B, unpack(p_raw)) + off[:, None]

    opt = torch.optim.LBFGS([p_raw, onset, amp, off], lr=1, max_iter=n_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (W * (model() - h) ** 2).sum()
        loss.backward()
        return loss

    for _ in range(3):
        opt.step(closure)
    with torch.no_grad():
        m = model()
        rms = float(((m - h) ** 2).mean().sqrt() / peak.mean())
    return IRFFit(
        irf=IRFParams.from_tensor(unpack(p_raw)),
        onset=onset.detach().numpy(),
        amp=amp.detach().numpy(),
        offset=off.detach().numpy(),
        model=m.numpy(),
        rms_resid_rel=rms,
    )


def fit_onsets(hist: np.ndarray, irf: IRFParams, n_iter: int = 100) -> dict:
    """Per-histogram onset/amplitude/offset fit with a fixed IRF. ``hist`` is (..., B)."""
    h = torch.as_tensor(hist, dtype=torch.float64)
    shp, B = h.shape[:-1], h.shape[-1]
    h = h.reshape(-1, B)
    peak = h.max(-1).values.clamp_min(1e-6)
    p = irf.tensor()
    onset = ((h >= 0.5 * peak[:, None]).double().argmax(-1).double() - 0.5).requires_grad_(True)
    amp = peak.clone().requires_grad_(True)
    off = h[:, :3].mean(-1).clone().requires_grad_(True)
    opt = torch.optim.LBFGS([onset, amp, off], lr=1, max_iter=n_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (((amp[:, None] * binned_pulse(onset, B, p) + off[:, None] - h) / peak[:, None]) ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        m = amp[:, None] * binned_pulse(onset, B, p) + off[:, None]
        rr = (((m - h) / peak[:, None]) ** 2).mean(-1).sqrt()
    return {
        "onset": onset.detach().numpy().reshape(shp),
        "amp": amp.detach().numpy().reshape(shp),
        "offset": off.detach().numpy().reshape(shp),
        "rms_rel": rr.numpy().reshape(shp),
    }


# ------------------------------------------------------------------ range calib
def zone_mean_tray_range(
    rows: int, cols: int, depth_mm: float, gx: float = 0.0, gy: float = 0.0,
    fov_deg: float = DEFAULT_FOV_DEG, n_sub: int = 8,
) -> np.ndarray:
    """(R,C) mean radial range to a (tilted) tray plane over each zone's footprint."""
    d, w = zone_sub_rays(rows, cols, fov_deg, n_sub, dtype=torch.float64)
    r = plane_range(d, depth_mm, gx, gy)
    return (r * w).sum(-1).numpy()


def fit_range_calib(
    onset: np.ndarray, zone_rc: np.ndarray, rows: int, cols: int, mm_per_bin: float,
    tray_depth_mm: float, fit_tilt: bool = True, fov_deg: float = DEFAULT_FOV_DEG,
) -> dict:
    """Fit ``k0`` (and tray tilt) so zone onsets match radial ranges to a flat tray.

    Returns k0, tilt, residuals and, for comparison, the RMS residual of a
    "perpendicular range" model (onset constant across zones).
    """
    from scipy.optimize import least_squares

    rr, cc = zone_rc[:, 0], zone_rc[:, 1]

    def resid(x):
        k0, gx, gy = (x[0], x[1], x[2]) if fit_tilt else (x[0], 0.0, 0.0)
        R = zone_mean_tray_range(rows, cols, tray_depth_mm, gx, gy, fov_deg)
        return k0 + R[rr, cc] / mm_per_bin - onset

    x0 = np.array([onset.mean() - tray_depth_mm / mm_per_bin, 0.0, 0.0][: 3 if fit_tilt else 1])
    sol = least_squares(resid, x0)
    r = resid(sol.x)
    return {
        "k0": float(sol.x[0]),
        "tilt_gx": float(sol.x[1]) if fit_tilt else 0.0,
        "tilt_gy": float(sol.x[2]) if fit_tilt else 0.0,
        "resid_bins": r,
        "rms_resid_radial_bins": float(np.sqrt(np.mean(r**2))),
        "rms_resid_perpendicular_bins": float(np.std(onset)),
    }


# ------------------------------------------------------------------------ noise
@dataclass
class NoiseModel:
    """Per-bin variance model ``var = a*m + b*m^2 + c`` for mean bin value ``m`` (clipped at 0)."""

    a: float
    b: float
    c: float

    def var(self, m):
        mp = m.clamp_min(0) if isinstance(m, torch.Tensor) else np.clip(m, 0, None)
        return self.a * mp + self.b * mp**2 + self.c


def fit_noise_model(hists: list[np.ndarray]) -> tuple[NoiseModel, dict]:
    """Fit the variance model from static recordings using frame differences (robust to slow drift).

    Each element of ``hists`` is (N,R,C,B). Fitted on binned medians with relative error.
    """
    from scipy.optimize import least_squares

    M = np.concatenate([h.mean(0).ravel() for h in hists])
    V = np.concatenate([(np.diff(h, axis=0).var(0) / 2).ravel() for h in hists])
    edges = np.array([-np.inf, 1, 3, 10, 20, 40, 70, 100, 150, 250, 400, 600, np.inf])
    mb, vb = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (M >= lo) & (M < hi)
        if s.sum() > 20:
            mb.append(np.median(np.clip(M[s], 0, None)))
            vb.append(np.median(V[s]))
    mb, vb = np.array(mb), np.array(vb)

    def resid(x):
        return np.log(np.abs(x[0]) * mb + np.abs(x[1]) * mb**2 + np.abs(x[2])) - np.log(vb)

    sol = least_squares(resid, [0.07, 3e-4, 3e-3])
    nm = NoiseModel(*np.abs(sol.x).tolist())
    return nm, {"bin_mean": mb, "bin_var": vb, "mean": M, "var": V}


# ------------------------------------------------------------------- full calib
@dataclass
class SensorCalib:
    """All calibration quantities derived from empty-tray recordings."""

    irf: IRFParams
    k0: float
    mm_per_bin: float
    tray_depth_mm: float
    tilt_gx: float
    tilt_gy: float
    fov_deg: float
    zone_onset_offset: np.ndarray  # (R,C) bins, measured - predicted tray onset (0 where unknown)
    bg_hist: np.ndarray  # (R,C,B) mean empty-scene CNH
    bg_signal: np.ndarray  # (R,C) median empty-scene signal_per_spad
    bg_amp: np.ndarray  # (R,C) fitted tray pulse amplitude (nan where not fitted)
    bg_reflectance: np.ndarray  # (R,C) median empty-scene ST reflectance estimate (%)
    noise: NoiseModel
    tray_mask: np.ndarray  # (R,C) bool, single-surface tray zones used for the fits
    far_mask: np.ndarray  # (R,C) bool, zones that look past the tray
    sources: list[str] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)

    def onset_from_range(self, r_mm):
        return self.k0 + r_mm / self.mm_per_bin

    def range_from_onset(self, onset):
        return (onset - self.k0) * self.mm_per_bin

    def save(self, path: str | Path) -> None:
        """Save to ``<path>.npz`` (scalars as embedded JSON)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        scal = {
            "irf": self.irf.to_dict(), "k0": self.k0, "mm_per_bin": self.mm_per_bin,
            "tray_depth_mm": self.tray_depth_mm, "tilt_gx": self.tilt_gx, "tilt_gy": self.tilt_gy,
            "fov_deg": self.fov_deg, "noise": asdict(self.noise), "sources": self.sources,
            "diagnostics": self.diagnostics,
        }
        np.savez(
            path.with_suffix(".npz"),
            meta=json.dumps(scal, default=float),
            zone_onset_offset=self.zone_onset_offset, bg_hist=self.bg_hist, bg_signal=self.bg_signal,
            bg_amp=self.bg_amp, bg_reflectance=self.bg_reflectance, tray_mask=self.tray_mask,
            far_mask=self.far_mask,
        )

    @classmethod
    def load(cls, path: str | Path) -> "SensorCalib":
        z = np.load(Path(path).with_suffix(".npz"))
        m = json.loads(str(z["meta"]))
        return cls(
            irf=IRFParams(**m["irf"]), k0=m["k0"], mm_per_bin=m["mm_per_bin"],
            tray_depth_mm=m["tray_depth_mm"], tilt_gx=m["tilt_gx"], tilt_gy=m["tilt_gy"],
            fov_deg=m["fov_deg"], zone_onset_offset=z["zone_onset_offset"], bg_hist=z["bg_hist"],
            bg_signal=z["bg_signal"], bg_amp=z["bg_amp"], bg_reflectance=z["bg_reflectance"],
            noise=NoiseModel(**m["noise"]),
            tray_mask=z["tray_mask"].astype(bool), far_mask=z["far_mask"].astype(bool),
            sources=m["sources"], diagnostics=m["diagnostics"],
        )


def build_sensor_calib(
    base_recs: list,
    noise_recs: list | None = None,
    fov_deg: float = DEFAULT_FOV_DEG,
    tray_rows: tuple[int, int] = (1, 5),
    far_threshold_mm: float = 600.0,
) -> SensorCalib:
    """Build a :class:`SensorCalib` from empty-tray recordings (``base_recs``).

    ``tray_rows`` selects the clean single-surface tray rows (row 0 contains a
    wall/edge mixture, rows >= 5 are weak or look past the tray). ``noise_recs``
    (default: ``base_recs``) are static recordings used for the noise model.
    """
    cfg = base_recs[0].config
    rows, cols = cfg["ranging"]["rows"], cfg["ranging"]["cols"]
    mm_per_bin = float(cfg["cnh"]["bin_width_mm"]) * int(cfg["cnh"]["subsample"])
    H = np.concatenate([r.hist for r in base_recs])
    dist = np.concatenate([r.distance[..., 0] for r in base_recs])
    sig = np.concatenate([r.signal[..., 0] for r in base_recs])
    refl = np.concatenate([r.reflectance[..., 0] for r in base_recs])
    bg_hist = H.mean(0)
    bg_signal = np.median(sig, 0)
    med_dist = np.median(dist, 0)
    far = med_dist >= far_threshold_mm
    tray = np.zeros((rows, cols), bool)
    tray[tray_rows[0] : tray_rows[1]] = True
    tray &= ~far
    rc = np.argwhere(tray)
    fit = fit_irf(bg_hist[rc[:, 0], rc[:, 1]])
    c0, c1 = rows // 2 - 1, cols // 2 - 1
    tray_depth = float(np.median(med_dist[c0 : c0 + 2, c1 : c1 + 2]))
    rcal = fit_range_calib(fit.onset, rc, rows, cols, mm_per_bin, tray_depth, True, fov_deg)
    offs = np.zeros((rows, cols))
    offs[rc[:, 0], rc[:, 1]] = rcal["resid_bins"]
    bg_amp = np.full((rows, cols), np.nan)
    bg_amp[rc[:, 0], rc[:, 1]] = fit.amp
    noise, _ = fit_noise_model([r.hist for r in (noise_recs or base_recs)])
    return SensorCalib(
        irf=fit.irf, k0=rcal["k0"], mm_per_bin=mm_per_bin, tray_depth_mm=tray_depth,
        tilt_gx=rcal["tilt_gx"], tilt_gy=rcal["tilt_gy"], fov_deg=fov_deg,
        zone_onset_offset=offs, bg_hist=bg_hist, bg_signal=bg_signal, bg_amp=bg_amp,
        bg_reflectance=np.median(refl, 0), noise=noise, tray_mask=tray, far_mask=far, sources=[r.name for r in base_recs],
        diagnostics={
            "irf_rms_resid_rel": fit.rms_resid_rel,
            "onset_rms_resid_radial_bins": rcal["rms_resid_radial_bins"],
            "onset_rms_resid_perpendicular_bins": rcal["rms_resid_perpendicular_bins"],
        },
    )
