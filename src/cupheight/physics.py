"""High-level physics (analysis-by-synthesis) cup-height estimator.

Workflow::

    est = PhysicsEstimator(calib, config)
    est.calibrate(train_recordings, mode="selfcal")   # or "anchored" (uses labels)
    df = est.predict(recording)                         # per-frame estimates

``selfcal`` never uses height labels: nuisance parameters are fitted jointly with
free per-frame heights (multi-start, lowest NLL wins). ``anchored`` fixes the
training frames' heights to their labels; with a single labelled height this
anchors the estimator to that height and is reported separately.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import torch

from .calib import SensorCalib
from .fit import calibrate_nuisance, fit_frames, optimise, sensor_tan_to_tray_tan
from .forward_model import CupForwardModel, Nuisance, frame_pedestal  # noqa: F401
from .io import Recording
from .localize import centroid_zones, excess_signal, zones_to_tan

FAR_AWAY = 1.0e4


@dataclass
class PhysicsConfig:
    """Robustness hyper-parameters (never a height offset)."""

    model_err: float = 0.10
    softness: float = 0.7
    robust_c: float | None = 30.0  # per-zone chi^2 robustification (None = plain Gaussian)
    n_sub: int = 12
    calib_frames_per_rec: int = 8
    calib_rounds: int = 16
    calib_steps: int = 60
    selfcal_starts: tuple[float, ...] = (70.0, 130.0)
    frame_starts: tuple[float, ...] = (50.0, 90.0, 130.0, 170.0)
    frame_steps: int = 150
    free_nuisance: tuple[str, ...] | None = None  # None = model default (paper: NONLINEAR_NUISANCE)
    material: str = "paper"  # forward model: "paper" (opaque diffuse) or "glass" (dielectric)
    presence_dnll_per_zone: float = 5.0  # min NLL improvement (per zone) of cup vs empty model
    curvature_step_mm: float = 3.0
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def initial_uv(fm: CupForwardModel, rec: Recording, calib: SensorCalib) -> np.ndarray:
    """(N,2) tray-frame tangent coordinates of the cup from the excess-signal centroid."""
    c, tot = centroid_zones(excess_signal(rec.signal, calib.bg_signal))
    c = np.where(np.isfinite(c), c, (np.array(rec.shape) - 1) / 2.0)
    return sensor_tan_to_tray_tan(fm, zones_to_tan(c))


@dataclass
class PhysicsEstimator:
    """Physics forward-model estimator with LORO-friendly calibration."""

    calib: SensorCalib
    config: PhysicsConfig = field(default_factory=PhysicsConfig)
    device: str = "cuda"

    def __post_init__(self):
        torch.manual_seed(self.config.seed)
        cls = CupForwardModel
        if self.config.material == "glass":
            from .glass_model import GlassForwardModel as cls  # noqa: N813
        self.fm = cls(self.calib, n_sub=self.config.n_sub, device=self.device,
                      softness=self.config.softness, robust_c=self.config.robust_c)
        self.nu: Nuisance | None = None
        self.calib_info: dict = {}

    def _free(self) -> tuple[str, ...]:
        if self.config.free_nuisance is not None:
            return self.config.free_nuisance
        if self.fm.material == "glass":
            from .glass_model import GLASS_NONLINEAR

            return GLASS_NONLINEAR
        from .fit import NONLINEAR_NUISANCE

        return NONLINEAR_NUISANCE

    # ---------------------------------------------------------------- calibrate
    def _calib_frames(self, recs: list[Recording]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        H, UV, L = [], [], []
        k = self.config.calib_frames_per_rec
        for r in recs:
            idx = np.linspace(0, r.n_frames - 1, k).round().astype(int)
            H.append(r.hist[idx])
            UV.append(initial_uv(self.fm, r, self.calib)[idx])
            L.append(np.full(k, r.label_height_mm))
        return np.concatenate(H), np.concatenate(UV), np.concatenate(L)

    def calibrate(self, recs: list[Recording], mode: str = "selfcal") -> dict:
        """Fit nuisance parameters on cup recordings. ``mode`` in {"selfcal", "anchored"}."""
        cfg = self.config
        h, uv, lab = self._calib_frames(recs)
        runs = []
        starts = cfg.selfcal_starts if mode == "selfcal" else (None,)
        for s in starts:
            nu = self.fm.new_nuisance(init={"model_err": cfg.model_err})
            h_init = lab if mode == "anchored" else s
            nu, uvh, nll, hist = calibrate_nuisance(
                self.fm, h, uv, nu, h_init=h_init, fix_h=(mode == "anchored"), rounds=cfg.calib_rounds,
                steps_per_round=cfg.calib_steps, free=self._free(),
            )
            runs.append((float(nll.sum()), nu, uvh, s, hist))
        best = min(runs, key=lambda r: r[0])
        self.nu = best[1]
        self.calib_info = {
            "mode": mode, "train": [r.name for r in recs], "nll": best[0], "start": best[3],
            "nuisance": self.nu.as_dict(), "calib_H_mean": float(best[2][:, 2].mean()),
            "all_starts": [{"start": r[3], "nll": r[0], "H_mean": float(r[2][:, 2].mean())} for r in runs],
        }
        return self.calib_info

    # ---------------------------------------------------------------- predict
    @torch.no_grad()
    def _nll(self, h: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        ped = frame_pedestal(h)
        out = []
        for i in range(0, h.shape[0], 96):
            out.append(self.fm.nll(h[i:i + 96], self.fm(state[i:i + 96], self.nu, ped[i:i + 96]), self.nu))
        return torch.cat(out)

    def predict(self, rec: Recording) -> pd.DataFrame:
        """Per-frame estimates: H, position, NLL, presence statistic and curvature-based sigma_H."""
        if self.nu is None:
            raise RuntimeError("calibrate() first")
        cfg = self.config
        fm = self.fm
        h = torch.as_tensor(rec.hist, device=fm.dev, dtype=fm.dt)
        uv0 = initial_uv(fm, rec, self.calib)
        res = fit_frames(fm, h, uv0, self.nu, h_starts=cfg.frame_starts, n_steps=cfg.frame_steps)
        F = h.shape[0]
        far = torch.tensor([[FAR_AWAY, 0.0, 0.0]], device=fm.dev).expand(F, 3)
        nll_empty = self._nll(h, far).cpu().numpy()
        # profile curvature in H (u,v re-optimised) -> Laplace sigma
        uvh = torch.as_tensor(np.concatenate([res.uv, res.state[:, 2:3]], 1), device=fm.dev, dtype=fm.dt)
        dH = cfg.curvature_step_mm
        prof = []
        for sgn in (-1.0, 1.0):
            u2 = uvh.clone()
            u2[:, 2] = (u2[:, 2] + sgn * dH).clamp_min(0.0)
            _, nll = optimise(fm, h, u2, self.nu, n_steps=30, lr_h=0.0)
            prof.append(nll.cpu().numpy())
        curv = (prof[0] + prof[1] - 2 * res.nll) / dH**2
        sigma_h = np.where(curv > 0, 1 / np.sqrt(np.clip(curv, 1e-12, None)), np.inf)
        n_z = rec.shape[0] * rec.shape[1]
        dnll = (nll_empty - res.nll) / n_z
        present = dnll > cfg.presence_dnll_per_zone
        df = pd.DataFrame({
            "recording": rec.name, "frame": np.arange(F), "t": rec.t,
            "H_fit": res.state[:, 2], "cx": res.state[:, 0], "cy": res.state[:, 1],
            "u": res.uv[:, 0], "v": res.uv[:, 1], "nll": res.nll, "nll_empty": nll_empty,
            "dnll_per_zone": dnll, "present": present, "sigma_H": sigma_h,
            "H_start_spread": res.h_per_start.max(0) - res.h_per_start.min(0),
        })
        df["H_hat"] = np.where(present, df["H_fit"], 0.0)
        return df
