"""Material-agnostic presence detection from the CNH residual against the empty scene.

Per zone, the reduced chi^2 of ``h - bg`` uses the sensor noise model plus the
empty scene's own frame-to-frame variance and a fractional systematic term (the
tray return drifts by ~1-2 % between empty recordings). A frame is "occupied" when
at least ``min_zones`` zones exceed ``zone_chi2``. Thresholds can be checked
against held-out empty recordings (LORO).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .calib import SensorCalib
from .io import Recording


@dataclass
class PresenceConfig:
    frac_sys: float = 0.05  # fractional systematic error on the empty-scene histogram
    zone_chi2: float = 8.0  # per-zone reduced chi^2 threshold
    min_zones: int = 3
    exclude_far: bool = True  # ignore zones that look past the tray (hands appear there)

    def to_dict(self) -> dict:
        return asdict(self)


class PresenceDetector:
    """Residual-vs-empty presence detector."""

    def __init__(self, calib: SensorCalib, empty_recs: list[Recording] | None = None,
                 config: PresenceConfig | None = None):
        self.calib = calib
        self.cfg = config or PresenceConfig()
        self.bg = calib.bg_hist
        self.bg_var = np.zeros_like(self.bg)
        if empty_recs:
            self.bg_var = np.concatenate([r.hist for r in empty_recs]).var(0)

    def zone_chi2(self, hist: np.ndarray) -> np.ndarray:
        """(N,R,C) reduced chi^2 of each zone against the empty scene."""
        nm = self.calib.noise
        m = np.clip(self.bg, 0, None)
        var = nm.var(m)[None] + self.bg_var[None] + (self.cfg.frac_sys * m[None]) ** 2 + 0.05
        return ((hist - self.bg[None]) ** 2 / var).mean(-1)

    def predict(self, rec: Recording) -> pd.DataFrame:
        cfg = self.cfg
        chi = self.zone_chi2(rec.hist)
        use = ~self.calib.far_mask if cfg.exclude_far else np.ones(chi.shape[1:], bool)
        sig = (chi > cfg.zone_chi2) & use[None]
        n_sig = sig.sum((1, 2))
        return pd.DataFrame({"recording": rec.name, "frame": np.arange(rec.n_frames), "t": rec.t,
                             "n_changed_zones": n_sig, "chi2_median": np.median(chi[:, use], 1),
                             "occupied": n_sig >= cfg.min_zones})
