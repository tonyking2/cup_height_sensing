"""Qt-free computation for the viewer: references, calibration and the full Study 2 pipeline.

The pipeline reuses the library estimators verbatim, combined exactly as in
``scripts/12_fsb_loro.py`` and ``scripts/15_evaluate_study2.py``:

1. :class:`~cupheight.presence.PresenceDetector` (chi^2 of each zone vs the empty scene) -> ``occupied``;
2. :class:`~cupheight.fsb.FSBEstimator` (pre-tray energy gate, two-pulse fit, highest cluster) -> ``H_fit``;
3. ``present = fsb_found & occupied``; ``H_hat = H_fit`` where present, else 0;
4. :func:`~cupheight.tracking.upper_quantile_track` -> ``H_uq``; the reported output is ``H_uq`` where the
   current frame is present (``uq_present``), else "height uncertain";
5. comparisons: :func:`~cupheight.tracking.settled_estimate` and B1 standard ranging.

On top of that it keeps every intermediate quantity (per-zone chi^2, pre-tray energy, fit parameters,
validity checks, cluster membership) so the GUI can explain each frame.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import RECORDINGS_DIR
from ..baselines import b1_standard_ranging
from ..calib import SensorCalib, build_sensor_calib
from ..fsb import FSBConfig, FSBEstimator
from ..io import Recording, load_recording, load_recording_file
from ..presence import PresenceConfig, PresenceDetector
from ..pulse import binned_pulse
from ..tracking import settled_estimate, upper_quantile_track

# Zone "fate" codes for one frame, ordered by how far the zone got through the pipeline.
FATE_FAR = 0  # looks past the tray (excluded from presence), no early energy
FATE_QUIET = 1  # matches the empty scene
FATE_CHANGED = 2  # chi^2 > threshold (counts for presence) but no early (pre-tray) energy
FATE_REJECTED = 3  # early energy -> fitted, but failed a validity check
FATE_SURFACE = 4  # valid surface below the rim cluster
FATE_CLUSTER = 5  # in the highest cluster (used for the frame height)
FATE_TOP = 6  # highest valid zone
FATE_NAMES = {
    FATE_FAR: "far (past tray)", FATE_QUIET: "quiet", FATE_CHANGED: "changed (χ²) only",
    FATE_REJECTED: "fit rejected", FATE_SURFACE: "lower surface", FATE_CLUSTER: "rim cluster",
    FATE_TOP: "highest zone",
}

CONFIG_KEYS = {"ranging": ("rows", "cols", "targets_per_zone"),
               "cnh": ("start_bin", "num_bins", "subsample", "bin_width_mm")}


def default_reference_paths() -> list[Path]:
    """Empty-tray recordings used by the report (``recordings/base_black_*.h5``)."""
    return sorted(RECORDINGS_DIR.glob("base_black_*.h5"))


@dataclass
class TemporalConfig:
    """Temporal output settings (report defaults)."""

    uq_window_s: float = 1.0
    uq_q: float = 0.75
    uq_min_frac: float = 0.5
    settled_window_s: float = 0.5
    settled_spread_mm: float = 3.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ViewerSettings:
    """Everything that determines a pipeline run."""

    fsb: FSBConfig = field(default_factory=FSBConfig)
    presence: PresenceConfig = field(default_factory=PresenceConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    reference_paths: list[Path] = field(default_factory=default_reference_paths)
    calib_path: Path | None = None  # None: build from the references (as in the report's LORO)

    def copy(self) -> "ViewerSettings":
        return copy.deepcopy(self)

    def differs_from_report(self) -> list[str]:
        """Names of algorithm parameters that differ from the report's defaults."""
        out = []
        for name, cur, ref in [("fsb", self.fsb, FSBConfig()), ("presence", self.presence, PresenceConfig()),
                               ("temporal", self.temporal, TemporalConfig())]:
            for k, v in asdict(cur).items():
                if k != "device" and v != getattr(ref, k):
                    out.append(f"{name}.{k}")
        return out


def load_any(path: str | Path) -> Recording:
    """Load a recording; files inside ``recordings/`` use the decoded-array cache."""
    path = Path(path).resolve()
    if path.parent == RECORDINGS_DIR.resolve():
        return load_recording(path.name)
    return load_recording_file(path)


def config_mismatches(rec: Recording, ref: Recording) -> list[str]:
    """Differences in the sensor configuration that matter for the calibration."""
    out = []
    for sec, keys in CONFIG_KEYS.items():
        for k in keys:
            a, b = rec.config.get(sec, {}).get(k), ref.config.get(sec, {}).get(k)
            if a != b:
                out.append(f"{sec}.{k}: {a} (file) vs {b} ({ref.name})")
    return out


@dataclass
class References:
    """Empty-scene references and calibration used for one opened recording."""

    calib: SensorCalib
    recs: list[Recording]
    excluded: list[str]
    calib_source: str
    notes: list[str]
    warnings: list[str]

    @property
    def names(self) -> list[str]:
        return [r.name for r in self.recs]


class ReferenceCache:
    """Caches loaded reference recordings and calibrations across runs."""

    def __init__(self) -> None:
        self._recs: dict[Path, Recording] = {}
        self._cals: dict[tuple, SensorCalib] = {}

    def recording(self, path: Path) -> Recording:
        path = Path(path).resolve()
        if path not in self._recs:
            self._recs[path] = load_any(path)
        return self._recs[path]

    def calib(self, refs: list[Recording]) -> SensorCalib:
        key = tuple(r.sha256 for r in refs)
        if key not in self._cals:
            self._cals[key] = build_sensor_calib(refs, noise_recs=refs)
        return self._cals[key]


def resolve_references(rec: Recording, settings: ViewerSettings, cache: ReferenceCache | None = None) -> References:
    """Pick the empty references and calibration for ``rec`` (LORO: never use ``rec`` as its own reference)."""
    cache = cache or ReferenceCache()
    notes, warnings = [], []
    all_refs = [cache.recording(p) for p in settings.reference_paths]
    if not all_refs:
        raise ValueError("no empty-scene reference recordings selected")
    refs = [r for r in all_refs if r.sha256 != rec.sha256]
    excluded = [r.name for r in all_refs if r.sha256 == rec.sha256]
    if excluded:
        notes.append(f"Opened file is an empty reference: excluded {', '.join(excluded)} (leave-one-out).")
    if not refs:
        raise ValueError("the only empty reference is the opened file itself; select another empty recording")
    for r in refs:
        warnings += config_mismatches(rec, r)
    if settings.calib_path is not None and not excluded:
        calib = SensorCalib.load(settings.calib_path)
        src = f"loaded {Path(settings.calib_path).name}"
        built_from = {Path(s).stem for s in calib.sources}
        if rec.name in built_from:
            warnings.append(f"{Path(settings.calib_path).name} was built using this recording.")
    else:
        if settings.calib_path is not None:
            notes.append("Saved calibration ignored because it includes the opened file; rebuilt from the others.")
        calib = cache.calib(refs)
        src = "built from references (IRF, range, noise, empty scene)"
    return References(calib=calib, recs=refs, excluded=excluded, calib_source=src, notes=notes, warnings=warnings)


@dataclass
class PipelineResult:
    """All per-frame and per-zone quantities of one pipeline run."""

    rec: Recording
    refs: References
    settings: ViewerSettings
    # calibration-derived (R,C[,B])
    pre_mask: np.ndarray
    threshold: np.ndarray
    tray_onset: np.ndarray
    cosz: np.ndarray
    bgp: np.ndarray
    # presence (N,R,C) / (N,)
    chi2: np.ndarray
    changed: np.ndarray
    # FSB
    pre_energy: np.ndarray  # (N,R,C)
    zone_fits: pd.DataFrame
    hz_map: np.ndarray  # (N,R,C) H_z of valid zones (nan elsewhere)
    fate: np.ndarray  # (N,R,C) FATE_* codes
    frames: pd.DataFrame  # one row per frame
    summary: dict

    @property
    def n_frames(self) -> int:
        return self.rec.n_frames

    @property
    def calib(self) -> SensorCalib:
        return self.refs.calib

    def zone_fit(self, frame: int, row: int, col: int) -> pd.Series | None:
        zf = self.zone_fits
        m = (zf["frame"] == frame) & (zf["row"] == row) & (zf["col"] == col)
        return zf[m].iloc[0] if m.any() else None

    def bin_range_mm(self, row: int, col: int) -> np.ndarray:
        """Radial (slant) range of each bin's *onset* for a zone, mm."""
        k = np.arange(self.rec.hist.shape[-1], dtype=float)
        return self.calib.range_from_onset(k - self.calib.zone_onset_offset[row, col])

    def bin_height_mm(self, row: int, col: int) -> np.ndarray:
        """Height above the tray that a surface with onset at each bin would have in this zone."""
        return self.calib.tray_depth_mm - self.bin_range_mm(row, col) * self.cosz[row, col]

    def zone_curves(self, frame: int, row: int, col: int) -> dict[str, np.ndarray]:
        """Measured histogram, empty scene and (if fitted) the two-pulse model decomposition."""
        h = self.rec.hist[frame, row, col]
        nm = self.calib.noise
        hp = np.clip(h, 0, None)
        sigma = np.sqrt(nm.a * hp + nm.b * hp**2 + nm.c + 0.02)
        out = {"bins": np.arange(h.size, dtype=float), "measured": h, "sigma": sigma,
               "empty": self.calib.bg_hist[row, col], "pre_mask": self.pre_mask[row, col]}
        z = self.zone_fit(frame, row, col)
        if z is not None:
            p = self.calib.irf.tensor()
            pul = binned_pulse(torch.tensor([z["s1"], z["s2"]], dtype=torch.float64), h.size, p).numpy()
            early, tray = z["a1"] * pul[0], z["a2"] * pul[1]
            templ = z["g"] * self.bgp[row, col] if self.settings.fsb.use_template else np.zeros_like(h)
            const = np.full_like(h, z["c"])
            total = early + tray + templ + const
            out |= {"early": early, "tray": tray, "template": templ, "const": const, "total": total,
                    "residual": h - total}
        return out

    def window_info(self, frame: int) -> dict:
        """Frames inside the trailing upper-quantile window ending at ``frame``."""
        tc = self.settings.temporal
        t = self.rec.t
        sel = (t <= t[frame]) & (t > t[frame] - tc.uq_window_s)
        pres = self.frames["present"].to_numpy() & sel
        H = self.frames["H_hat"].to_numpy()[pres]
        return {"frames": np.flatnonzero(sel), "present_frames": np.flatnonzero(pres), "heights": H,
                "n": int(sel.sum()), "n_present": int(pres.sum()),
                "frac": float(pres.sum() / max(sel.sum(), 1)),
                "full": bool(t[frame] - t[0] >= tc.uq_window_s - 0.5 / max(self.frame_rate, 1e-9)),
                "quantile": float(np.quantile(H, tc.uq_q)) if len(H) else np.nan}

    @property
    def frame_rate(self) -> float:
        t = self.rec.t
        return float((len(t) - 1) / (t[-1] - t[0])) if len(t) > 1 and t[-1] > t[0] else 15.0


def _cluster_membership(zf: pd.DataFrame, cfg: FSBConfig, shape: tuple[int, int, int]) -> tuple[np.ndarray, ...]:
    """Recreate :meth:`FSBEstimator.aggregate`'s cluster selection, keeping zone membership."""
    N, R, C = shape
    cluster = np.zeros(shape, bool)
    top = np.zeros(shape, bool)
    H = np.full(N, np.nan)
    if len(zf) == 0:
        return cluster, top, H
    v = zf[zf["valid"].astype(bool)]
    for fr, g in v.groupby("frame"):
        g = g.sort_values("H_z", ascending=False, kind="stable")
        hz = g["H_z"].to_numpy()
        for top_h in hz:
            sel = (hz <= top_h) & (hz >= top_h - cfg.agree_mm)
            if sel.sum() >= cfg.min_support:
                idx = np.flatnonzero(sel)[: cfg.top_k]
                H[fr] = float(np.median(hz[idx]))
                rows, cols = g["row"].to_numpy()[idx], g["col"].to_numpy()[idx]
                cluster[fr, rows, cols] = True
                top[fr, rows[0], cols[0]] = True
                break
    return cluster, top, H


def run_pipeline(rec: Recording, settings: ViewerSettings, cache: ReferenceCache | None = None,
                 refs: References | None = None, progress=None) -> PipelineResult:
    """Run the recommended Study 2 pipeline on ``rec`` and keep all intermediates."""
    say = progress or (lambda msg: None)
    settings = settings.copy()
    settings.fsb.device = "cuda" if torch.cuda.is_available() else "cpu"
    if refs is None:
        say("Preparing empty-scene references and calibration…")
        refs = resolve_references(rec, settings, cache)
    cal = refs.calib
    N, R, C, _ = rec.hist.shape

    say("Presence: chi² of every zone against the empty scene…")
    pdet = PresenceDetector(cal, refs.recs, settings.presence)
    pres = pdet.predict(rec)
    chi2 = pdet.zone_chi2(rec.hist)
    use = ~cal.far_mask if settings.presence.exclude_far else np.ones((R, C), bool)
    changed = (chi2 > settings.presence.zone_chi2) & use[None]

    say("FSB: two-pulse fits of zones with pre-tray energy…")
    est = FSBEstimator(cal, settings.fsb)
    est.fit_empty_stats(refs.recs)
    d = est.predict(rec)
    zf = est.last_zone_fits
    E = est.pre_energy(rec.hist)

    cluster, top, H_check = _cluster_membership(zf, settings.fsb, (N, R, C))
    assert np.allclose(H_check, d["H_fit"].to_numpy(), equal_nan=True), "cluster bookkeeping out of sync"

    hz_map = np.full((N, R, C), np.nan)
    fate = np.where(cal.far_mask[None], FATE_FAR, FATE_QUIET).repeat(N, 0) if N else np.zeros((0, R, C), int)
    fate = np.where(changed, FATE_CHANGED, fate)
    if len(zf):
        f, r, c = (zf[k].to_numpy().astype(int) for k in ("frame", "row", "col"))
        ok = zf["valid"].to_numpy().astype(bool)
        fate[f, r, c] = np.where(ok, FATE_SURFACE, FATE_REJECTED)
        hz_map[f[ok], r[ok], c[ok]] = zf["H_z"].to_numpy()[ok]
    fate[cluster] = FATE_CLUSTER
    fate[top] = FATE_TOP

    d["fsb_found"] = d["present"].astype(bool)
    d["occupied"] = pres["occupied"].to_numpy()
    d["n_changed_zones"] = pres["n_changed_zones"].to_numpy()
    d["chi2_median"] = pres["chi2_median"].to_numpy()
    d["present"] = d["fsb_found"] & d["occupied"]
    d["H_hat"] = np.where(d["present"], d["H_fit"], 0.0)
    d["n_candidates"] = (E > est.threshold[None]).sum((1, 2))
    tz = np.argwhere(top)
    d["top_row"], d["top_col"] = -1, -1
    d.loc[tz[:, 0], "top_row"], d.loc[tz[:, 0], "top_col"] = tz[:, 1], tz[:, 2]

    say("Temporal outputs (upper quantile, settled) and B1 comparison…")
    tc = settings.temporal
    d = upper_quantile_track(d, window_s=tc.uq_window_s, q=tc.uq_q, min_frac=tc.uq_min_frac)
    d = settled_estimate(d, window_s=tc.settled_window_s, max_spread_mm=tc.settled_spread_mm, pos_cols=None)
    d = d.sort_values("frame").reset_index(drop=True)
    d["uq_present"] = d["H_uq"].notna() & d["present"]
    d["H_out"] = np.where(d["uq_present"], d["H_uq"], np.nan)
    base_dist = np.median(np.concatenate([b.distance[..., 0] for b in refs.recs]), 0)
    b1 = b1_standard_ranging(rec, cal, base_dist)
    d["H_b1"] = b1["H_fit"].to_numpy()
    d["b1_present"] = b1["present"].to_numpy()

    res = PipelineResult(rec=rec, refs=refs, settings=settings, pre_mask=est.pre, threshold=est.threshold,
                         tray_onset=est.tray_onset, cosz=est.cosz, bgp=est.bgp, chi2=chi2, changed=changed,
                         pre_energy=E, zone_fits=zf, hz_map=hz_map, fate=fate, frames=d, summary={})
    res.summary = summarize(res)
    return res


def summarize(res: PipelineResult) -> dict:
    """Recording-level summary; errors are shown only when the manifest knows the label."""
    d = res.frames
    label = res.rec.label_height_mm
    s = {"n_frames": int(len(d)), "occupied_frac": float(d["occupied"].mean()),
         "fsb_found_frac": float(d["fsb_found"].mean()), "present_frac": float(d["present"].mean()),
         "output_frac": float(d["uq_present"].mean()), "label_mm": label}
    for col, key in [("H_fit", "per_frame"), ("H_out", "upper_q"), ("H_settled", "settled")]:
        m = d["present"] if col == "H_fit" else (d["uq_present"] if col == "H_out" else d["settled_present"])
        v = d.loc[m.astype(bool), col].dropna().to_numpy()
        s[f"{key}_median"] = float(np.median(v)) if len(v) else np.nan
        s[f"{key}_n"] = int(len(v))
        if np.isfinite(label) and label > 0 and len(v):
            e = v - label
            s[f"{key}_bias"] = float(e.mean())
            s[f"{key}_mae"] = float(np.abs(e).mean())
            s[f"{key}_p95"] = float(np.percentile(np.abs(e), 95))
    if np.isfinite(label) and label == 0:
        s["false_positive_frac"] = float(d["uq_present"].mean())
    return s
