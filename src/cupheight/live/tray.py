"""Live empty-tray capture: collect N frames, validate them, save/auto-load them and build references.

A tray capture replaces ``recordings/base_black_*.h5`` as the empty-scene reference of the live
estimator. Validation thresholds were tuned on the study recordings (32-frame windows):

=========================  ==============  ====================  ==================
check                      empty tray       static paper/glass    motion (hand)
=========================  ==============  ====================  ==================
plane residual (max, mm)   1.9-2.3          45-53 / 17-25         8.5-44
onset fit RMS (bins)       0.069-0.070      0.67 / 0.15-0.24      0.12-0.50
split-half occupied frames 0                0 (static)            > 0 in every case
=========================  ==============  ====================  ==================
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import h5py
import numpy as np

from .. import DATA_DIR
from ..io import Recording, load_recording_file
from ..presence import PresenceDetector
from ..viewer.pipeline import FrameProcessor, References, ViewerSettings
from .frames import LiveFrame, write_recorder_h5

TRAY_DIR = DATA_DIR / "tray_captures"
DEFAULT_TRAY_FRAMES = 32
MIN_TRAY_FRAMES = 8

# Sensor configuration of the study recordings (accuracy figures in the reports apply only to this).
STUDY_CONFIG = {"rows": 8, "cols": 8, "targets_per_zone": 1, "ranging_hz": 15.0, "integration_ms": 14,
                "start_bin": -3, "num_bins": 18, "subsample": 1, "bin_width_mm": 37.5348}


def config_signature(config_meta: dict) -> dict:
    """Configuration values a tray capture must share with the live stream (readbacks where valid)."""
    r, c = config_meta.get("ranging", {}), config_meta.get("cnh", {})

    def rb(read, conf):
        v = r.get(read, -1)
        return v if isinstance(v, (int, float)) and v > 0 else r.get(conf)

    x256 = r.get("readback_ranging_frequency_x256", -1)
    hz = x256 / 256.0 if isinstance(x256, (int, float)) and x256 > 0 else rb("readback_ranging_frequency_hz",
                                                                              "configured_ranging_hz")
    return {"rows": r.get("rows"), "cols": r.get("cols"), "targets_per_zone": r.get("targets_per_zone"),
            "ranging_hz": float(hz) if hz is not None else None,
            "integration_ms": rb("readback_integration_time_ms", "configured_integration_time_ms"),
            "start_bin": c.get("start_bin"), "num_bins": c.get("num_bins"), "subsample": c.get("subsample"),
            "bin_width_mm": c.get("bin_width_mm")}


def signature_differences(a: dict, b: dict, a_name: str = "live", b_name: str = "capture") -> list[str]:
    return [f"{k}: {a.get(k)} ({a_name}) vs {b.get(k)} ({b_name})" for k in a if a.get(k) != b.get(k)]


def study_differences(config_meta: dict) -> list[str]:
    """How the live sensor configuration differs from the study recordings."""
    sig = config_signature(config_meta)
    out = signature_differences(sig, STUDY_CONFIG, "live", "study")
    sb, nb = sig.get("start_bin"), sig.get("num_bins")
    if isinstance(sb, int) and sb != STUDY_CONFIG["start_bin"]:
        out.append(f"start_bin {sb}: every return lands {sb - STUDY_CONFIG['start_bin']:+d} bins relative to the "
                   "study; with a later window start, tall rims can fall before bin 0 (out of the window)")
    if isinstance(nb, int) and nb != 18:
        out.append("num_bins differs: pre-tray/tray bins differ from the study")
    return out


# ------------------------------------------------------------------ capture
class TrayCapture:
    """Collects ``n_frames`` consecutive frames of a single CONFIG session."""

    def __init__(self, n_frames: int = DEFAULT_TRAY_FRAMES):
        if n_frames < MIN_TRAY_FRAMES:
            raise ValueError(f"at least {MIN_TRAY_FRAMES} frames are needed")
        self.n_frames = int(n_frames)
        self.frames: list[LiveFrame] = []
        self.aborted: str | None = None

    @property
    def done(self) -> bool:
        return len(self.frames) >= self.n_frames or self.aborted is not None

    @property
    def progress(self) -> float:
        return len(self.frames) / self.n_frames

    def add(self, f: LiveFrame) -> bool:
        """Add a frame; returns True when the capture is complete (or aborted)."""
        if self.done:
            return True
        if self.frames and f.config.key != self.frames[0].config.key:
            self.aborted = "sensor configuration / publisher session changed during the capture"
            return True
        if self.frames and f.sequence <= self.frames[-1].sequence:
            self.aborted = "publisher restarted during the capture"
            return True
        self.frames.append(f)
        return self.done


# ------------------------------------------------------------------ validation
@dataclass
class TrayValidationConfig:
    plane_max_mm: float = 6.0  # fail: max |std-ranging - plane| over tray rows 1-4
    onset_rms_max_bins: float = 0.12  # fail: RMS of the tray-onset fit (cup/glass mixtures disturb it)
    irf_resid_warn: float = 0.012  # warn: relative RMS of the IRF fit
    max_missing_frac: float = 0.2  # fail: fraction of frames lost (sequence gaps) during the capture
    depth_range_mm: tuple[float, float] = (100.0, 600.0)  # fail: tray depth outside
    depth_change_warn_mm: float = 3.0  # warn: tray depth differs from the previous capture
    recommended_frames: int = 32  # warn below (short captures give noisier references)
    tray_rows: tuple[int, int] = (1, 5)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrayCheck:
    name: str
    ok: bool
    severity: str  # "fail" (blocks acceptance) or "warn"
    value: str
    detail: str = ""


@dataclass
class TrayReport:
    n_frames: int
    checks: list[TrayCheck] = field(default_factory=list)
    plane_resid: np.ndarray | None = None  # (R,C) mm (nan where unused)
    std_distance: np.ndarray | None = None  # (R,C) median valid distance, mm
    split_counts: dict = field(default_factory=dict)
    tray_depth_mm: float = float("nan")
    created: float = field(default_factory=time.time)

    @property
    def passed(self) -> bool:
        return all(c.ok for c in self.checks if c.severity == "fail")

    @property
    def failures(self) -> list[TrayCheck]:
        return [c for c in self.checks if not c.ok and c.severity == "fail"]

    @property
    def warnings(self) -> list[TrayCheck]:
        return [c for c in self.checks if not c.ok and c.severity == "warn"]

    def to_dict(self) -> dict:
        return {"n_frames": self.n_frames, "passed": self.passed, "tray_depth_mm": self.tray_depth_mm,
                "created": self.created, "split_counts": self.split_counts,
                "checks": [asdict(c) for c in self.checks]}

    def summary(self) -> str:
        if self.passed and not self.warnings:
            return "passed"
        if self.passed:
            return f"passed with {len(self.warnings)} warning(s)"
        return "FAILED: " + "; ".join(c.name for c in self.failures)


def _slice(rec: Recording, s: slice, name: str) -> Recording:
    kw = {f.name: getattr(rec, f.name)[s] for f in fields(rec)
          if isinstance(getattr(rec, f.name), np.ndarray) and getattr(rec, f.name).shape[:1] == (rec.n_frames,)}
    return replace(rec, name=name, **kw)


def plane_residual(rec: Recording, far_mm: float = 600.0, rows: tuple[int, int] = (1, 5)) -> tuple[np.ndarray, ...]:
    """Fit a plane to the median valid standard-ranging distance of the tray rows; residual map (mm)."""
    d = np.where(rec.valid[..., 0], rec.distance[..., 0], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN zones (never valid)
        med = np.nanmedian(d, 0)
    R, C = med.shape
    yy, xx = np.mgrid[0:R, 0:C]
    m = np.zeros((R, C), bool)
    m[rows[0]:rows[1]] = True
    m &= np.isfinite(med) & (med < far_mm)
    res = np.full((R, C), np.nan)
    if m.sum() >= 4:
        A = np.c_[np.ones(m.sum()), xx[m], yy[m]]
        coef, *_ = np.linalg.lstsq(A, med[m], rcond=None)
        res[m] = med[m] - A @ coef
    return res, med


def validate_tray(rec: Recording, previous: References | None = None,
                  cfg: TrayValidationConfig | None = None, source: str = "tray capture"
                  ) -> tuple[TrayReport, References | None]:
    """Check that ``rec`` shows a stable, empty tray; returns the report and (if possible) references."""
    cfg = cfg or TrayValidationConfig()
    n = rec.n_frames
    rep = TrayReport(n_frames=n)
    add = rep.checks.append
    add(TrayCheck("enough frames", n >= MIN_TRAY_FRAMES, "fail", f"{n}", f"need ≥ {MIN_TRAY_FRAMES}"))
    span = int(rec.sequence[-1] - rec.sequence[0] + 1) if n else 0
    missing = span - n
    frac = missing / max(span, 1)
    add(TrayCheck("frames lost (sequence gaps)", frac <= cfg.max_missing_frac, "fail",
                  f"{missing} of {span} ({frac:.0%})", f"limit {cfg.max_missing_frac:.0%}"))
    if missing > 0 and frac <= cfg.max_missing_frac:
        add(TrayCheck("contiguous capture", False, "warn", f"{missing} missing", "some frames were lost"))

    res, med = plane_residual(rec, rows=cfg.tray_rows)
    rep.plane_resid, rep.std_distance = res, med
    pm = float(np.nanmax(np.abs(res))) if np.isfinite(res).any() else np.nan
    add(TrayCheck("flat tray (std-ranging plane residual)", bool(np.isfinite(pm) and pm <= cfg.plane_max_mm), "fail",
                  f"{pm:.1f} mm", f"limit {cfg.plane_max_mm:g} mm; a vessel on the tray gives ≥ 15 mm"))

    refs = None
    try:
        refs = References.from_recordings([rec], source)
    except Exception as e:  # noqa: BLE001 - any calibration failure means the capture is unusable
        add(TrayCheck("calibration fit", False, "fail", "failed", f"{type(e).__name__}: {e}"))
    if refs is not None:
        dg = refs.calib.diagnostics
        rep.tray_depth_mm = float(refs.calib.tray_depth_mm)
        lo, hi = cfg.depth_range_mm
        add(TrayCheck("tray depth plausible", lo <= rep.tray_depth_mm <= hi, "fail", f"{rep.tray_depth_mm:.1f} mm",
                      f"expected {lo:g}–{hi:g} mm"))
        on = float(dg.get("onset_rms_resid_radial_bins", np.nan))
        add(TrayCheck("tray onset fit (single surface)", bool(on <= cfg.onset_rms_max_bins), "fail", f"{on:.3f} bins",
                      f"limit {cfg.onset_rms_max_bins:g}; empty tray ≈ 0.07, glass ≥ 0.12"))
        irf = float(dg.get("irf_rms_resid_rel", np.nan))
        add(TrayCheck("pulse-shape (IRF) fit", bool(irf <= cfg.irf_resid_warn), "warn", f"{irf:.4f}",
                      f"empty tray ≈ 0.007; > {cfg.irf_resid_warn:g} suggests an object"))

    if n >= MIN_TRAY_FRAMES:
        h = n // 2
        a, b = _slice(rec, slice(0, h), rec.name + "_A"), _slice(rec, slice(h, n), rec.name + "_B")
        counts, ok, quiet = {}, True, True
        for tag, ref_rec, test in (("A→B", a, b), ("B→A", b, a)):
            try:
                proc = FrameProcessor(References.from_recordings([ref_rec], "half"), ViewerSettings())
                blk = proc.process(test)
                c = {"occupied": int(blk.frames["occupied"].sum()), "surfaces": int(blk.frames["fsb_found"].sum()),
                     "frames": int(test.n_frames)}
                counts[tag] = c
                ok &= c["occupied"] == 0
                quiet &= c["surfaces"] == 0
            except Exception as e:  # noqa: BLE001
                counts[tag] = {"error": f"{type(e).__name__}: {e}"}
                ok = False
        rep.split_counts = counts
        val = ", ".join(f"{k}: {v.get('occupied', '?')} occupied / {v.get('surfaces', '?')} surfaces"
                        for k, v in counts.items())
        add(TrayCheck("stable scene (split-half presence + FSB)", ok, "fail", val,
                      "each half used as the empty reference for the other; any occupied frame = motion/hand/"
                      "change (every hand/motion test window had some)"))
        if ok and not quiet:
            add(TrayCheck("split-half isolated surfaces", False, "warn", val,
                          "a few single-zone detections between halves; more frames give a steadier reference"))

    if previous is not None and refs is not None:
        try:
            occ = PresenceDetector(previous.calib, previous.recs).predict(rec)["occupied"].mean()
            add(TrayCheck("matches previous capture", bool(occ == 0), "warn", f"{occ:.0%} frames differ",
                          f"against {', '.join(previous.names)}"))
            dd = rep.tray_depth_mm - previous.calib.tray_depth_mm
            add(TrayCheck("tray depth vs previous capture", abs(dd) <= cfg.depth_change_warn_mm, "warn",
                          f"{dd:+.1f} mm", f"limit ±{cfg.depth_change_warn_mm:g} mm"))
        except Exception as e:  # noqa: BLE001
            add(TrayCheck("matches previous capture", False, "warn", "comparison failed", str(e)))
    return rep, refs


# ------------------------------------------------------------------ persistence
def save_tray_h5(frames: list[LiveFrame], report: TrayReport, accepted_anyway: bool = False,
                 directory: Path | None = None, session_info: dict | None = None) -> Path:
    """Save a capture in recorder format (opens in 20_viewer; usable there as an empty reference)."""
    directory = Path(directory or TRAY_DIR)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(frames[0].receiver_realtime_ns * 1e-9))
    path = directory / f"tray_{stamp}_{len(frames)}f.h5"
    k = 1
    while path.exists():
        path = directory / f"tray_{stamp}_{len(frames)}f_{k}.h5"
        k += 1
    attrs = {"tray_capture": 1, "tray_report_json": json.dumps(report.to_dict(), default=str),
             "tray_accepted_anyway": int(bool(accepted_anyway)),
             "tray_config_signature": json.dumps(config_signature(frames[0].config.meta))}
    return write_recorder_h5(path, frames, attrs=attrs, session_info=session_info)


@dataclass
class TrayInfo:
    path: Path
    signature: dict
    report: dict
    accepted_anyway: bool
    n_frames: int
    created: float


def read_tray_info(path: str | Path) -> TrayInfo | None:
    """Tray metadata of a saved capture (None if the file is not a tray capture)."""
    path = Path(path)
    try:
        with h5py.File(path, "r") as h5:
            if "tray_config_signature" not in h5.attrs:
                return None
            sig = json.loads(h5.attrs["tray_config_signature"])
            rep = json.loads(h5.attrs.get("tray_report_json", "{}"))
            acc = bool(int(h5.attrs.get("tray_accepted_anyway", 0)))
            n = int(h5["frames/index/sequence"].shape[0])
    except (OSError, KeyError, ValueError):
        return None
    return TrayInfo(path=path, signature=sig, report=rep, accepted_anyway=acc, n_frames=n,
                    created=float(rep.get("created", path.stat().st_mtime)))


def find_latest_tray(config_meta: dict, directory: Path | None = None) -> TrayInfo | None:
    """Newest accepted capture whose configuration signature matches ``config_meta``."""
    directory = Path(directory or TRAY_DIR)
    if not directory.exists():
        return None
    sig = config_signature(config_meta)
    best = None
    for p in directory.glob("tray_*.h5"):
        info = read_tray_info(p)
        if info is None or info.signature != sig:
            continue
        if not (info.report.get("passed") or info.accepted_anyway):
            continue
        if best is None or info.created > best.created:
            best = info
    return best


def load_tray(path: str | Path) -> tuple[Recording, References]:
    """Load a saved capture (or any empty-tray recording) and build references from it."""
    rec = load_recording_file(path)
    info = read_tray_info(path)
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(info.created)) if info else "?"
    refs = References.from_recordings([rec], f"tray capture {Path(path).name} ({rec.n_frames} frames, {when})")
    return rec, refs
