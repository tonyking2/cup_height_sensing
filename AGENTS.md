# AGENTS.md — Cup Height Sensing (VL53L8CH ToF)

Context file for AI agents and humans working in this project. Read it fully before making changes.

## Goal
Estimate the **height of a drinking vessel** placed in a refrigerator water-dispenser recess, using a
downward-looking ST **VL53L8CH** multizone direct time-of-flight sensor.

**Study 2 (current) scope:** paper cup **and** clear glass mug. One estimator must work for both
materials without being told the material. Plan: [docs/study2_plan.md](docs/study2_plan.md).
Study 1 (paper only) is complete; its scripts load only `STUDY1_VESSELS = ("none", "paper")`.

**Study 1 scope (historical):**
- Paper cup only.
- Offline Python research.
- Accuracy target is exploratory: characterize what accuracy is achievable.
- Approach is physics/algorithm first, with ML (sim-to-real) as a comparison arm.
- Output both per-frame estimates (with confidence) and a "settled" short-window estimate.

The full study plan is in [docs/study_plan.md](docs/study_plan.md), and the literature summary in [docs/literature.md](docs/literature.md).

## Environment
- Python: **`/home/tony/venv/py312/bin/python`** (Python 3.12).
  - Never install into the miniforge base env.
  - Install extra packages only with `/home/tony/venv/py312/bin/pip`.
- The project package is installed editable: `/home/tony/venv/py312/bin/pip install -e .` (package `cupheight`, in `src/`).
- Tests: `/home/tony/venv/py312/bin/python -m pytest tests`.
- GPU: NVIDIA RTX 6000 Ada (48 GB), with torch 2.7.1+cu128. Use it for the differentiable forward model, synthetic data and ML.
- Optuna is available for global optimization. Store studies as SQLite in `experiments/<name>/optuna.db`.
- The workspace is on a Windows drive mounted in WSL (`/mnt/d/...`), so file I/O is slow. Cache decoded arrays in `data/interim/`.

## Directory layout
| Path | Purpose |
|---|---|
| `recordings/` | Raw HDF5 recordings. **Read-only: never modify or move.** |
| `docs/` | Sensor/protocol docs, ST manuals, prior cup-fill analysis, study plan, literature |
| `cup_dimensions.txt` | Ground-truth vessel dimensions (tape measure) |
| `data/manifest.csv` | Recording → class, label height, CV group. Single source of labels. |
| `data/interim/` | Decoded/cached arrays (npz/parquet). Regenerable; not source of truth. |
| `data/synthetic/` | Simulated histogram datasets |
| `src/cupheight/` | Library code (io, qa, calib, localize, features, baselines, forward_model, fit, tracking, synth, ml, evaluate, viz) |
| `scripts/` | Phase CLI entry points, numbered (`00_qa.py`, `01_eda.py`, ...) |
| `notebooks/` | Exploratory notebooks only; move reusable code into `src/` |
| `configs/` | YAML experiment configs |
| `experiments/` | Per-run outputs and Optuna DBs (`experiments/<date>_<name>/`) |
| `models/` | Trained checkpoints |
| `reports/`, `reports/figures/` | Analysis reports and figures |
| `tests/` | pytest unit tests |

## Ground truth
- Paper cup: height **99 mm**, rim OD 90 mm, ID 87 mm. Tapered, wider at the top.
- Glass mug: height **103 mm**, rim OD 82 mm, ID 78 mm. Clear glass, tapered, **handle**, ~7 mm base, ~2.5 mm wall.
- Presets: `cupheight.forward_model.PAPER_CUP`, `GLASS_MUG`.
- Sensor is about 250 mm above the tray (not measured precisely). The empty-tray standard range reads ≈ 252–254 mm in the centre zones.
- Expected rim distance from the sensor is ≈ 151–155 mm.

## Recordings
Each file has ~77 frames at 15 Hz (~5 s). All have 0 sequence gaps and ~100 % valid status.

| Pattern | Files | Meaning | Label |
|---|---|---|---|
| `base_black_0{0,1}.h5` | 2 | Empty dispenser, black tray (baseline / negative control) | H = 0 (no cup) |
| `paper_static_0{0,1,3,4}.h5` | 4 (no `_02`) | Paper cup, not moved | H = 99 mm |
| `paper_motion_0{0..3}.h5` | 4 | Paper cup moved side to side | H = 99 mm |
| `glass_static_0{0..3}.h5`, `glass_motion_0{0,1,2}.h5`, `glass_motion_3.h5` | 8 | Clear glass mug, static / moved by hand | H = 103 mm |

Note that the baselines are named `base_black_*` (not `black_base_*`), and one glass file is `glass_motion_3.h5`.

## Data format (HDF5 written by `vl53l8ch_zmq_v2_recorder`)
The protocol is described in [docs/VL53L8CH_CNH_ZMQ_V2_Client_Protocol_Reference.md](docs/VL53L8CH_CNH_ZMQ_V2_Client_Protocol_Reference.md).
- `frames/data/<name>`: arrays with leading frame axis N.
  - `distance_mm`, `target_status`, `nb_targets`, `ambient_per_spad`, `nb_spads_enabled`: shape (N,8,8).
  - `signal_per_spad`, `range_sigma_mm`, `distance_mm_all`, `reflectance`, `target_status_all`: shape (N,8,8,1).
  - `histogram_raw` (int32) and `histogram_scaler` (int8): shape (N,8,8,18).
  - `ambient_raw` and `ambient_scaler`: shape (N,8,8).
  - `motion_indicator`: shape (N,32), all zero, so not useful.
  - `cnh_raw_block`: shape (N,6108).
- `frames/index/`: `sequence`, `stream_count`, `monotonic_ns`, `realtime_ns`, `receiver_realtime_ns`, `config_id`, `silicon_temp_degc`.
- `frames/metadata_json`: per-frame JSON.
- `config/<id>/metadata_json`: CONFIG JSON (`ranging`, `cnh`). There are also binary calibration blobs.

### Decoding rules (must follow)
- Decode CNH as `H = np.ldexp(histogram_raw.astype(np.float64), -histogram_scaler.astype(np.int32))`, and the same for ambient.
  - Scalers vary per bin, so never compare raw integers.
- CNH is already ambient-subtracted and normalized. **Do not subtract CNH ambient again.**
  - Small negative bins (≈ −1) are normal; keep them for fitting.
- Valid standard-ranging target: `target_status in {5, 9}` and `nb_targets > 0`.
- Read array shapes and `targets_per_zone` from the data and config, not hard-coded constants.
- Spatial indexing is `[row, col]` in native ST zone order. Physical orientation has not been established.

### Active sensor configuration (from CONFIG)
- 8×8 zones, 45°×45° FoV (≈ 26 mm per zone at the tray), autonomous mode at 15 Hz, 14 ms integration.
- 1 target per zone, target order = strongest, sharpener 1 %, glare filter 300 mm / 1.5 %.
- CNH:
  - `start_bin = -3`, `num_bins = 18`, `subsample = 1`, bin width **37.5348 mm**, `pulse_width_bins = 10`.
  - CONFIG reports `min/max_distance_mm` = 187–450 mm (ST helper bounds). Phase 2 showed these do **not** bound where a leading edge is visible (see below).
  - `ref_bin_offset = -6144`, 64 aggregates with identity `map_id`.

## Key data observations (from initial inspection)
- **Empty tray:**
  - Centre zones read ~252–254 mm with modest signal (~700–1100 kcps/spad).
  - Row 0 shows an edge or wall structure (215–248 mm).
  - Row 5 reads ~265 mm with weak signal.
  - Rows 6–7 see far returns (~1075 mm) with very weak signal. **Mask or model these zones.**
- **Paper cup interior:** very bright (5–8k kcps/spad) and reads **~265–278 mm**, which is deeper than the tray, because of multipath and the cup floor. The interior is not the rim.
- **Rim and wall zones:** mixed pixels reading ~184–210 mm. Standard ranging never reports the true rim (~151 mm).
- **Rim/inner-wall leading edge is inside the CNH window** (Phase 2 correction of an earlier assumption).
  - With the calibrated mapping `onset = k0 + range/37.53` (k0 ≈ 0.38 bins), the tray onset is at bin ≈ 7.1 and a 151 mm rim starts at bin ≈ 4.4.
  - Bins 0–3 are empty in all recordings, so nothing is truncated for this cup.
  - Leading-edge (CFD 30 %) analysis shows rim zones ≈ 3.1–3.3 bins earlier than the baseline. This is a height cue, but mixtures bias it.
- **CNH timing is radial (slant) range;** standard-ranging `distance_mm` is perpendicular-like. Do not mix them without a cos correction.
- **Calibration** lives in `models/sensor_calib.npz` (built by `scripts/01_eda.py`; load with `cupheight.calib.SensorCalib.load`). It contains:
  - the IRF: a box of ≈ 7.1 bins ⊗ (narrow Gaussian + EMG tail);
  - k0, tray depth and tilt;
  - per-zone timing offsets;
  - empty-scene background histograms;
  - the noise model (var ≈ 0.086·m + 3.5e-4·m² + 0.003).
- **Pulse width:** ~10 bins, so returns are heavily smeared. Peak bin or centroid alone does not give distance.
- Cup position varies by about ±0.5 zone between static recordings. Motion files sweep the cup across the FoV.

## Methodology rules
1. **Single-height limitation.** All labeled cups are 99 mm.
   - A constant predictor scores MAE = 0, so always report it as baseline B0.
   - Report sensitivity (dĥ/dh) only from simulation or new data, and say so explicitly.
2. **Validation:** use leave-one-recording-out (LORO), grouped by recording. **Never split frames randomly.** Adjacent frames are near-duplicates.
3. **Negative control:** every estimator must also run on `base_black_*` (expected H ≈ 0 / "no cup"). Report the false-detection rate.
4. **Overfitting guard:** Optuna and any tuning may adjust only nuisance or robustness parameters, never a direct offset to the 99 mm label. Evaluate the objective on held-out recordings.
5. **No deep nets trained on real frames alone.** ML must be trained on synthetic data from the calibrated forward model; real data is for validation and, optionally, light nuisance fine-tuning under LORO.
6. **Report everything:**
   - Report signed bias, MAE, RMSE, median and P95 |error|, per-frame std, abstain rate and empty-tray false-positive rate.
   - Report these separately for static and motion recordings, with bootstrap CIs over recordings.
7. **Reproducibility:**
   - Seed all RNGs.
   - Each experiment writes its config, git-free provenance (input file SHA-256 and code version string) and metrics JSON to `experiments/<run>/`.
   - Figures go to `reports/figures/`.

## Methods roadmap (see study plan for detail)
1. Data I/O and QA. Then EDA: impulse response (IRF) from the empty tray, bin→mm calibration, noise model and cup localization.
2. Baselines:
   - B0 constant.
   - B1 standard ranging: tray minus low-percentile cup distance.
   - B2 CNH leading edge vs baseline.
   - B3 baseline-subtracted early-bin residual energy.
3. **Primary:** a differentiable parametric cup forward model (tray, rim, tapered wall, interior with multipath), using zone-frustum ray casting and a left-truncated CNH window. Fit jointly to all 64 zones per frame. References: Sifferman et al. 2023/2025.
4. Synthetic sensitivity sweep (H 40–180 mm), CRB and robustness vs position and motion.
5. ML arm: domain-randomized synthetic data, then a small CNN or MLP, validated on real data.
6. Temporal estimation: settled-window robust median plus a 1-D Kalman filter, with confidence gating and abstention.
7. LORO evaluation, final report, and recommendations for collecting more data:
   - spacers or cut-down cups at several heights;
   - an earlier CNH `start_bin` or more standoff;
   - targets_per_zone > 1 with "closest" order.

## Pipeline and status (Study 1 complete: see [reports/final_report.md](reports/final_report.md))
| Script | Output |
|---|---|
| `scripts/00_qa.py` | `reports/qa/` |
| `scripts/01_eda.py` | `models/sensor_calib.npz`, `reports/eda_summary.md`, `reports/figures/eda_*` |
| `scripts/03_baselines.py` | `experiments/<date>_baselines_loro/` |
| `scripts/04_physics_loro.py` | `experiments/<date>_physics_loro/` (selfcal + anchored) |
| `scripts/05_sensitivity.py` | `experiments/<date>_sensitivity/`, `reports/figures/sens_*` |
| `scripts/06_ml_sim2real.py` | `experiments/<date>_ml_loro/` (+ `optuna.db`), `models/ml_*.pt` |
| `scripts/06b_ml_sensitivity.py` | `experiments/<date>_ml_sensitivity/` |
| `scripts/07_evaluate.py` | `experiments/<date>_evaluation/`, `reports/metrics_table.md`, `reports/figures/eval_*` |

### Key LORO results at 99 mm
| Estimator | Static MAE | Motion MAE | Bias | Empty-tray false positives | Synthetic slope |
|---|---|---|---|---|---|
| Sim-trained CNN | 0.8 mm | 1.6 mm | — | 0 % | 1.01 |
| Physics, anchored | 1.7 mm | 2.1 mm | — | 0 % | — |
| Physics, self-calibrated (label-free) | — | — | +5.5 mm (consistent) | 0 % | — |
| B2 leading edge | 18 mm | — | over-reads | — | — |
| B1 standard ranging | — | — | −21 to −33 mm | — | — |

All of these are validated at **one real height only**; height tracking is shown in simulation only.

### Pitfalls learned (read before changing models)
- **Every `paper_motion_*` recording contains the operator's hand/arm** (rows 5–7, 200–245 mm, bright). Never use motion recordings for calibration; treat them as hand-robustness tests.
- **The forward model must use soft (sigmoid) ray classification.** Hard hit/miss classification makes the loss discontinuous, and autograd gradients then point the wrong way, so fits drift.
- **Parametrise cup position as the rim-centre angle (u, v) = tan, not tray mm.** The visible footprint is at rim depth.
- **Initialise per-frame fits with the GPU grid search,** not a single start, because the cup is often partly outside the FoV.
- **Use the robust per-zone χ² (`robust_c = 30`)**, otherwise hand zones dominate the fit.
- **Albedos are linear,** so solve them in closed form (`solve_albedos`) and alternate with nonlinear nuisance updates.
- **The label-free physics fit reads about +5.5 mm high.** The suspected cause is amplitude-dependent timing (pile-up/range walk) on the bright cup. A global time shift is degenerate with H, so do not add one to selfcal mode.
- **Tray reflectance is non-uniform:** derive sensor gain from amplitude / (ST reflectance · geometry), not from raw tray amplitude.
- On the `/mnt/d` drive, a file created and run in the same parallel tool batch may not exist yet. Create first, then run.

## Study 2 (paper + glass): status and key facts — see [reports/final_report_study2.md](reports/final_report_study2.md)
| Script | Output |
|---|---|
| `scripts/10_glass_eda.py` | `reports/glass_eda_summary.md`, `reports/figures/glass_eda_*` |
| `scripts/11_glass_transfer.py` | `experiments/<date>_glass_transfer/` (Study 1 estimators on glass) |
| `scripts/12_fsb_loro.py` | `experiments/<date>_fsb_loro/` (FSB default/nested, rim-circle, presence) |
| `scripts/13_ml_v2.py` | `experiments/<date>_ml_v2/`, `models/ml_v2_*.pt` |
| `scripts/14_sensitivity_study2.py` | `experiments/<date>_sensitivity2/`, `reports/figures/sens2_*` |
| `scripts/15_evaluate_study2.py` | `experiments/<date>_evaluation2/`, `reports/metrics_table_study2.md`, `reports/figures/eval2_*` |
| `scripts/16_guide_figures.py` | `reports/figures/guide_*`, `experiments/<date>_guide/guide_numbers.json`. Feeds [reports/algorithm_guide_study2.md](reports/algorithm_guide_study2.md), the textbook-style FSB guide |
| `scripts/20_viewer.py` | FSB Explorer GUI (`cupheight.viewer`). Runs in `/home/tony/venv/pyqt6` (PyQt6 + pyqtgraph), not py312. |
| `scripts/21_live_viewer.py` | FSB Live: real-time GUI fed by the sensor SBC over ZMQ V2 (`cupheight.viewer.live_app`, `cupheight.live`); `--headless` for console output. Runs in `/home/tony/venv/pyqt6` (+ pyzmq). Tray captures → `data/tray_captures/`. |

**Viewer (`cupheight.viewer`):**
- `pipeline.run_pipeline` is Qt-free: `FrameProcessor` (per-frame part) + `apply_temporal` (causal windows).
  - It reproduced the `12_fsb_loro` per-frame predictions to 1e-14 in py312 (torch 2.7).
  - In the pyqt6 venv (torch 2.15) per-frame heights differ by up to ~4 mm, because the batched LBFGS FSB fit is not converged per zone. LORO MAEs stay within ~0.1–0.6 mm of the report.
  - Keep it in sync if the estimator wiring changes.
- **`ViewerSettings.fit_mode`:**
  - `"recording"` (report): one LBFGS over all frames. A zone's result depends on the other zones in the batch: single-frame vs whole-recording fits differ by a median of 0.9 mm, up to 17 mm.
  - `"frame"` (live): each frame is fitted alone in a CPU process pool (`FramePool`, spawn). This is deterministic regardless of batching.
  - LORO MAE in `"frame"` mode: paper static 2.0 / motion 1.3, glass static 3.1 / motion 1.2 mm (`"recording"`: 1.1 / 0.9 / 3.1 / 1.4). 0 % empty false positives in both.
  - GPU single-frame fits are slow (~1.9 s, launch overhead); CPU takes ~130 ms.
- `explain.py` and `xsection.py` are also Qt-free and unit-tested.
- Qt code lives in `viewer/widgets/`, `viewer/app.py` and `viewer/live_app.py` (`LiveWindow` subclasses `MainWindow`).
- Widgets build their layout once and only update data on later `set_result` calls (needed for live redraws).
- `io.load_recording_file(path)` loads any `.h5` without caching.
- `FSBEstimator.zone_fits` carries extra diagnostic columns (`g`, `c`, `chi2`, `range_mm`, `ok_amp`, `ok_onset`, `ok_height`).

**Live (`cupheight.live`, Qt-free):**
- **Modules:**
  - `protocol`: name-based decoding and validation, `GET_CONFIG` retry.
  - `client`: receiver thread. CONFIG is cached per (session, config_id). Only `sequence` gaps count as loss; `stream_count` jumps are normal for this publisher.
  - `frames`: ring buffer, `recording_from_frames`, recorder-format `.h5` writer/reader.
  - `tray`: capture, validation, save, auto-load.
  - `engine`: `LiveEngine`, `LiveSession`.
  - `headless`.
- **Parity:** `LiveEngine` output equals `run_pipeline(..., fit_mode="frame")` on the same frames for any batching (tested).
- **Tray capture replaces `base_black_*`.** It is always required live; the latest capture with a matching config signature is auto-loaded.
- **Tray validation** (tuned on the recordings):
  - plane residual of std ranging over rows 1–4 > 6 mm → fail (empty ≤ 2.3; glass 17–25; paper 45–53);
  - onset-fit RMS > 0.12 bins → fail;
  - split-half occupied frames → fail (every motion window had some);
  - isolated split-half surfaces → warn only.
  - ≥ 32 frames gave no false failures on the empty recordings; 8–16 frames occasionally show isolated surfaces.
- **Config changes:** a different config signature than the tray reference suspends estimation. A new CONFIG/session clears the history.
- **Tests** use a fake publisher (`tests/zmq_fake_publisher.py`, test helper only).
- **WSL:** `orangepi` must resolve inside WSL (Linux `/etc/hosts`), or pass an IP with `--host`.

**Recommended estimator (material-agnostic, label-free):**
- Use `cupheight.fsb.FSBEstimator` (call `fit_empty_stats` on the empty recordings).
- Pass its output through `tracking.upper_quantile_track` (1 s window, q = 0.75).
- Gate it with `presence.PresenceDetector`.

LORO MAE:

| | Paper static | Paper motion | Glass static | Glass motion |
|---|---|---|---|---|
| MAE | 1.3 mm | 0.9 mm | 3.1 mm | 1.4 mm |

Empty-tray false positives: 0 %.

**Glass physics and pitfalls:**
- **Clear glass is almost invisible.** It gives ~10 % of the paper cup's excess signal, and standard ranging reads deeper than the tray.
- **Height comes from specular rim glints.** They appear only where the rim crosses the plane through the sensor nadir and the cup axis: 1–3 zones, mostly rows 0 and 5 in these recordings.
- **Use the highest surface, not the strongest.** Missed glints only produce *lower* heights, which is why the rolling upper quantile works.
- **Row 0 has wall/edge structure in the empty scene.** Fit with the empty-scene template (`FSBConfig.use_template`), or row-0 glints read 15–25 mm low.
- **Study 1 presence (signal excess > 20 000) misses static glass.** Use the χ² presence detector.

**Known failures (do not use on glass):**
- Study 1 CNN / physics / baselines.
- CNN v2: sim-to-real gap, reads 20–37 mm high on real glass.
- Analysis-by-synthesis glass fit: not identifiable.
- Rim-circle / hybrid: reads low for tall vessels in simulation.

**FSB reads low for vessels ≥ 120 mm in simulation** (−2 to −8 mm). The cause is **leading-edge blending**: rim light and inner-wall light form one early pulse, whose fitted onset lands late. It is *not* the zone-centre angle approximation (≈ 0 mm median); see the guide, §5.11. Real data cover 99–103 mm only.

**Glass model:** `glass_model.GlassForwardModel`, with presets `forward_model.PAPER_CUP` / `GLASS_MUG`.
- `Nuisance` takes a `spec`.
- `solve_albedos` uses `fm.ALBEDO_MAP`.

## Coding conventions
- Library code lives in `src/cupheight/`; scripts are thin wrappers. Type hints and docstrings go on public functions.
- Units: millimetres for distances, seconds for time, and CNH bin index as float for sub-bin positions.
- Never write into `recordings/` or `docs/` (except study docs). Generated artifacts go to `data/interim`, `experiments`, `models` or `reports`.
- Add focused pytest tests for decoding, geometry and forward-model sanity (e.g., an empty scene reproduces the baseline).
