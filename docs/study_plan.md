# Paper-Cup Height Estimation from VL53L8CH ToF: Research & Study Plan

> **Status:** all phases are executed. Results are in [../reports/final_report.md](../reports/final_report.md).
>
> Deviations from the plan, found during the work:
> - The rim's leading edge is inside the CNH window.
> - The motion recordings contain a hand, so nuisance calibration uses static recordings only.
> - The forward model uses soft ray classification and a robust per-zone likelihood.
> - Optuna was used only for the ML arm, with a label-free objective. The physics nuisances are fitted, not tuned.

## 1. Problem statement
Estimate the height of a drinking vessel in a refrigerator dispenser recess from a downward-looking
ST VL53L8CH (8x8 zones, 15 Hz, 14 ms integration, 1 target/zone, "strongest" order, CNH 18 bins).
Scope of study 1: **paper cup only** (H = 99 mm, rim OD 90 mm, ID 87 mm). Glass recordings are ignored.

User decisions: exploratory accuracy target (characterize achievable accuracy), physics/algorithm first
with ML as a comparison, offline Python research only, both per-frame and settled-window estimates,
use the existing venv /home/tony/venv/py312, and more labeled data is "maybe" (plan must work without it but
should recommend it).

## 2. What the data looks like (findings from initial inspection)
- 18 HDF5 files, each ~77 frames (~5 s at 15 Hz), with 0 sequence gaps, ~100% valid status, and silicon temperature 44–45 °C.
  - Baseline files are named `base_black_00/01.h5` (not `black_base_*`).
  - Paper files: `paper_static_00/01/03/04.h5` (there is no `_02`) and `paper_motion_00..03.h5`.
  - Glass: 8 files, out of scope.
- CONFIG: CNH `start_bin = -3`, 18 bins × 37.53 mm, window ≈ **187–450 mm**, `pulse_width_bins = 10`, sharpener 1 %, glare filter 300 mm / 1.5 %.
- Empty tray (black): standard range ≈ 252–254 mm, low signal (~700–1000 kcps/spad).
  - Rows 6–7 see beyond the tray (~1075 mm, invalid for CNH).
  - Row 0 shows an edge or wall structure (215–248 mm).
- Paper cup:
  - Interior zones are very bright (5–8k kcps) and read **~265–278 mm**, which is *deeper* than the tray (multipath / cup floor).
  - Rim and wall zones read 184–210 mm. These are mixed pixels, and the reading is not the true rim distance of ~151–155 mm.
- ~~The rim at ~151 mm is outside the CNH window.~~ **Corrected in Phase 2:** the calibrated range→onset mapping puts a 151 mm rim's leading edge at bin ≈ 4.4, which is inside the window (tray onset ≈ 7.1). The CONFIG 187–450 mm bounds do not limit leading-edge visibility. Very tall vessels (rim < ~10 mm from the sensor) would be truncated.
- Quick CNH leading-edge (CFD 30 %) test: the rim/wall zones show a **≈3.1–3.3 bin (≈116–125 mm) earlier edge** than the baseline, consistently across all 4 static files.
  - So a height-sensitive cue exists, but it is biased and needs a proper model.
- Cup position varies across recordings (signal centroid ranges over about ±0.5 zone, roughly ±13 mm). Motion files sweep the cup across the FoV.
- Prior internal report (`docs/VL53L8CH_Cup_Fill_Analysis.pdf`) is consistent with these findings. It recommends empty-reference normalization, pulse-template fitting, leave-one-recording-out (LORO) validation, and no deep nets on tiny data.

**Critical limitation:** all labeled cups are the same height (99 mm). Any estimator can be checked only for
**bias and precision at one point**. Height *sensitivity* (slope dĥ/dh) cannot be measured empirically, and a
constant predictor scores MAE = 0. The study must therefore rely on physics, use the empty tray (h = 0) as a
second anchor and negative control, and use simulation for sensitivity. Results will be reported with that caveat.

## 3. Literature basis (summary of review)
No published cup or container height method exists for VL53-class multizone sensors. The best matching line of work:
- **Sifferman, Gupta, Gleicher et al.** Transient-histogram forward models with a measured impulse response (IRF), and analysis-by-synthesis fitting of parametric scenes from very few low-res ToF pixels.
  - arXiv 2308.13473, 2408.03838, 2509.16132, 2403.17801, 2509.16122.
  - Code reference: uwgraphics/mini_tof.
- **Sim-to-real on SPAD histograms:** Scholes/Mora-Martín 2210.05644; Ruget 2011.11444; Pixels2Pose.
- **Waveform deconvolution / decomposition:** Wu 2011 (Richardson-Lucy), Hernandez-Marin 2007, Mallet & Bretar 2009. These are ill-posed with 18 bins and a 10-bin pulse, so they are usable only with priors.
- **Sub-bin timing with an IRF-aware model:** Heide 2018 (1806.03381). **Signal/background unmixing:** Rapp & Goyal 2016.
- **Validation:** grouped CV by recording (Roberts 2017).

Ranked method families for this problem:
1. **Parametric cup forward model, fitted jointly to all 64 CNH histograms** (analysis-by-synthesis, left-truncated window). This is the primary method.
2. Empty-tray baseline differencing plus leading-edge or residual-energy features with a physics-based calibration. This is the strong baseline.
3. Simulation-trained small CNN/MLP (domain randomized) used as an initializer or comparison. This is the ML arm.
4. IRF deconvolution (NNLS / sparse), used as a diagnostic.
5. Depth-map geometry (rim/circle localization), used for cup localization and as a naive baseline.

## 4. Approach

### Phase 0: Project setup (after approval)
- Directories: see §6. Create `AGENTS.md` (project context: sensor, protocol, data facts, conventions, pitfalls), `README.md`, and `pyproject.toml` (local editable package `cupheight`).
- Python env: **`/home/tony/venv/py312`** (Python 3.12.3). It already has numpy 2.2, h5py 3.14, scipy 1.15, pandas 2.3, matplotlib 3.10, scikit-learn 1.7, optuna 4.8, torch 2.7.1+cu128 (CUDA OK), pytest 9 and tqdm.
  - Install the project editable there (`/home/tony/venv/py312/bin/pip install -e .`).
  - Install any extra package only into this venv, never into the miniforge base. Record the interpreter path in AGENTS.md.

### Phase 1: Data layer and QA
- `cupheight.io`: HDF5 loader that decodes by name.
  - Decode CNH as `ldexp(raw, -scaler)`, and keep the signed small negatives.
  - Attach CONFIG and use it to compute per-bin distances.
- Recording manifest (CSV): file, class (base / paper_static / paper_motion), label height (0 or 99), and a group id for CV.
- QA report: frame continuity, status validity, temperature, raw-block vs parsed consistency, and the zones outside the tray (rows 6–7, far returns) to mask.

### Phase 2: EDA and sensor characterization
- Figures of per-zone maps (distance, signal, sigma, reflectance, ambient) and per-zone CNH histograms for each class, plus temporal stability.
- **IRF / pulse template** from the empty tray: per-zone mean histogram, then fit a parametric pulse shape (EMG ⊗ bin box) with a sub-bin offset.
  - Check whether the shape is zone-invariant.
  - Also derive the bin→mm mapping (offset from `start_bin`, `ref_bin_offset`, and the 254 mm tray anchor).
- **Noise model:** per-bin variance vs mean across frames (used for likelihood weighting and synthetic data).
- **Cup localization:** signal/reflectance-based mask, plus a disk-model centroid fit (x, y) per frame.

### Phase 3: Baseline estimators (each evaluated per-frame and settled)
- B0: constant 99 mm. This is the reference only, and shows why MAE alone is insufficient.
- B1: standard ranging. `tray_ref − min/low-percentile valid distance` over cup-mask zones.
- B2: CNH leading-edge (CFD fraction f).
  - Height = `max over rim zones of (edge_base − edge_cup)·37.53 mm`, with an optional geometric/mixing correction.
- B3: baseline-subtracted early-bin residual energy, and cumulative-histogram quantile shifts.

### Phase 4: Primary physics model (analysis-by-synthesis)
Forward model for zone z:

`h_z(b) = Σ_k a_k · A_zk(θ) · IRF(b − d_zk(θ)/Δ) + ε`, restricted to the CNH window (the truncation is explicit).

- Components: tray (black), rim annulus (top edge at sensor-to-tray − H), cup outer wall (tapered), and cup interior/floor with a multipath delay term.
- Geometry θ = cup centre (x, y), height H, rim radius, and taper.
  - Per-zone area fractions A_zk come from projecting the zone frustum (45°×45° FoV, 8×8) onto the scene with supersampled ray casting.
  - Per-ray distances use the true slant range.
- Nuisance parameters: per-material albedo, a multipath gain/delay for the interior, and a global time offset.
  - Calibrate these on the empty tray (time offset, tray albedo) and on the cup data with **LORO**, so the H estimate stays honest.
- Implementation: PyTorch differentiable renderer on GPU.
  - Fit H with multi-start (grid over x, y, H) followed by gradient refinement.
  - Use a Poisson or heteroscedastic Gaussian loss from the Phase 2 noise model.
- Outputs: per-frame Ĥ, (x̂, ŷ), and confidence (residual χ², Laplace/profile-likelihood CI on H, rim-truncation flag).
- **Identifiability check:** profile likelihood of H on real frames. Is the minimum sharp and near 99 mm?
- Optuna (GPU) tunes **only nuisance/robustness hyperparameters** (loss weights, zone masks, pulse model variant, multipath prior) under LORO, with the objective being held-out |bias| plus a spread penalty.
  - Guard against overfitting to the single label: the objective also requires empty-tray recordings to return "no cup" / H ≈ 0.

### Phase 5: Sensitivity and accuracy characterization (compensating for the single height)
- Synthetic sweep with the calibrated forward model and the measured noise: H in 40–180 mm, random (x, y), and albedo jitter.
  - Report Cramér-Rao bound, bias, and slope for each estimator vs H and position.
  - Flag the height regime where the rim exits the CNH window (H ≳ 63 mm already puts the rim < 187 mm).
- Check that real 99 mm frames fall on the synthetic manifold (residual distributions, embedding).
- Robustness on real data: error vs cup position (centroid), static vs motion, and frame-to-frame jitter.

### Phase 6: ML comparison arm
- Domain-randomized synthetic dataset (GPU) from the Phase 4 renderer. Randomize H, position, taper, albedo, multipath, noise, ambient, and IRF jitter.
- Models: a small 2D-CNN over (8×8×18 histogram + residual vs baseline + signal map), and an MLP on engineered features.
- Train on synthetic only, then validate on all real recordings (99 mm and empty).
  - Optional light fine-tuning of nuisance layers only, under LORO.
- Optuna for architecture and augmentation hyperparameters, with a synthetic validation split plus a real-data bias penalty.
- Compare against Phase 4 on real bias/precision and synthetic sensitivity.

### Phase 7: Temporal estimation
- Settled estimate: robust median over a short window (e.g., 0.5–1 s), gated by cup-stillness (centroid velocity) and fit confidence.
- Per-frame tracking: a 1-D Kalman filter on H (near-constant), driven by the per-frame fit and its variance.
  - Reject and abstain on low confidence; report the abstain rate.

### Phase 8: Evaluation and reporting
- Protocol: leave-one-recording-out over the 8 paper recordings and 2 empty recordings. Never split frames randomly.
- Metrics:
  - Signed bias, MAE, RMSE, median and P95 |error|, and per-recording medians with bootstrap CIs.
  - Per-frame std (precision) and abstain rate.
  - Empty-tray false-detection rate.
  - Synthetic slope and CRB vs H.
- Final report (`reports/`): method comparison table, figures, limitations, and recommendations.
- **Data-collection recommendations** (the "maybe" more-data path):
  - Same cup on spacers of known thickness, and cut-down cups (≥4 heights).
  - Varied positions.
  - Shift the CNH window earlier (start_bin more negative) or increase standoff so the rim falls inside the window.
  - Try targets_per_zone > 1 with "closest" ordering.
  - A white-card IRF at known heights.
  - Record metadata labels.

## 5. Risks and considerations
- Single height label: sensitivity is unverifiable empirically. Mitigate with physics, simulation, the h = 0 anchor, and transparent reporting.
- Rim visibility: the rim's leading edge is inside the CNH window (Phase 2). Height information still comes from mixed-pixel shapes (thin rim, inner wall, interior multipath), so model mismatch is the main risk.
- Multipath inside the white cup (interior reads deeper than the tray) must be modeled, not ignored.
- Zones beyond the tray (rows 6–7) and the row-0 wall structure need masking or modeling.
- Overfitting via Optuna to one label: restrict tuning to nuisance parameters and include negative controls.
- Python env: `/home/tony/venv/py312` already has all required packages (torch CUDA verified). No installs expected.
- The GPU is an RTX 6000 Ada (48 GB), which is sufficient.

## 6. Proposed directory layout (created after approval)
```
cup_height_sensing/
  AGENTS.md                 # project context for agents/humans
  README.md
  pyproject.toml            # editable package 'cupheight'
  cup_dimensions.txt        # (existing)
  docs/                     # (existing) + docs/literature.md (review summary + refs)
  recordings/               # (existing, read-only raw data)
  data/
    manifest.csv            # recording -> class, label, group
    interim/                # decoded/cached arrays (npz/parquet)
    synthetic/              # generated training/sensitivity sets
  src/cupheight/
    io.py  qa.py  calib.py  localize.py  features.py
    baselines.py  forward_model.py  fit.py  tracking.py
    synth.py  ml/  evaluate.py  viz.py
  scripts/                  # CLI entry points per phase (00_qa.py, 01_eda.py, ...)
  notebooks/                # exploratory notebooks
  configs/                  # YAML experiment configs
  experiments/              # optuna DBs, run outputs (per-run subfolders)
  models/                   # trained checkpoints
  reports/
    figures/
  tests/                    # unit tests (io decoding, geometry, forward model sanity)
```

## 7. Todos (tracked in SQL)
1. setup-project: directories, AGENTS.md, README, pyproject, env install
2. data-io-qa: loader, manifest, QA report
3. eda-characterization: maps, histograms, IRF, bin→mm, noise model, cup localization
4. baselines: B0–B3, per-frame and settled
5. forward-model: geometry/zone projection, renderer, truncation, multipath
6. physics-fit: per-frame fit, confidence, identifiability, Optuna nuisance tuning (LORO)
7. sensitivity-sim: synthetic sweep, CRB, manifold check, robustness vs position/motion
8. ml-arm: synthetic dataset, CNN/MLP, Optuna, real-data validation
9. temporal: settled window and Kalman tracking with gating
10. evaluation-report: LORO evaluation, comparison, final report and data-collection protocol
