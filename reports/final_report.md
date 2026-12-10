# Study 1: paper-cup height from VL53L8CH CNH histograms — final report

All numbers come from scripts in `scripts/` and are recorded under `experiments/20261208_*`. Figures are in `figures/`.

## 1. Headline

| Estimator | Uses height labels? | Static per-frame bias / MAE (mm) | Motion (cup moved by hand) bias / MAE (mm) | Per-frame jitter static / motion (mm) | Empty-tray false detections | Synthetic slope dĥ/dH (40–180 mm, model mismatch) |
|---|---|---|---|---|---|---|
| **ML: CNN trained on simulation only** | no | −0.5 / 0.8 | −1.0 / 1.6 | 0.5 / 1.7 | 0 % | **1.01** (MAE 1.3 mm; 1.6 with hand clutter) |
| Physics fit, label-anchored | yes (99 mm, LORO) | +1.4 / 1.7 | +1.0 / 2.1 | 0.1 / 2.0 | 0 % | — (anchored at one height) |
| **Physics fit, self-calibrated** | **no** | +5.4 / 5.4 | +5.8 / 5.8 | 0.1 / 1.7 | 0 % | 1.06 (MAE 5.7 mm) |
| B2: CNH leading edge | no | +17.7 / 17.7 | +6.2 / 8.4 | 1.4 / 7.6 | 0 % | 1.16 (MAE 19 mm) |
| B3: early residual energy (scaled at 99 mm) | yes | +0.2 / 7.2 | −9.8 / 16.9 | 0.9 / 17.8 | 0 % | ≈15 (strongly non-linear) |
| B1: standard ranging | no | −21.1 / 21.1 | −32.5 / 32.5 | 1.4 / 7.4 | 0 % | n/a |
| B0: constant 99 mm | (it *is* the label) | 0 / 0 | 0 / 0 | 0 | **100 %** | 0 |

Metrics are leave-one-recording-out over 4 static and 4 motion paper recordings (≈ 77 frames each). The empty-tray rate is from 2 recordings. Bootstrap CIs over recordings are in [metrics_table.md](metrics_table.md).

**Settled estimate** (0.5 s window, gated on cup stillness and spread):
- Static, CNN: −0.5 / 0.7 mm, abstaining on 1 % of frames.
- Static, physics self-calibrated: +5.4 / 5.4 mm, 1 % abstain.
- Motion recordings: as designed, the settled estimate abstains on 88–95 % of frames.

**Main conclusions**

1. **This sensor and data can recover cup height to about 1–2 mm on paper cups**, in this fixture.
   - Under LORO, the sim-to-real CNN reaches **0.8 mm MAE static and 1.6 mm with hand motion**. It never saw a real label, and all model selection was label-free.
   - The label-anchored physics fit reaches 1.7 / 2.1 mm.
2. **Without any label, the physics model is biased by +5.5 mm.** The bias is very consistent: 104.1–105.7 mm on all 8 held-out recordings.
   - A simulation with mismatched nuisance parameters reproduces the same +5 to +7 mm bias at 99 mm.
   - The real leading edges arrive earlier than the model predicts. B2 reads 87 mm in simulation but 102–119 mm on real data at 99 mm.
   - Likely cause: amplitude-dependent timing (SPAD pile-up / range walk) on the 10× brighter white cup, which the dim black-tray IRF calibration cannot capture. See §5.
3. **Simple estimators are inadequate.**
   - Standard ranging never sees the rim and under-reads by 21–33 mm.
   - Leading-edge timing over-reads by up to 18 mm and is position-dependent.
   - Energy features are strongly non-linear in H.
4. **Every height result is validated at a single true height (99 mm).** Height *tracking* (slope ≈ 1) is shown only in simulation. A real multi-height capture is the most important next step (§6).

## 2. Data and sensor findings (Phases 1–2)

See [qa/qa_report.md](qa/qa_report.md) and [eda_summary.md](eda_summary.md).

**Data quality**
- All 10 in-scope recordings are clean: 0 sequence gaps, about 100 % valid status, identical CONFIG, and raw CNH blocks byte-identical to the parsed arrays.
- `stream_count` advances by 4 per frame (wrap step 132). This matches the earlier cup-fill report and is not frame loss.

**Impulse response (IRF)**
- The IRF is a box of 7.1 bins convolved with a timing kernel (narrow Gaussian plus EMG tail, τ ≈ 1.07 bins). It fits 32 tray zones with 0.67 % RMS residual. [figures/eda_irf_fit.png](figures/eda_irf_fit.png)

**Timing geometry**
- **CNH timing is radial range.** A radial flat-tray model fits zone onsets with 0.07 bins RMS, against 0.23 bins for a constant (perpendicular) model.
- Standard ranging reports perpendicular-like distances.
- Per-zone timing offsets of about ±0.1 bin are corrected with a stored map.

**Correction to an earlier assumption**
- The rim's leading edge is **inside** the CNH window.
- Calibrated `onset = 0.38 + range/37.53` gives a 151 mm rim onset at bin ≈ 4.4, against 7.1 for the tray.
- The CONFIG figure `min_distance_mm = 187` does not limit leading-edge visibility.

**Noise and sensor behaviour**
- Frame-to-frame variance ≈ 0.086·m + 3.5e-4·m² + 0.003. This is about 3 % at tray level.
- The sensor's dynamic SPAD selection cuts enabled SPADs from 4096 to as low as 768 over the bright cup. CNH behaves as a per-SPAD rate.

**Scene structure**
- The tray reflectance is non-uniform (ST estimate 23–36 %, 2 % in row 5).
- The sensor gain was therefore modelled as `G₀·cos^k θ` from amplitude / reflectance (±6 %).

**Cup position**
- The cup sits at a different place in each static recording (centroid jitter < 0.5 mm).
- The motion recordings sweep 60–105 mm sideways. [figures/eda_cup_tracks.png](figures/eda_cup_tracks.png)

**Important confounder: every `paper_motion_*` recording contains the operator's hand or arm**
- It appears as 11–13 zones in rows 5–7 at 200–245 mm with strong signal, where the empty scene sees the floor at about 1075 mm.
- Motion results therefore measure robustness to a hand holding the cup. Motion recordings were never used for calibration.

## 3. Methods (summary)

| Component | Module | Key points |
|---|---|---|
| I/O, QA | `io.py`, `qa.py` | Decode by name; `ldexp` CNH decoding; cache in `data/interim/` |
| Calibration | `calib.py`, `pulse.py`, `geometry.py` | Parametric IRF; radial range→onset; per-zone offsets; noise model; empty-scene background. Built from empty-tray recordings only. |
| Baselines | `baselines.py` | B0–B3 as defined in the plan. Presence is the total excess `signal_per_spad` > 20 000 (empty ≤ 330, cup ≥ 63 000). |
| Forward model | `forward_model.py` | See the list below. |
| Fitting | `fit.py`, `physics.py` | Per-frame (u,v,H) with (u,v) the rim-centre angular position. GPU coarse grid search, then Adam refinement. Closed-form albedos alternated with nuisance updates. Robust per-zone χ² (`c·log(1+χ²/c)`, c = 30). Presence by likelihood ratio against an empty model. Profile-curvature σ_H. |
| Simulation | `synth.py` | Domain-randomised nuisance; measured noise model; pedestal; synthetic hand clutter; CRB via autograd Fisher information. |
| ML | `ml/` | CoordConv CNN on [hist, hist − background]. Heads: H, log σ, presence. 60 k synthetic samples per fold with fresh noise per minibatch. Optuna (10 trials, `experiments/20261208_ml_loro/optuna.db`) with a **label-free** objective: synthetic validation MAE + real static jitter. |
| Temporal | `tracking.py` | Settled 0.5 s median gated on stillness (centroid span < 5 mm) and IQR < 3 mm. 1-D Kalman filter with 4σ innovation gating. |
| Evaluation | `evaluate.py` | LORO by recording. Bias, MAE, RMSE, median and P95 \|e\|, within-recording std, abstain rate, empty-tray false-positive rate. Recording-level bootstrap CIs. |

**Forward model details**
- Hybrid scene: the measured empty-scene histogram is scaled by each zone's unoccluded fraction.
- Ray-traced cup: tapered cone with rim lip, inner and outer walls, and recessed floor.
- Four albedo-linear components: rim/outer wall, inner wall, floor, and a "cavity" term for multi-bounce light with an offset-exponential delay.
- A glare halo spreads part of the cup signal across zones.
- **Soft (sigmoid) ray classification** makes the model differentiable. Hard classification produced loss discontinuities and wrong-sign gradients.

**LORO protocol details**
- Physics nuisance parameters and the ML simulator reference are self-calibrated on the *static* recordings not held out.
- For a held-out empty-tray recording, the IRF and background come from the other empty-tray recording.

**Two physics modes**
- *selfcal*: heights are free during nuisance calibration; labels are never used.
- *anchored*: training heights are fixed at 99 mm. This is a one-point calibration and is reported separately.

## 4. Sensitivity and robustness (simulation, Phase 5)

The single-height limitation means only simulation can show height *tracking*. Sources: `experiments/20261208_sensitivity/` and `experiments/20261208_ml_sensitivity/`; figure [figures/sens_sweep.png](figures/sens_sweep.png).

| Scenario (H = 40…180 mm, 12 positions × 2) | Estimator | Slope | Bias (mm) | MAE (mm) | RMSE (mm) |
|---|---|---|---|---|---|
| True nuisance | Physics fit | 1.000 | −0.2 | 0.25 | 0.31 |
| Jittered nuisance (model mismatch) | Physics fit | 1.058 | +5.1 | 5.7 | 11.5* |
| Jittered nuisance | CNN (sim-trained) | 1.01 | −0.2 | 1.3 | 1.8 |
| Jittered nuisance + hand clutter | CNN | 1.01 | −0.5 | 1.6 | 2.3 |
| True nuisance | B2 leading edge | 1.16 | −9.5 | 16.1 | 20.4 |
| Jittered nuisance | B3 energy | ≈15 | — | — | — (explodes above about 110 mm) |

\* This RMSE is dominated by H = 180 mm, where the mismatched physics fit sometimes fails (200 ± 23 mm).

**What limits accuracy**
- The Cramér-Rao bound from sensor noise alone is **0.03–0.2 mm per frame**. Accuracy is limited by model mismatch, not noise.
- Under mismatch, the physics bias at 99 mm is +5 to +10 mm and nearly independent of cup position ([figures/sens_position.png](figures/sens_position.png)). This matches the real self-calibrated bias.
- The CNN is robust to the same mismatch because it was trained over the jittered nuisance distribution. It marginalises nuisance, whereas the physics fit uses point estimates.

## 5. Interpretation and limitations

- **Single height (99 mm).** Real-data errors measure bias and precision at one point only.
  - B0 (constant 99) is "perfect" on cup frames but detects a cup in 100 % of empty frames.
  - Height sensitivity comes only from simulation. The CNN's real-data accuracy at 99 mm agrees with its simulated accuracy across heights, but that agreement is not proof of tracking.
- **Physics self-calibration bias (+5.5 mm).** The most likely cause is amplitude-dependent timing:
  - SPAD pile-up or range walk on the white cup (about 10× the tray amplitude), not captured by an IRF measured on the black tray.
  - Supporting evidence: the cavity delay parameter pins at 0, and real leading edges are earlier than the model's.
  - A global "bright-return time shift" would be degenerate with H in label-free mode, so it was *not* added. The label-anchored mode effectively absorbs it.
  - **Test:** record a white card at 3–4 known heights (§6).
- **Physics nuisance parameters at their bounds.**
  - The halo width pins at its upper bound (glare is effectively uniform over the FoV), and the inner-wall direct albedo goes to 0, with multi-bounce cavity light taking over.
  - The taper fit (0.06–0.07) is below a typical paper cup's (~0.15).
  - A measured bottom diameter would remove that degree of freedom.
- **Why the CNN still matches its synthetic accuracy despite the physics model's real-data bias.** The CNN was trained under nuisance randomisation and reads the whole spatial/temporal pattern rather than a point-estimated model. It cannot be ruled out that it is partly compensating for the same timing systematic by chance. Multi-height real data will tell.
- **Motion recordings include a hand.** This is realistic for placement, but a cup moved without a hand was not recorded.
- **Generalisation is not studied.** Out of scope: other cups or materials (glass excluded by design), fixtures, temperatures (44–45 °C only) and ambient light.

## 6. Recommendations

### Data collection (highest value first)

1. **Multi-height ladder (same paper cup).**
   - Use spacers of known thickness (e.g. 0, 10, 20, 40, 60 mm) and cut-down cups (e.g. 40, 60, 80 mm).
   - That gives ≥ 6 heights, each at 3–4 positions, 5 s static, plus one motion run per height. Tape-measure each rim-to-tray height.
   - This turns every result here into a real calibration curve with a measured slope dĥ/dH and Bland-Altman analysis.
2. **IRF amplitude dependence.**
   - A flat white card and a flat black card at 3–4 known heights (e.g. 150, 180, 220 mm), 5 s each.
   - This directly tests the pile-up / range-walk hypothesis behind the +5.5 mm label-free bias. If confirmed, add an amplitude-dependent onset correction to the calibration.
3. **Empty scene with a hand.** A hand reaching in without a cup, and a cup moved without a hand. These separate the hand confounder and test presence detection (a hand alone exceeds the excess-signal threshold).
4. **Cup geometry.** Measure the bottom diameter and floor recess of the paper cup to constrain the taper and floor nuisances.
5. **More empty-tray recordings** (at least 5, spread over time and temperature) for a better background and false-positive statistics.

### Sensor configuration

- Keep `start_bin = −3` for cups up to about 180 mm.
  - The rim onset is at bin ≈ 0.38 + (252 − H)/37.5, which is 4.4 at 99 mm.
  - The estimators take the per-zone pedestal from bins 0–1, so they need an onset of at least 2, i.e. H ≲ 185 mm.
  - For taller vessels, use a more negative `start_bin` (or more standoff) and take the pedestal from the ambient field instead.
- **2 targets per zone with "closest" ordering** would expose the rim/lip return in standard ranging. This would greatly help B1-type estimators and add an independent check.
- Synchronise publisher and receiver clocks (noted in the earlier report) before collecting labelled fill or placement events.

### Estimator to carry forward

- **Primary:** the sim-to-real CNN. It is the most accurate here (≤ 1.6 mm MAE), robust to the hand, label-free, and fast.
  - Keep the physics forward model as the simulator and as an interpretable cross-check.
  - Flag frames where the two disagree by more than about 8 mm.
- **Output policy:** report the per-frame estimate with σ_H, plus the settled estimate (0.5 s window gated on stillness and spread). Report "no cup" when presence fails. Every estimator had 0 % false detections on the empty tray.
- Once multi-height data exist, refit the IRF with amplitude dependence. Then re-run the self-calibrated physics fit and the CNN, with a light nuisance fine-tune under LORO.

## 7. Reproduction

```bash
PY=/home/tony/venv/py312/bin/python
$PY scripts/00_qa.py              # QA report, zone masks
$PY scripts/01_eda.py             # calibration -> models/sensor_calib.npz, EDA figures
$PY scripts/03_baselines.py       # B0-B3 LORO
$PY scripts/04_physics_loro.py    # physics selfcal + anchored LORO        (~20 min GPU)
$PY scripts/05_sensitivity.py     # synthetic sweep + CRB                  (~10 min GPU)
$PY scripts/06_ml_sim2real.py     # Optuna + CNN LORO folds                (~20 min GPU)
$PY scripts/06b_ml_sensitivity.py # CNN synthetic sweep
$PY scripts/07_evaluate.py        # temporal estimators, metrics, figures
$PY -m pytest tests
```

All RNGs are seeded. Each experiment folder stores its config and provenance (input SHA-256 and code version).
