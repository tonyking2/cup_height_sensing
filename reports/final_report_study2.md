# Study 2: one height estimator for the paper cup **and** the clear glass mug

All results come from scripts `10_`–`15_` in `scripts/`, with outputs under `experiments/20261208_*`. Figures are in `figures/`. Study 1 is in [final_report.md](final_report.md).

> **Companion guide:** [algorithm_guide_study2.md](algorithm_guide_study2.md) explains the recommended algorithm in depth. Its later analysis corrects two statements made here:
> - **Tall-vessel low bias (§1, §5):** it comes from leading-edge blending of rim and inner-wall light, not from the zone-centre angle approximation (guide §5.11).
> - **Nested selection (§3):** the default was chosen in 15 of 18 folds, not 14 (`selection.json`).

## 1. Headline

**The Study 1 methods fail on clear glass.** The new **First-Significant-Return (FSB)** estimator, a label-free and material-agnostic physics method, works for both materials. It is used with:
- a new presence detector;
- a 1 s rolling upper-quantile ("upper_q_1s") output.

Main results (leave-one-recording-out, LORO). Paper is 99 mm and glass 103 mm; 4 static and 4 motion recordings per material; ~77 frames each. Every motion recording includes the operator's hand.

| Estimator (output) | Labels used | Paper static | Paper motion | Glass static | Glass motion | Empty-tray false positives |
|---|---|---|---|---|---|---|
| **FSB, upper_q_1s** (recommended) | none | +1.3 / **1.3** | +0.6 / **0.9** | +3.0 / **3.1** | 0.0 / **1.4** | **0 %** |
| FSB, settled (0.5 s, gated) | none | +0.3 / 0.7 (abstain 11 %) | −0.7 / 0.9 (23 %) | +3.0 / 3.1 (21 %) | −0.6 / 1.0 (55 %) | 0 % |
| FSB, per frame | none | +1.0 / 1.5 | −0.2 / 2.0 | +2.0 / 3.2 | −3.9 / 5.1 (P95 20) | 0 % |
| FSB + rim-circle hybrid, upper_q_1s *(exploratory)* | none | 1.2 | 0.7 | **1.2** | 2.5 | 0 % |
| CNN v2: paper + glass + empty sim-trained, upper_q_1s | none | 1.3 | 0.8 | **+20.8** | **+37.5** | 0 % |
| Study 1 CNN (paper sim only), upper_q_1s | none | 0.6 | 0.8 | −32 | −28 | 0 %* |
| Study 1 physics fit (anchored on paper) | paper | 1.7 | 2.1 | abstains (no presence) | −62 | 0 % |
| B2 leading edge / B1 standard ranging | none | 18 / 21 | 8 / 32 | abstain | 30 / 50 | 0 % |
| B0 constant 101 mm | — | 2.0 | 2.0 | 2.0 | 2.0 | **100 %** |

Cells are bias / MAE in mm. A single number is the MAE.

*The Study 1 CNN does report a cup on glass frames, but its heights are wrong.

Bootstrap CIs over recordings, RMSE, P95, the 0.5 s settled-output numbers and all other estimators are in [metrics_table_study2.md](metrics_table_study2.md). Traces are in [figures/eval2_traces.png](figures/eval2_traces.png).

**Per-recording FSB medians (mm):**

| Recording | Static | Motion |
|---|---|---|
| Paper | 98.5–101.4 | 97.9–98.6 |
| Glass | 102.0–107.3 | 100.2–102.3 |

**Main conclusions**

1. **Clear glass carries its height in specular rim glints, not in a dense rim ring.**
   - A rounded rim lip seen by a co-located emitter and receiver reflects back only where its surface normal points at the sensor. That happens at the two rim points on the line through the sensor nadir and the cup axis.
   - So a static glass mug shows 1–3 "glint" zones, mostly in rows 0 and 5. Every other zone sees through the glass to the tray.
   - The strongest glint, fitted with the calibrated IRF, gives the rim height directly: 98.8–104.0 mm for a true 103 mm.
2. **FSB is material-agnostic.** In each zone, the CNH bins that are empty in the empty scene can only contain light from surfaces above the tray.
   - A two-pulse fit (early surface + tray-depth light + scaled empty-scene template) gives the earliest surface per zone.
   - The vessel's rim is its highest surface, so FSB takes the **highest cluster** of agreeing zones and reports their median.
   - On paper the cluster has many rim zones; on glass it is usually one glint.
3. **Missed glints only ever read low.** A glint may be hidden in a frame (hand, motion, noise); the estimate then falls to a lower surface, never a higher one.
   - A 1 s rolling 75th percentile removes these drop-outs. Glass-motion MAE falls from 5.1 to 1.4 mm.
   - The 0.5 s "settled" output is slightly more accurate but abstains more.
4. **Clear glass is nearly invisible to the old presence rule.** It returns only about 10 % of the paper cup's excess signal, so the Study 1 signal threshold missed every static glass frame.
   - The new residual-vs-empty χ² detector separates all three classes with a wide margin.
   - Changed zones per frame: empty 0, glass ≥ 22, paper ≥ 34. Thresholds: 3 zones at χ² > 8.
5. **Sim-to-real learning does not transfer to glass with the current simulator.**
   - A CNN trained on paper + phenomenological glass + empty synthetic data is excellent on paper (0.8–1.3 mm) and on *synthetic* glass (3.3 mm MAE, slope 1.01).
   - On *real* glass it reads 20–37 mm high.
   - The analysis-by-synthesis glass fit is not identifiable either (§4).
   - The simple physics-informed estimator generalises; the learned and full-model ones need real glass training data.
6. **Same caveat as Study 1:** each material has a single true height.
   - Height *tracking* is shown only in simulation. FSB is unbiased at 60–100 mm, but reads **low by 2–8 mm for vessels ≥ 120 mm** (§5).
   - The 4 mm label difference between the two vessels is not a sensitivity test, because it is confounded with material.

## 2. What the glass data look like

From `10_glass_eda.py`; see [glass_eda_summary.md](glass_eda_summary.md) and the figures [glass_eda_maps.png](figures/glass_eda_maps.png) and [glass_eda_histograms.png](figures/glass_eda_histograms.png).

- **Data quality:** QA is clean (0 gaps, 100 % valid status, 44–45 °C).
- **Standard ranging inside the footprint reads 265–290 mm**, deeper than the tray. This is through-glass and multi-bounce tray light.
  - This matches ST's own CNH deck, where standard data give "totally wrong" glass-cup heights.
- **Rim-height returns** appear in only 1–3 zones per frame.
  - The strongest is in row 5 in all four static recordings, and weaker ones are in row 0. These are the near and far sides of the rim along the meridian through nadir.
  - Row-0 glints are mixed with the wall/edge return already present in the empty scene. With a plain two-pulse model they read 15–25 mm low; the empty-scene template in the fit removes most of this.
- **Tray depth and beyond:**
  - The return is 1.2–3× brighter across the footprint: glass reflections and refocused tray light.
  - It is 2–4× brighter near nadir: specular reflection from the flat base.
  - It is 3–9× brighter in row 5, which is dark when the tray is empty.
- **Row 0:** the glass occludes the row-0 wall structure (early bins drop below the empty scene).
- **Hand:** the glass motion recordings contain the operator's hand (rows 5–7, 200–245 mm). Its early returns sit at "heights" of 30–60 mm, below the rim, so the highest-surface rule ignores them.

## 3. Methods

| Method | Module | Labels | Notes |
|---|---|---|---|
| Presence (E) | `presence.py` | none | Per-zone reduced χ² of the CNH against the empty scene (noise model + empty-scene variance + 5 % systematic). Occupied if ≥ 3 zones have χ² > 8; zones that look past the tray are excluded. |
| **FSB (A)** | `fsb.py` | none | Pre-tray bins come from the empty scene (< 2 % of its peak). See the list below. |
| Temporal | `tracking.upper_quantile_track`, `settled_estimate` | none | **upper_q_1s:** 75th percentile of present-frame heights over a trailing 1 s; needs ≥ 50 % present. **Settled:** 0.5 s median gated on IQR < 3 mm. |
| Rim-circle fit (C) | `rimring.py` | none | See the list below. |
| FSB/rim-circle hybrid | `rimring.support_hybrid` | none | Sparse support (< 3 zones) → rim-circle; dense → FSB. **Designed after seeing LORO results** (exploratory). |
| Footprint / angular size (B) | — | — | Assessed analytically, not built (see below). |
| Glass forward model (D) | `glass_model.py` | — | See the list below. |
| Glass synthesis + CNN v2 | `synth.render_glass`, `scripts/13_ml_v2.py` | none | See the list below. |

**FSB (A) details**
- **Gate:** zones are fitted only if their positive pre-tray residual exceeds max(1.5, 3 × the largest empty-frame residual). Thresholds come from the held-out-appropriate empty recordings.
- **Fit:** batched GPU LBFGS of `a1·P(s1) + a2·P(s2) + g·T_empty + c`. Validated detections need a1 ≥ 3, an onset at least 0.6 bins before the zone's tray onset, and 15 ≤ H ≤ 230 mm.
- **Height:** H_z = D − range(s1)·cos θ_zone. The frame estimate is the median of zones within 8 mm of the highest zone.
- **Nested selection:** two robustness settings (8 mm agreement window and the whole-cluster median) were chosen by nested LORO in 14 of 18 folds.

**Rim-circle fit (C) details**
- Precomputed table of the earliest rim onset per zone for 1.17 M hypotheses (cx, cy, rim radius 37–47 mm, H 20–200 mm), including tray tilt.
- Detections are scored with a truncated quadratic. Detections above the hypothesised rim are penalised.

**Footprint / angular-size cue (B)** — not built.
- 1 mm of height changes the rim's angular size by about 0.02 zones, while the footprint edge is uncertain by about ±0.2 zones. That is ±10 mm: useful at most as a plausibility check.

**Glass forward model (D) details**
- Uses Study 1 ray tracing with dielectric components:
  - a Fresnel-like specular lobe on a half-round rim lip;
  - specular reflection from the flat base;
  - tray light through the glass (gain and delay);
  - a cavity tail.
- Unit tests check that the empty scene is reproduced and that glints lie only on the nadir–axis meridian.

**Glass synthesis and CNN v2 details**
- **Synthesis:** smooth components from (D), with analytic meridian glints plus random lower glints (handle, wall). Priors come from label-free statistics of the real glass data (glint amplitudes, tray gains).
- **CNN v2:** the Study 1 architecture and hyperparameters, trained on 40 k paper + 30 k glass + empty synthetic frames with hand clutter. LORO folds over the paper statics.
- **No glass recording or label** is used in training.

**LORO protocol**
- Every recording is held out once.
- An empty-tray recording is evaluated with the background and thresholds taken from the other empty recording.
- Learned or self-calibrated parameters (paper simulator reference, FSB nested settings) use only the training recordings.
- No height offset is fitted anywhere.

## 4. Negative results (worth knowing)

- **Study 1 estimators on glass** (`11_glass_transfer.py`):
  - The CNN reads 46–91 mm (bias −33 mm). Physics fits and baselines either abstain (presence missed) or are 27–94 mm low on motion frames, where the hand triggers presence.
- **Analysis-by-synthesis glass physics fit:**
  - Self-calibration converges to H ≈ 47 mm. Even the label-anchored fit reads 84 mm on a held-out recording.
  - The likelihood is dominated by large tray-depth (through-glass) light, while the height information is a few counts in one or two glint zones.
  - The rim-lip specular lobe runs into its lower bound (0.5°), meaning point-like glints are too narrow for the ray sampling (~1.3 mm).
- **Rim-circle fit (C):** forcing all detections onto a circle helps on static glass (1.0–1.2 mm) but loses elsewhere.
  - **Paper:** reads 3–5 mm low, because blended rim/inner-wall leading edges sit later than the earliest rim point.
  - **Glass motion:** lower-surface hand returns pull it down.
  - **Tall glass vessels (simulation):** reads 5–15 mm low.
  - The support-switched hybrid inherits the tall-vessel failure, so it is **not** recommended.
- **CNN v2 (mixed-material sim-to-real):** synthetic glass MAE is 3.3 mm, but real glass is +20 to +37 mm.
  - The simulator reproduces the overall glass brightness, not the cues the network learns.
  - A learned glass model needs real glass training data (multiple heights) or a much better optical model.
- **Amplitude-dependent timing correction (range walk):** it did not reduce the paper bias.
  - Because FSB takes the *highest* cluster, correcting bright zones mostly promotes dimmer ones.
  - The small paper/glass offsets are geometric (zone-angle) rather than a timing walk.

## 5. Sensitivity (simulation, `14_sensitivity_study2.py`)

Setup: 8 heights × 10 random positions × 2 materials, half with hand clutter. Each geometry gets 15 noise realisations (a 1 s window).

Median error (estimate − truth) of the 1 s upper-quantile, mm:

| H (mm) | FSB, glass | FSB, paper | CNN v2, glass | CNN v2, paper |
|---|---|---|---|---|
| 40 | −0.4 | +3.7 | −4.1 | −0.8 |
| 60 | +1.2 | +1.6 | +0.8 | −0.9 |
| 80 | 0.0 | +0.7 | +4.1 | 0.0 |
| 100 | +1.6 | +0.4 | +1.2 | +0.1 |
| 120 | −2.3 | −2.4 | +1.8 | −0.1 |
| 140 | −2.0 | −3.3 | +0.5 | −0.9 |
| 160 | −4.3 | −3.2 | +0.4 | −0.6 |
| 180 | −7.6 | −6.9 | +1.7 | +0.7 |

- **FSB slope 0.84–0.94.** It is unbiased near the real 99–103 mm vessels and reads low for tall vessels.
  - Tall rims lie at large off-axis angles, where the zone-centre angle approximation underestimates the slant correction.
  - In 5 % of static synthetic glass geometries no glint was drawn at all, which leads to an abstention or a low reading. All four real static glass placements had a glint.
- **CNN v2 slope 1.01–1.03 in simulation.** It does not transfer to real glass (§4).
- **Abstention at 40 mm (glass):** FSB found a rim surface in only 79 % of frames at H = 40 mm. The rim onset is then only about 1 bin before the tray, so the two pulses are hard to separate.

## 6. Recommendation

**Use FSB with the 1 s upper-quantile output and the χ² presence detector as the material-agnostic estimator.**
- Expected accuracy for 99–103 mm vessels: about 1–3 mm MAE on paper and glass, with or without a hand, and 0 % false detections on the empty tray.
- Report "height uncertain" when:
  - fewer than half the frames in the window have a rim-height surface; or
  - the window is not yet full; or
  - the cup is present (χ²) but no rim-height surface is found. This can happen for glass placements without a glint.
- For **opaque** vessels, the Study 1 sim-trained CNN (paper-only, 0.6–0.8 mm) or CNN v2 remains marginally more accurate. Neither may be used on unknown materials, because both fail on glass.
  - A combined system could run the CNN only when FSB support is dense (≥ 3 zones, i.e. an opaque rim ring), and cross-check the two.
  - This is untested here because of the single label per material.

## 7. Limitations

- **One true height per material (99 and 103 mm).** Height tracking is simulation-only, and FSB's simulated slope is 0.84–0.94 (tall vessels read low).
- **Four static glass placements.** All happened to show a meridian glint.
  - Static placements without a glint will make FSB abstain or read a lower surface. Their frequency is unknown.
- **Glass glint location depends on the cup–nadir geometry.** A cup centred exactly under the sensor would show a full glint ring (better). A cup at the edge of the FoV may put both glints outside it.
- **The handle** was not separable from the rim in the data. Its top could create a glint slightly below the rim, which the highest-surface rule ignores. A handle above the rim would bias FSB high.
- **Out of scope:** liquid in the vessel, other glass shapes and thicknesses, coloured or frosted glass, ambient light, and other temperatures (44–45 °C only).

## 8. Data and configuration recommendations

1. **Multi-height glass and paper captures** (highest value): same vessels on spacers of known thickness (0, 10, 20, 40, 60 mm), several positions each, including centred under the sensor and near the FoV edge.
   - This measures the real slope and the tall-vessel bias, and enables a geometric (or learned) correction.
2. **Glass placement and handle survey:** rotate the mug in 45° steps at 3 positions, 5 s static each. This measures how often a glint is present and whether the handle top glints.
3. **More glass vessels:** different rim profiles (rounded vs flat), wall thickness and heights. These test the specular-meridian model and train a learned model on *real* glass.
4. **Sensor settings** (not changeable in this study, recommended for later):
   - Keep the CNH at 8×8 / 18 bins with `start_bin = −3`; the glint onset sits well inside the window.
   - Longer integration or frame summing raises glint SNR.
   - Multiple targets per zone do not help: the 600 mm minimum separation merges rim and tray.
5. **Hand-only and no-hand motion captures,** to separate hand effects from cup motion (as in Study 1).

## 9. Reproduction

```bash
PY=/home/tony/venv/py312/bin/python
$PY scripts/01_eda.py                 # calibration (Study 1)
$PY scripts/10_glass_eda.py           # glass characterisation
$PY scripts/11_glass_transfer.py      # Study 1 estimators on glass
$PY scripts/12_fsb_loro.py            # FSB (default + nested), rim-circle, presence: LORO
$PY scripts/13_ml_v2.py               # mixed-material sim-to-real CNN (≈ 25 min GPU)
$PY scripts/14_sensitivity_study2.py  # synthetic sweep, both materials
$PY scripts/15_evaluate_study2.py     # metrics, temporal outputs, figures
$PY -m pytest tests
```
