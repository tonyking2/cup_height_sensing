# Study 2: Cup height for paper cup **and** clear glass mug (VL53L8CH CNH)

> **Status:** all phases are executed. Results are in [../reports/final_report_study2.md](../reports/final_report_study2.md).
>
> Deviations from the plan:
> - **Method B (footprint/angular size)** was assessed analytically and not built. It has ~±10 mm sensitivity.
> - **Method C (rim-ring)** was implemented as a geometric rim-circle fit on the first-surface detections, not a full-histogram profile likelihood. It was a negative result, except on static glass.
> - **The glass physics fit (D)** was not identifiable, so the CNN v2 glass data use analytic glints instead.
> - **CNN v2** is single-frame (no temporal stack) and reuses the Study 1 Optuna hyperparameters. It fails on real glass (sim-to-real gap).

## 1. Goal and scope
Estimate vessel height for both the paper cup (99 mm, OD 90 / ID 87, tapered) and the clear glass mug.

Glass mug (from `cup_dimensions.txt` and the user):
- height 103 mm, opening OD 82 / ID 78;
- handle, tapered walls, ~7 mm base, ~2.5 mm wall.

Phase 1 algorithms are applied first to glass. Where they fail, new algorithms and models are developed that work on **both** materials.

**User decisions:**
- Existing recordings only (a capture protocol goes in as a recommendation).
- Sensor settings cannot change.
- Glass labels may be used under leave-one-recording-out (LORO); label-free and label-anchored variants are both reported.
- Abstaining ("height uncertain") is acceptable if reported.
- No material/class output is required (internal use is allowed).

## 2. What we already know about glass (read-only preview, this session)
- **Weak signal:**
  - Static glass adds only 11k–17k total excess `signal_per_spad` vs 140k for paper.
  - The Phase 1 presence threshold (20k) detects **0 %** of static glass frames.
- **Standard ranging reads deeper than the tray** inside the footprint (265–288 mm), with 1–2 bright "glint" zones (reflectance 80–111 %).
- **CNH cues:**
  1. **Very sparse early (rim-height) returns.**
     - Strong only in 1–2 zones (row 5, onset ≈ bin 4, matching a 103 mm rim at 4.35). Probably the handle top or a rim-edge glint.
     - Everywhere else they sit at or near the noise floor (z < 3, vs z 10–35 for paper rim zones).
  2. **Strong change at tray depth and later:** returns are 1.5–4× brighter across the footprint (thick base/wall reflections, through-glass paths).
  3. **Row-0 early signal falls below the empty tray:** the glass occludes or refracts the light reaching the wall/edge structure seen in the empty scene. This is a geometric cue.
- **Phase 1 models on glass (preview):**
  - CNN: 46–91 mm.
  - B2 leading edge: −4 to 124 mm.
  - B1 standard ranging: −7 to 82 mm.
  - They are not reliable, so new methods are required.
- **Motion recordings:** the glass motion recordings also contain the hand (rows 5–7, 210–240 mm). Hand returns dominate the "early" zones there.
- **Two heights only:** paper 99 mm and glass 103 mm, which differ in material. Height *tracking* still can only be shown in simulation. A 4 mm difference across materials is not a slope test.

## 3. Domain knowledge (ST docs + literature)
**From the ST documents:**
- **ST AI-enabler deck (docs/):** glass coffee-cup height via CNH **"First Significant Bin" (FSB)** in 4×4 mode: 72 mm for a 79 mm cup.
  - Standard ranging gives nonsense on glass.
  - "Few [photons] reflect on the edge".
  - ST's STSW-IMG051 claims cup height for any material (no accuracy published).
- **UM3183 / VL53LMZ manual:**
  - Status 9 ("large pulse, merged target") and 12 (sharpener blur) flag merged glass/tray returns.
  - Multi-target minimum separation is 600 mm, so on-chip targets cannot separate rim and tray. CNH is the only route.
  - Sharpener only affects standard ranging, not CNH.
  - Zone aggregation (summing) raises SNR; that can be done in software on the decoded CNH.

**Glass physics at 940 nm (n ≈ 1.51, group index ≈ 1.52):**
- About 4 % Fresnel reflection per surface near normal incidence, rising strongly at grazing angles; about 92 % transmission per pass.
- Specular returns only where the surface normal points back to the sensor. That means a thin ring of points on the rounded rim lip, the flat base near nadir, and parts of the handle.
- The through-glass delay is (n_g − 1)·t ≈ 0.52·t: about 4 mm for the 7 mm base, which is small.

**Literature** (Tanaka CVPR16 ToF refraction; ClearGrasp/TransCG; LiDAR glass-detection; mixed single-photon returns, Wen 2026):
- Transparent objects appear as distorted versions of the background plus sparse specular glints.
- Model-based fitting needs explicit uncertainty, because a weak near return and a distorted background can mimic each other.

## 4. Approach
Height cues that work for both materials, ordered by expected reliability for glass:
- **A. Rim/handle leading edge (FSB).**
  - Earliest significant return over the empty-scene residual, with sub-bin timing from the calibrated IRF.
  - Accumulated over space (software zone aggregation) and over time (settled window, since glints come and go).
  - Range → perpendicular depth via the zone angle; then H = D − d_rim.
- **B. Footprint / angular-size cue (both materials).**
  - The rim (radius r known) at depth D − H subtends tan θ = r/(D − H), versus r_base/D for the base.
  - The extent of zones whose histograms differ from the empty scene (amplitude change, delay, occlusion of the row-0 structure) constrains H via a partial-coverage model.
  - Sensitivity ≈ 5 mm per 0.1 zone of edge position, so it is a weak but always-present cue that complements A.
- **C. Semi-parametric "rim-ring" likelihood (new primary physics method, material-agnostic).**
  - For a hypothesis (u, v, H), geometry gives each zone's rim range and rim/handle coverage.
  - Per zone the model is:
    `h = g_z·bg_z(shifted δ_z) + a_z·pulse(onset_rim,z) + c_z·late-tail template + pedestal`.
    Amplitudes a_z ≥ 0 come with a sparsity (L1) prior. Tray gain g_z and small delay δ_z absorb transmission/attenuation through glass.
  - All amplitudes are solved in closed form (non-negative least squares, NNLS) for each (u, v, H). H is obtained by profile likelihood over a grid.
  - The only geometric link across zones is the shared rim depth and position, so no Fresnel/BRDF modelling is required to *fit*.
  - Works for paper (large a_z everywhere on the ring) and glass (few a_z).
  - Robust per-zone χ² and hand masking are reused from Phase 1.
  - Uncertainty comes from the profile-likelihood width plus the number of supporting zones/frames. Abstain when support is insufficient.
- **D. Dielectric forward model + sim-to-real ML (comparison arm).**
  - Extend the ray-traced renderer with glass:
    - Fresnel-weighted specular rim lip (torus), with a rough-specular lobe width and a small diffuse "dirt" fraction;
    - base top/bottom specular reflection near nadir;
    - tray returns transmitted through base and walls (attenuation, delay (n_g − 1)·t, small lateral shift);
    - wall reflections redirected to the tray as a delayed tail;
    - the handle as a torus segment.
  - Calibrate glass nuisance parameters on glass static recordings (label-free and LORO-anchored).
  - Train a CNN on mixed paper + glass + empty synthetic data, with hand clutter and random handle orientation.
  - Input: a short temporal stack (e.g., 8 frames) so intermittent glints are integrated.
- **E. Presence detection redesign.**
  - Replace the signal-excess threshold with a noise-normalised residual-vs-empty statistic, χ² over all bins and zones.
  - Empty-tray residuals are about 0 in early bins, so glass should separate. Verify with LORO on the 2 empty-tray recordings and report the margin.

## 5. Phases
1. **g-setup:** project updates.
   - Mark glass in scope in `data/manifest.csv` (label 103, group per recording).
   - Add mug geometry to `CupSpec` presets (paper/glass) and update `AGENTS.md` (scope, glass findings, hand in glass motion files).
   - Decode/cache glass recordings.
2. **g-eda:** glass characterisation.
   - QA, maps, per-zone CNH residual vs empty, and early-return statistics (support zones per frame, persistence over time, onset bins).
   - Locate the handle and glints relative to the cup centre, and look at tray-return gain/delay maps and the row-0 occlusion signature.
   - Hand masking for motion files (near returns in zones that are far when empty).
   - Writes figures `reports/figures/glass_eda_*` and `reports/glass_eda_summary.md`.
3. **g-transfer:** formal Phase 1 transfer test.
   - Run B0–B3, physics selfcal/anchored (paper nuisance) and the CNN on all glass recordings, with the existing LORO metrics.
   - Writes `experiments/<date>_glass_transfer/`. This documents the failure modes.
4. **g-presence:** new presence detector (E) for paper, glass and empty, with margins.
5. **g-fsb:** cue A as a label-free estimator, in variants:
   - per zone, 2×2 / 4×4 software aggregation;
   - temporal max / median accumulation;
   - IRF-based threshold-to-onset bias correction.
   Applied to paper and glass.
6. **g-footprint:** cue B estimator (partial-coverage silhouette fit), label-free.
7. **g-rimring:** method C (primary).
   - Implementation on GPU, profile likelihood over (u, v, H), multi-frame joint fit for settled windows, and uncertainty with abstention.
   - Unit tests on synthetic data (sparse glints, no glints, paper-like dense ring, hand clutter).
8. **g-dielectric-model:** extend the forward model with glass (D).
   - Sanity tests: empty scene unchanged; glints appear only near specular geometry.
   - Calibrate glass nuisances on glass statics (LORO).
9. **g-sens:** synthetic sensitivity for both materials (H 40–180 mm).
   - Covers glint probability, handle orientation, position, base/wall thickness and hand clutter.
   - Report slope, bias, MAE, abstain rate, and the Cramér-Rao bound (CRB) where defined, for methods A–D.
10. **g-ml:** sim-to-real CNN v2 (mixed materials, temporal stack, hand clutter).
    - Optuna with a label-free objective (synthetic val + real jitter), LORO folds over paper and glass statics.
11. **g-temporal:** settled/Kalman estimators adapted for intermittent support.
    - Accumulate evidence while the cup is still; abstain until enough support.
12. **g-eval:** LORO over all 18 recordings.
    - Report per material (paper, glass) × (static, motion), and label-free vs anchored.
    - Metrics: bias, MAE, RMSE, P95, within-recording std, abstain rate, empty-tray false positives, bootstrap CIs.
    - Check that paper performance is not degraded vs Study 1.
13. **g-report:** `reports/final_report_study2.md`.
    - Covers the method comparison, glass physics explanation, limitations and the recommended estimator.
    - Recommended data and sensor changes: glass at several heights and positions, handle orientations, a fixed sensor config that would help but was ruled out now.
    - Update `AGENTS.md`.

## 6. Validation rules (carried over and extended)
- **LORO by recording**, never frame splits. Empty-tray recordings are held out with background from the other empty-tray recording.
- **Motion recordings contain the hand:** never use them for calibration; they serve as robustness tests.
- **Label use is explicit:**
  - Label-free methods (A, B, C-selfcal, D-selfcal) and LORO-anchored methods are reported separately.
  - Tuning (Optuna) adjusts only nuisance/robustness parameters, with label-free objectives.
- **Constant baseline:** always report B0 (a constant 101 mm = the mean of the two labels). It shows MAE can look good without measuring anything.
- **Material-agnostic requirement:** the final recommended estimator must not use a material label at inference.

## 7. Risks
- **Static glass may simply lack rim information** at some placements (no glint, handle facing away). Mitigation: abstain; use the footprint cue; recommend capture changes.
- **The single row-5 early return may be the handle, not the rim.**
  - The handle-top height is unknown (it may sit below the rim), which would bias FSB low.
  - The rim-ring geometry consistency check and the handle-orientation analysis must resolve this. Otherwise, report the bias.
- **Hand clutter in motion recordings** looks like an early return at 200–245 mm. Use robust χ², masking of zones that are far when empty, and a geometric consistency check.
- **Dielectric rendering is approximate** (specular lobes, fingerprints). It is used for synthetic training only after calibration to real glass histograms; LORO limits optimism.
- **Only 4 static + 4 motion glass recordings at one height:** conclusions about glass accuracy will carry wide CIs.

## 8. Deliverables
- Code:
  - `src/cupheight/` modules `presence.py`, `fsb.py`, `footprint.py`, `rimring.py`, and a dielectric extension in `forward_model.py` / `synth.py`;
  - `ml/` v2;
  - scripts `10_glass_eda.py` … `17_evaluate_study2.py`;
  - tests.
- Experiments under `experiments/<date>_*`, figures in `reports/figures/`, `reports/final_report_study2.md`, and an updated `AGENTS.md`.
