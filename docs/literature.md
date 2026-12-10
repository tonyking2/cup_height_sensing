# Literature summary: cup height from multizone ToF histograms

We found no published method for cup, container or fill height using VL53-class multizone sensors. The
closest work fits parametric scenes to raw low-resolution ToF histograms with a measured impulse
response (IRF): Sifferman, Gupta, Gleicher et al.

## Ranked method families for this project
1. **Parametric forward model plus analysis-by-synthesis.** Fit a parametric scene jointly to all 64 CNH histograms, with a left-truncated window. This is the primary method.
2. **Empty-tray baseline differencing plus leading-edge or residual features.** Uses a physics-based calibration. This is the strong baseline.
3. **Simulation-trained small CNN or MLP** (domain randomized), used as an initializer or comparison. This is the ML arm.
4. **IRF deconvolution** (NNLS / sparse / Richardson-Lucy). Diagnostic only, because the problem is ill-posed with 18 bins and a 10-bin pulse.
5. **Depth-map geometry** (rim / circle fit). Used for localization and as a naive baseline only.

## Key references
| # | Reference | URL | Relevance |
|---|---|---|---|
| 1 | ST UM3183, VL53L7CH/VL53L8CH AI-enabler user manual | https://www.st.com/resource/en/user_manual/um3183-getting-started-with-the-vl53l8ch-time-of-flight-sensor-ai-enabler-stmicroelectronics.pdf | CNH definition, aggregation, sharpener |
| 2 | ST VL53L8CH datasheet DS14310 | https://www.st.com/resource/en/datasheet/vl53l8ch.pdf | 128 raw bins at 37.5 mm, CNH budget |
| 3 | Sifferman et al. 2023, Unlocking the Performance of Proximity Sensors by Utilizing Transient Histograms | https://arxiv.org/abs/2308.13473 | Differentiable transient rendering fitted to raw histograms |
| 4 | Sifferman et al. 2024, Using a Distance Sensor to Detect Deviations in a Planar Surface | https://arxiv.org/abs/2408.03838 | Baseline-plane model on raw histograms |
| 5 | Sifferman et al. 2025, Recovering Parametric Scenes from Very Few ToF Pixels | https://arxiv.org/abs/2509.16132 | Feed-forward init plus differentiable refinement |
| 6 | Mu, Sifferman et al. 2024, Towards 3D Vision with Low-Cost Single-Photon Cameras | https://arxiv.org/abs/2403.17801 | Image-formation model incl. non-idealities |
| 7 | Sifferman et al. 2025, Efficient Detection of Objects Near a Robot Manipulator via Miniature ToF Sensors | https://arxiv.org/abs/2509.16122 | Raw-histogram object detection vs background |
| 8 | Scholes, Mora-Martín et al. 2022, Simulating single-photon detector array sensors | https://arxiv.org/abs/2210.05644 | SPAD-array simulator (synthetic data) |
| 9 | Ruget et al. 2021, Robust super-resolution depth imaging via multi-feature fusion | https://arxiv.org/abs/2011.11444 | Synthetic-to-real CNN on SPAD histograms |
| 10 | Ruget et al. 2022, Pixels2Pose (Sci. Adv.) | https://doi.org/10.1126/sciadv.ade0123 | Low-res histograms to a parametric target |
| 11 | Lindell, O'Toole, Wetzstein 2018, Single-photon 3D imaging with deep sensor fusion | https://www.computationalimaging.org/publications/single-photon-3d-imaging-with-deep-sensor-fusion/ | Background |
| 12 | Rapp & Goyal 2016, A Few Photons Among Many | https://arxiv.org/abs/1609.07407 | Signal/background unmixing |
| 13 | Heide et al. 2018, Sub-picosecond photon-efficient 3D imaging | https://arxiv.org/abs/1806.03381 | IRF-aware sub-bin timing and calibration |
| 14 | Parra et al. 2025, Hardware-aware coding function design for compressive single-photon 3D cameras | https://arxiv.org/abs/2510.12123 | Decoding coarse or compressed histograms |
| 15 | Bhandari et al. 2014, Resolving multipath interference in ToF (Opt. Lett.) | https://doi.org/10.1364/ol.39.001705 | Sparse multi-return (conceptual) |
| 16 | Jiménez et al. 2014, Modeling and correction of multipath interference in ToF cameras | https://doi.org/10.1016/j.imavis.2013.10.008 | Multipath model |
| 17 | Wu et al. 2011, Comparison of signal deconvolution algorithms (LiDAR waveforms) | https://doi.org/10.1109/tgrs.2010.2103080 | Richardson-Lucy etc. |
| 18 | Hernandez-Marin, Wallace, Gibson 2007, Bayesian analysis of lidar signals with multiple returns | https://doi.org/10.1109/tpami.2007.1122 | Multi-return mixture fitting |
| 19 | Roberts et al. 2017, Cross-validation strategies for structured data | https://doi.org/10.1111/ecog.02881 | Grouped CV justification |
| 20 | uwgraphics/mini_tof | https://github.com/uwgraphics/mini_tof | VL53L8CH raw-histogram capture code |
| — | Internal: [VL53L8CH_Cup_Fill_Analysis.pdf](VL53L8CH_Cup_Fill_Analysis.pdf) | — | Prior CNH analysis on this rig. Covers empty-reference normalization, pulse-template fitting, CNH-window limitation and grouped validation. |

## Practical recommendations drawn from the review
- **IRF:** estimate it from empty-tray frames as a per-zone mean histogram.
  - Fit a parametric pulse (exponentially-modified Gaussian ⊗ 37.5 mm bin box) with a sub-bin offset, and check whether it varies by zone.
  - A white card at known heights would test whether the pulse shape depends on amplitude.
- **Rim outside the CNH window:** use a left-truncated forward model, since the 10-bin pulse tail still enters the window.
  - Constrain the rim amplitude by its geometric area fraction per zone.
  - Prefer re-recording with an earlier `start_bin` or more standoff.
- **Multipath inside the cup:** model the interior return as a latent delayed component; do not try to correct it.
  - Whether the delay scales with cup height is an *unverified* hypothesis.
- **Data scarcity:** collect more heights (spacers or cut-down cups). Otherwise use a synthetic sweep from the calibrated forward model, and check that the real 99 mm data falls on the synthetic manifold.
- **Evaluation:** leave-one-recording-out; report bias, MAE, RMSE and per-recording CIs. Report the constant-99 baseline and the empty-tray negative control. Report the calibration slope (and Bland-Altman) once ≥ 3 heights exist.

Caveats: we found no ST application note for cup fill or height. The review was not exhaustive.
