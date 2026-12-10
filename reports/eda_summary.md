# Phase 2 — sensor characterisation summary

Calibration source: empty-tray recordings ['base_black_00', 'base_black_01']; noise model also uses static paper recordings
(variance only, no labels). Saved to `models/sensor_calib.npz`.

## Impulse response (IRF)
Box of width **7.11 bins** convolved with a kernel (narrow Gaussian weight
0.38, sigma 0.24 bins; EMG tail sigma 0.51,
tau 1.07 bins). Joint fit over 32 clean tray zones: RMS residual
**0.67 % of peak**. See `figures/eda_irf_fit.png`.

## Range calibration (bin -> mm)
* CNH timing is **radial (slant) range**: onset residual RMS 0.069 bins for a radial
  flat-tray model vs 0.229 bins if onsets were constant (perpendicular).
  Standard-ranging `distance_mm` is perpendicular-like (flat across the tray).
* `onset = k0 + range/37.5348`, k0 = 0.379 bins, anchored to a tray depth of
  252.5 mm (standard ranging, centre zones). Fitted tray/sensor tilt: gx=0.009,
  gy=-0.070 (slope, mm/mm).
* Residual per-zone timing offsets of about ±0.1 bin (±4 mm) are stored as a correction map.
* Tray onset is at bin 7.11; a rim at 151 mm would start at bin
  **4.40**. The leading edge of the rim/inner-wall return is therefore *inside* the
  18-bin CNH window. The CONFIG `min_distance_mm=187` does not mark where leading edges become invisible.

## Noise
Frame-to-frame variance ≈ 0.086·m + 3.54e-04·m² + 0.0030 (m = mean bin value). This is about 3 % at
tray level, and the empty early bins are nearly noise-free. `figures/eda_noise_model.png`.

## Cup localisation
Excess `signal_per_spad` over the empty scene gives a stable centroid. Static recordings jitter by
< 0.5 mm, and the motion recordings sweep about 60–105 mm in x. `figures/eda_cup_tracks.png`.

## Mixed pixels
Single-pulse fits on cup zones leave residuals of 5–11 % (vs 0.7 % on the tray). Apparent depths at the cup
edge are 170–200 mm and never reach the rim (~151 mm), and interior zones read 250–270 mm (floor plus multipath
tail). A multi-surface forward model is required. `figures/eda_single_pulse_depth.png`.
