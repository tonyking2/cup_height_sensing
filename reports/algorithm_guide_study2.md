# The First-Significant-Return (FSB) Height Estimator — A Guide

*A textbook-style account of the material-agnostic vessel-height algorithm recommended by Study 2*

| | |
|---|---|
| **Covers** | χ² presence detector → FSB per-frame estimator → 1 s rolling upper quantile, plus the calibration they depend on |
| **Code** | [`src/cupheight/`](../src/cupheight/): `calib.py`, `pulse.py`, `geometry.py`, `presence.py`, `fsb.py`, `tracking.py`, `viewer/pipeline.py` |
| **Results it explains** | [final_report_study2.md](final_report_study2.md), [metrics_table_study2.md](metrics_table_study2.md) |
| **Figures and numbers** | `scripts/16_guide_figures.py` → `figures/guide_*.png`, `experiments/20261209_guide/guide_numbers.json` |
| **Reader** | an engineer who knows direct time-of-flight (dToF) and least squares, but not this project |

> **How to read this guide.**
> - Chapters 1–2 set up the problem and the data.
> - Chapter 3 builds the calibration that every later step relies on.
> - Chapter 4 decides whether a vessel is present. Chapter 5, the core, turns one frame into a height. Chapter 6 turns a stream of frames into a reported number.
> - Chapter 7 walks through three real frames with every intermediate number.
> - Chapters 8–10 cover accuracy, failure modes and the methods that lost.
> - Chapter 11 is a reference for every tunable parameter. The appendices give pseudocode, a code map and a glossary.
>
> Every numeric value quoted here comes from the code or from a script output. Numbers that differ from
> the Study 2 report are flagged.

> **The caveat that applies to every accuracy number in this guide.** Each vessel material was recorded at exactly one true height: the paper cup is 99 mm and the glass mug 103 mm. Real-data accuracy is therefore an *offset* accuracy at about 100 mm. The ability to *track* height (slope, tall and short vessels) is shown **only in simulation**.

---

## Contents

0. [Notation](#0-notation)
1. [The problem and the solution in one page](#1-the-problem-and-the-solution-in-one-page)
2. [The signal and its data structures](#2-the-signal-and-its-data-structures)
3. [Calibration: everything learned from the empty tray](#3-calibration-everything-learned-from-the-empty-tray)
4. [Presence: is anything there?](#4-presence-is-anything-there)
5. [FSB: the First-Significant-Return estimator](#5-fsb-the-first-significant-return-estimator)
6. [From frames to a reported height: gating and the upper quantile](#6-from-frames-to-a-reported-height-gating-and-the-upper-quantile)
7. [Worked examples with real numbers](#7-worked-examples-with-real-numbers)
8. [Evaluation and achieved accuracy](#8-evaluation-and-achieved-accuracy)
9. [Strengths, weaknesses and a failure catalogue](#9-strengths-weaknesses-and-a-failure-catalogue)
10. [Methods that were tried and rejected](#10-methods-that-were-tried-and-rejected)
11. [Parameter reference and tuning guide](#11-parameter-reference-and-tuning-guide)
- [Appendix A — Pseudocode](#appendix-a--pseudocode)
- [Appendix B — Code map](#appendix-b--code-map)
- [Appendix C — Reproduction](#appendix-c--reproduction)
- [Appendix D — Glossary](#appendix-d--glossary)
- [Appendix E — References](#appendix-e--references)

---

## 0. Notation

| Symbol | Meaning | Typical value / unit |
|---|---|---|
| $N, R, C, B$ | frames, zone rows, zone columns, CNH bins | 77, 8, 8, 18 |
| $z=(r,c)$ | a zone, indexed `[row, col]` in native ST order | — |
| $h_{z,k}$ | decoded CNH histogram value of zone $z$, bin $k$ (one frame) | counts (arbitrary, ambient-subtracted) |
| $\Delta$ | range per CNH bin (`bin_width_mm × subsample`) | 37.5348 mm |
| $s$ | **bin coordinate** of a pulse onset (continuous; bin $k$ covers $[k,k+1)$) | bins |
| $k_0$ | calibrated bin coordinate of zero range | 0.379 bins |
| $o_z$ | per-zone onset offset (calibration residual) | ±0.12 bins |
| $r$ | radial (slant) range from the sensor | mm |
| $\theta_z$ | angle of zone $z$'s centre ray from the optical axis | $\cos\theta_z$ = 0.890–0.997 |
| $D$ | perpendicular sensor-to-tray distance (anchor) | 252.5 mm |
| $H$ | vessel height above the tray (the quantity estimated) | mm |
| $H_z$ | height implied by the earliest surface in zone $z$ | mm |
| $P_k(s)$ | unit-amplitude, bin-integrated impulse response with onset $s$ | — |
| $W$ | width of the IRF box (pulse duration) | 7.11 bins ≈ 267 mm |
| $T_z$ | pedestal-free empty-scene histogram of zone $z$ (the *template*) | counts |
| $a_1, s_1$ | amplitude and onset of the **early** pulse | — |
| $a_2, s_2$ | amplitude and onset of the **tray-depth** pulse | — |
| $g, c$ | template gain, constant pedestal | — |
| $E_z$ | positive pre-tray residual energy of zone $z$ | counts |
| $\chi^2_{r,z}$ | reduced χ² of zone $z$ against the empty scene | — |
| $m$ | a mean bin value, as used by the noise model | counts |

Units follow the project convention: millimetres for distances, seconds for time, bins (float) for sub-bin positions.

---

## 1. The problem and the solution in one page

### 1.1 The task

A downward-looking ST **VL53L8CH** multizone dToF sensor sits about 252 mm above the tray of a refrigerator water-dispenser recess. When a drinking vessel is placed in the recess, we want its **height** (rim above the tray). This is useful, for example, to stop filling before overflow. The estimator:

- must work for an **opaque paper cup** and a **clear glass mug**, without being told which;
- must say **"no vessel"** on an empty tray, never a height;
- must tolerate the user's **hand** moving the vessel;
- should be **label-free**: it learns nothing from height labels and uses only an empty-tray reference.

### 1.2 Why it is hard

| Difficulty | Consequence |
|---|---|
| The laser pulse is **~7 bins (≈ 267 mm) long**, while a 100 mm vessel shifts its return by only ~2.7 bins | Returns from the rim, inner wall, floor and tray all overlap in one histogram; peak or centroid positions are useless |
| Each zone covers 16–26 mm at the relevant depths, comparable to the vessel | Almost every zone is a **mixed pixel** |
| ST's on-chip **standard ranging** reports one distance per zone | It reports a blend: 184–210 mm at the paper rim (true ≈ 152 mm) and 265–290 mm *through* glass (deeper than the tray). See §2.5 |
| **Clear glass** returns only ~10 % of a paper cup's extra signal | Most of the glass is invisible; the only height cue is a few **specular glints** on the rim lip (§5.2) |
| Hands appear in every motion recording | Bright, early returns that are *not* the vessel |

### 1.3 The idea in three sentences

1. In every zone, bins that are **empty when the tray is empty** ("pre-tray" bins) can only receive light from something *above* the tray. Any significant energy there reveals a surface, whatever its material.
2. A small two-pulse fit locates the **earliest** such surface in each zone and converts it to a height. Because a vessel's rim is its **highest** surface, the frame's height is the median of the **highest cluster** of agreeing zones. This rule is the *First-Significant-Return* (FSB) estimator.
3. FSB's per-frame failures (a glint not visible, the rim hidden by a hand) can only produce heights that are too **low**. A rolling **75th percentile over 1 s** therefore removes them. A χ² comparison against the empty scene decides whether a vessel is there at all.

### 1.4 Pipeline at a glance

```mermaid
flowchart TD
    A["HDF5 recording<br/>histogram_raw + scaler"] --> B["Decode CNH<br/>h = raw · 2^-scaler<br/>(N,8,8,18)"]
    E["Empty-tray recordings"] --> CAL["Calibration (Ch. 3)<br/>IRF, k0, offsets, D,<br/>noise model, empty template, masks"]
    CAL --> P
    CAL --> F1
    B --> P["Presence (Ch. 4)<br/>per-zone χ² vs empty scene<br/>occupied ⇔ ≥3 zones with χ²ᵣ>8"]
    B --> F1["FSB gate (§5.3–5.4)<br/>pre-tray energy E_z > threshold_z"]
    F1 --> F2["Two-pulse fit (§5.5)<br/>a₁P(s₁)+a₂P(s₂)+g·T+c<br/>batched LBFGS on GPU"]
    F2 --> F3["Onset → height (§5.7)<br/>H_z = D − r·cos θ_z"]
    F3 --> F4["Validity checks (§5.8)<br/>a₁≥3, onset margin, 15≤H_z≤230"]
    F4 --> F5["Highest cluster (§5.9)<br/>median of zones within 8 mm of the highest"]
    P --> G{"Gate (Ch. 6)<br/>present = surface found ∧ occupied"}
    F5 --> G
    G --> T["Rolling 1 s window<br/>75th percentile of present frames<br/>(≥50 % present, ≥2 frames)"]
    T --> O["Output: height (mm)<br/>or 'no vessel' / 'height uncertain'"]
```

### 1.5 The output contract

Each frame produces exactly one of three outputs (see [`viewer/explain.py`](../src/cupheight/viewer/explain.py) `headline`):

| Output | Condition |
|---|---|
| **Height $\hat H$ (mm)** | the current frame is *present* (surface found and χ² occupied) **and** the trailing 1 s window has ≥ 50 % present frames (and ≥ 2) |
| **No vessel** | the χ² presence detector says the tray matches the empty scene |
| **Height uncertain** | presence is true, but no rim-height surface is found, or the window has too few present frames. The report also recommends this while the 1 s window is still filling |

### 1.6 What it achieves (leave-one-recording-out, real data)

| Output | Paper static | Paper motion | Glass static | Glass motion | Empty-tray false positives |
|---|---|---|---|---|---|
| FSB, 1 s upper quantile (recommended) | +1.3 / 1.3 | +0.6 / 0.9 | +3.0 / 3.1 | 0.0 / 1.4 | 0 % |
| FSB, per frame | +1.0 / 1.5 | −0.2 / 2.0 | +2.0 / 3.2 | −3.9 / 5.1 | 0 % |

Cells are bias / MAE in mm; source: [final_report_study2.md](final_report_study2.md). Chapter 8 gives the full picture and its limits.

---

## 2. The signal and its data structures

### 2.1 Geometry: zones, rays and two kinds of "distance"

![Geometry](figures/guide_geometry.png)

*Figure 2.1 — (a) Side view, to scale: 8 zones span the 45° field of view (FoV); the paper cup is 99 mm tall. CNH timing measures the slant range $r$ along the ray (red). Height needs the perpendicular depth $r\cos\theta$ (blue). (b) Top view: zone pitch is 26 mm at the tray and 16 mm at a 99 mm rim, so a 90 mm rim spans 5–6 zones.*

The sensor is modelled as a pinhole with an 8×8 grid of zones uniformly spaced **in tangent space**. With $t=\tan(22.5°)=0.4142$, the zone edges are $\tan$-coordinates `linspace(−t, t, 9)`. Zone $z=(r,c)$ has a centre ray

$$
\mathbf{d}_z=\frac{(t_x,\,t_y,\,1)}{\sqrt{1+t_x^2+t_y^2}},\qquad \cos\theta_z = \frac{1}{\sqrt{1+t_x^2+t_y^2}},
$$

where $t_x, t_y$ are the zone-centre tangents ([`geometry.zone_center_dirs`](../src/cupheight/geometry.py)). The coordinate frame has its origin at the sensor, $+z$ pointing down, $+x$ along increasing column and $+y$ along increasing row. **The physical orientation of rows and columns in the dispenser has not been established.** Nothing in FSB depends on it, because the vessel is treated as rotationally symmetric.

Two different "distances" exist. Mixing them up is the most common mistake on this project:

- **CNH timing is radial (slant) range $r$.** The calibration proves it: a flat-tray model in radial range fits the tray onsets with 0.069 bins RMS, versus 0.229 bins if the onsets were constant (perpendicular).
- **Standard ranging `distance_mm` behaves like perpendicular depth.** It is flat across the empty tray.

FSB works entirely in CNH timing and converts to perpendicular depth itself, with $d=r\cos\theta_z$.

### 2.2 CNH histograms: decoding and conventions

The sensor's **CNH** (compact normalised histogram) output gives, per zone and frame, an 18-bin time histogram. The recorder stores integer mantissas `histogram_raw` (int32) and per-bin exponents `histogram_scaler` (int8). Decoding ([`io.decode_cnh`](../src/cupheight/io.py)) is

$$
h_{z,k} = \texttt{raw}_{z,k}\cdot 2^{-\texttt{scaler}_{z,k}}\quad(\text{float64, via } \texttt{np.ldexp}).
$$

Rules that matter:

- **Scalers vary per bin.** Never compare raw integers.
- **CNH is already ambient-subtracted and normalised.** Do not subtract ambient again.
- **Small negative values (≈ −1) are normal noise.** They are kept, because the fits model a constant pedestal $c$.

**The configuration fixes the bin geometry.** The CONFIG JSON stored in each file gives `start_bin = −3`, `num_bins = 18`, `subsample = 1` and `bin_width_mm = 37.5348`; so $\Delta = 37.5348$ mm. Code must read these values from CONFIG (`Recording.cnh`), never hard-code them. The CONFIG fields `min/max_distance_mm` (187–450 mm) are ST helper bounds and do **not** limit where a leading edge is visible.

### 2.3 The bin coordinate

A return from a surface at radial range $r$ in zone $z$ produces a pulse whose **onset** (the start of the box, §3.2) sits at

$$
s = k_0 + \frac{r}{\Delta} + o_z .
$$

This mapping is linear and calibrated (§3.3): $k_0 = 0.379$ bins and $o_z$ is a small per-zone residual. Bin $k$ integrates the interval $[k,k+1)$ of $s$. With `start_bin = −3`, the tray at $r\approx 253$–$284$ mm starts at $s\approx 7.1$–$7.9$. A 99 mm cup rim at $r\approx 152$ mm starts at $s\approx 4.4$. Bins 0–3 correspond to $r\lesssim 136$ mm, where nothing ever is, so they are empty in every recording. **Nothing above the tray is truncated:** even a vessel at the `h_max` limit of 230 mm would start at $s\approx1.0$.

### 2.4 What a histogram contains

![Histogram anatomy](figures/guide_histogram_anatomy.png)

*Figure 2.2 — One frame of three zones. Yellow: pre-tray bins (empty in the empty scene, §5.3). Blue dash-dot: calibrated tray onset. Green dotted: onset expected for the true rim. Top axis: slant range of a pulse starting at that bin.
(a) **Empty tray:** one pulse ≈ 7 bins long, starting at $s=7.1$.
(b) **Paper cup rim zone:** a large early pulse starting at $s\approx4.4$ (the rim and inner wall) on top of a weak tray return.
(c) **Glass mug glint zone:** a small early pulse (a₁ ≈ 13) exactly where a 103 mm rim should start, plus extra tray-depth light from the glass.*

Three facts from Figure 2.2 drive the whole design:

1. **The pulse is a long box.** A single surface lights 7–8 consecutive bins. The timing information sits almost entirely in the **edge** bins (Figure 3.1d). The leading edge is what FSB measures.
2. **Everything after the tray onset is a soup.** Tray light, through-glass light, light from the cup floor and multi-bounce cavity light all overlap there. Nothing in that region can be attributed to one surface.
3. **Before the tray onset, the empty scene is (nearly) dark.** Light there must come from above the tray. This region is clean and highly informative.

### 2.5 Why ST's standard ranging cannot measure the height

ST's on-chip ranging fits one target per zone (this configuration: `targets_per_zone = 1`, order = strongest). In a mixed pixel it reports a compromise:

- **Paper rim zones:** 184–210 mm, never the true rim (~152 mm).
- **Paper interior:** 265–278 mm, deeper than the tray, because of the floor and multipath.
- **Glass interior:** 265–290 mm, *through* the glass.

The B1 baseline (tray minus nearest standard-ranging distance) is accordingly 21–50 mm wrong (§10). Asking for more targets per zone does not help either: ST's minimum target separation (~600 mm) merges rim and tray.

### 2.6 The `Recording` data structure

[`io.Recording`](../src/cupheight/io.py) is a dataclass of NumPy arrays with a leading frame axis. FSB uses only `hist`, `t` and `config`. The other fields serve the baselines, quality assurance and the viewer.

| Field | Shape / type | Meaning |
|---|---|---|
| `hist` | (N,R,C,B) float64 | **decoded CNH** histograms (the only signal FSB uses) |
| `ambient` | (N,R,C) | decoded CNH ambient (not used) |
| `distance`, `status`, `signal`, `sigma`, `reflectance` | (N,R,C,T) | standard-ranging outputs per target (T = `targets_per_zone` = 1) |
| `nb_targets`, `ambient_per_spad` | (N,R,C) | standard-ranging metadata |
| `t` | (N,) | seconds since the first frame (sensor-side monotonic clock) |
| `sequence`, `stream_count`, `temp_c` | (N,) | QA fields |
| `config` | dict | CONFIG JSON (`ranging`, `cnh`) |
| `sha256`, `meta` | str, dict | provenance; manifest row (vessel, motion, label) |

Derived properties: `valid` (status ∈ {5, 9} and target index < `nb_targets`), `cnh` (a `CnhGeometry` from CONFIG), `label_height_mm`. Decoded arrays are cached in `data/interim/<name>.npz`, keyed by the file's SHA-256, because the `/mnt/d` drive is slow.

---

## 3. Calibration: everything learned from the empty tray

FSB never sees a height label. Everything it knows about the sensor comes from **empty-tray recordings**, packed into a [`calib.SensorCalib`](../src/cupheight/calib.py) by `build_sensor_calib`.

### 3.1 Inputs and the leave-one-out rule

- **References:** the empty-tray recordings (`base_black_00`, `base_black_01`), about 154 frames in total.
- **Leave-one-out:** when an empty recording is itself evaluated, the calibration is rebuilt from the *other* one only. This is the rule in `12_fsb_loro.py` and in [`viewer.pipeline.resolve_references`](../src/cupheight/viewer/pipeline.py). Without it, the false-positive test would be biased.
- **Noise model:** in the Study 2 LORO pipeline, the noise model is fitted from the same empty references only. (The Study 1 file `models/sensor_calib.npz` also used static paper recordings, which is why its quadratic noise term differs; see §3.4.)

### 3.2 The impulse response (IRF)

**Model.** A return is a box of width $W$ (the laser pulse integrated over the gate) convolved with a timing kernel $K$. The kernel is a narrow Gaussian (weight $w$) plus an exponentially modified Gaussian (EMG) tail for the slow SPAD/diffusion component ([`pulse.py`](../src/cupheight/pulse.py)):

$$
F(x)= w\,\Phi\!\left(\frac{x}{\sigma_n}\right) + (1-w)\,F_{\text{EMG}}(x;\sigma_t,\tau),\qquad
F_{\text{EMG}}(x)=\Phi\!\left(\frac{x}{\sigma_t}\right) - e^{-x/\tau+\sigma_t^2/(2\tau^2)}\,\Phi\!\left(\frac{x}{\sigma_t}-\frac{\sigma_t}{\tau}\right),
$$

$$
T(x)=F(x)-F(x-W),\qquad
P_k(s)=\frac{1}{8}\sum_{j=0}^{7} T\!\left(k+\tfrac{j+0.5}{8}-s\right).
$$

$T$ is the continuous unit pulse with onset at $x=0$. $P_k(s)$ is its **bin-integrated** value, the average over 8 sub-samples of bin $k$, for an onset at $s$. Because $F$ is a CDF, $T$ is a box with soft edges. Using the CDF directly (not a numerical convolution) makes $P$ smooth and cheap to differentiate with autograd, which is essential for the fits. The log-space form of the EMG CDF (`log_ndtr`) keeps it numerically stable.

**Fit.** `fit_irf` takes the mean empty-scene histograms of the 32 clean tray zones (rows 1–4, not far). It fits **one shared IRF** plus a per-zone onset, amplitude and offset. Residuals are weighted by $1/\text{peak}_z^2$ so every zone counts equally. The optimiser is LBFGS with strong-Wolfe line search, run 3 × 400 iterations. The parameters are reparametrised for positivity ($\log W$, $\operatorname{logit} w$, $\log\sigma$, $\log\tau$).

**Result (LORO calibration from both empties):**

| Parameter | Value |
|---|---|
| Box width $W$ | 7.107 bins (≈ 267 mm of range) |
| Narrow Gaussian: weight $w$, $\sigma_n$ | 0.385, 0.238 bins |
| EMG tail: $\sigma_t$, $\tau$ | 0.509, 1.074 bins |
| RMS residual | **0.67 % of peak** |

![IRF](figures/guide_irf.png)

*Figure 3.1 — (a) Timing kernel: sharp core plus exponential tail. (b) Unit pulse: a soft-edged 7.1-bin box. (c) The binned pulse for onsets 4.00–5.00 in quarter-bin steps: only the edge bins change. (d) Sensitivity $\partial P_k/\partial s$ at $s=4.4$: **all timing information lives in the first ~3 and last ~3 bins of the pulse.** The leading edge is negative (moving later removes light) and the trailing edge positive.*

> **Why this matters for FSB.** Figure 3.1d is the theoretical reason FSB looks at the *leading edge*. The trailing edge of an early pulse is buried under the tray return. The leading edge falls in pre-tray bins, where nothing else competes.

### 3.3 Range calibration: $k_0$, tilt and per-zone offsets

**Model.** The fitted tray onsets $\hat s_z$ of the 32 clean zones must satisfy

$$
\hat s_z = k_0 + \frac{\bar R_z(D, g_x, g_y)}{\Delta},
$$

where $\bar R_z$ is the **mean radial range over the zone's footprint** to the tilted plane $z = D + g_x x + g_y y$. It is computed with 8×8 sub-rays per zone ([`calib.zone_mean_tray_range`](../src/cupheight/calib.py)).

**The anchor $D$.** $D$ is not fitted. It is taken as the median standard-ranging distance of the four centre zones, $D = 252.5$ mm. Standard ranging is perpendicular-like and accurate on a flat, single-surface tray, which makes it a good absolute anchor.

**Fit.** `scipy.optimize.least_squares` over $(k_0, g_x, g_y)$.

| Quantity | Value |
|---|---|
| $k_0$ | **0.379 bins** |
| Tilt $g_x$, $g_y$ (slope, mm/mm) | 0.0095, **−0.0697** (≈ 4° about the x axis) |
| Residual RMS, radial model | **0.069 bins (2.6 mm)** |
| Residual RMS, perpendicular model (for comparison) | 0.229 bins |

The residuals are stored as the **per-zone onset offset map** $o_z$ (Figure 3.2a). They are known only for the 32 clean tray zones (rows 1–4) and set to **0 elsewhere**. That includes rows 0 and 5, where glass glints appear (see §5.11).

**Why an error in $D$ largely cancels.** $k_0$ is fitted *given* $D$. If $D$ is off by $\delta$, the fitted $k_0$ shifts to compensate, so that tray onsets are still matched. Propagating this through the height formula (§5.7) gives

$$
\delta H_z \approx \delta\left(1-\frac{\cos\theta_z}{\overline{\cos\theta}}\right),
$$

where $\overline{\cos\theta}$ is the mean over the calibration zones. Since $\cos\theta_z$ varies by only ±5 %, a 5 mm error in $D$ moves heights by ≲ 0.25 mm. Heights are *differences* of ranges in one calibrated frame.

### 3.4 The noise model

**Model.** The frame-to-frame variance of a bin with mean $m$ is modelled as

$$
\operatorname{var}(m) = a\,\max(m,0) + b\,\max(m,0)^2 + c .
$$

- $a\,m$ is a Poisson-like term (CNH values are scaled counts, so $a\neq1$).
- $b\,m^2$ is gain jitter.
- $c$ is the read/quantisation floor.

**Fit.** `fit_noise_model` estimates the variance as $\operatorname{var}(\text{frame differences})/2$, which is robust to slow drift. It bins by $m$ and fits $\log$ variance by least squares.

| Calibration | $a$ | $b$ | $c$ |
|---|---|---|---|
| Study 2 LORO pipeline (empties only) | 0.0788 | ≈ 0 (1.7 × 10⁻¹⁰) | 0.0022 |
| Study 1 `models/sensor_calib.npz` (empties + paper statics) | 0.086 | 3.5 × 10⁻⁴ | 0.0030 |

With only empty recordings, no bin is bright enough to constrain $b$. The two models agree where the data overlap (relative noise ≈ 3 % at tray level). The noise model sets the fit weights (§5.5) and the χ² scale (§4).

### 3.5 The empty-scene template, the pedestal and the masks

| Quantity | Definition | Used by |
|---|---|---|
| `bg_hist` $(R,C,B)$ | mean empty-scene histogram | presence, FSB |
| `bgp` = template $T_z$ | `bg_hist` minus the mean of its bins 0–1 (pedestal-free) | FSB pre-tray mask, energy, fit template |
| `tray_mask` $(R,C)$ | rows 1–4 and not far: **32** clean single-surface zones | IRF and range fits |
| `far_mask` $(R,C)$ | median standard-ranging distance ≥ 600 mm: **13** zones (rows 6–7) that look *past* the tray, ~1075 mm | presence excludes them |
| `bg_signal`, `bg_amp`, `bg_reflectance` | ST signal, fitted tray amplitude, ST reflectance | forward models (not FSB) |

The empty scene is not just "tray at depth $D$":
- **Row 0** sees wall/edge structure (215–248 mm), which puts light in bins 5–6 *before* the tray onset.
- **Row 5** is weak (~265 mm).
- **Rows 6–7** look past the tray.

These are exactly the structures that the **template** in the FSB fit absorbs (§5.5).

### 3.6 The `SensorCalib` data structure

| Field | Type | Meaning |
|---|---|---|
| `irf` | `IRFParams` | $W, w, \sigma_n, \sigma_t, \tau$ |
| `k0`, `mm_per_bin` | float | range ↔ onset mapping: `onset_from_range(r) = k0 + r/Δ`, `range_from_onset(s) = (s − k0)·Δ` |
| `tray_depth_mm` | float | anchor $D$ |
| `tilt_gx`, `tilt_gy` | float | fitted tray-plane slopes (FSB ignores them, §5.11) |
| `fov_deg` | float | 45° |
| `zone_onset_offset` | (R,C) | $o_z$ (bins; 0 outside `tray_mask`) |
| `bg_hist` | (R,C,B) | mean empty-scene CNH |
| `bg_signal`, `bg_amp`, `bg_reflectance` | (R,C) | empty-scene standard-ranging statistics |
| `noise` | `NoiseModel` | $a,b,c$ with `.var(m)` |
| `tray_mask`, `far_mask` | (R,C) bool | see §3.5 |
| `sources`, `diagnostics` | list, dict | provenance; IRF residual, onset RMS (radial vs perpendicular) |

It is saved as one `.npz` with scalars in embedded JSON (`SensorCalib.save/load`).

### 3.7 Per-zone quantities derived for FSB

`FSBEstimator.__init__` precomputes, once per calibration:

| Quantity | Formula | Figure 3.2 |
|---|---|---|
| $\cos\theta_z$ | zone-centre cosine (§2.1) | — |
| tray onset $s^{\text{tray}}_z$ | $k_0 + D/(\Delta\cos\theta_z) + o_z$ | (b) |
| pre-tray mask | $T_{z,k} < 0.02\,\max_k T_{z,k}$ | (c) first non-pre-tray bin |
| candidate threshold | $\max(1.5,\ 3\cdot\max_{\text{empty frames}} E_z)$ | (d) |

The FSB tray onset uses the **zone-centre** angle and **ignores tilt**, which is why map (b) is symmetric. The calibration fit itself used footprint-averaged ranges and tilt; the small inconsistency is absorbed by the 0.6-bin onset margin (§5.8).

![Calibration maps](figures/guide_calibration_maps.png)

*Figure 3.2 — (a) Onset offsets $o_z$, measured only in rows 1–4. (b) Predicted tray onset. (c) First non-pre-tray bin: 5–6 in row 0 (wall/edge light arrives early), 8 in the weak and far rows. (d) FSB candidate thresholds: 1.5 almost everywhere, higher where the empty scene itself fluctuates. (e) Masks. (f) Empty-scene peak: rows 5–7 are 10–20× weaker than the centre.*

### 3.8 Strengths and weaknesses of the calibration

| Strengths | Weaknesses |
|---|---|
| Fully label-free: one short empty-tray capture | Only **2 empty recordings, one session, 44–45 °C**: drift with temperature or time is untested |
| Physically meaningful parameters; IRF residual 0.67 % | Offsets $o_z$ unknown outside rows 1–4, exactly where glass glints often appear |
| Radial-range model verified (0.069 vs 0.229 bins) | Tilt is fitted but not used by FSB. Whether the tilt is physical or absorbs optics effects is unknown |
| Template captures fixed scene structure (row-0 wall) | The template must match the current installation: tray, dirt, recess geometry. Any change requires a new empty capture |

---

## 4. Presence: is anything there?

### 4.1 Why a new detector was needed

Study 1 declared "cup present" when the summed `signal_per_spad` exceeded the empty scene by 20 000 kcps. A paper cup adds 130–160 k, so that was easy. A clear glass mug adds only ~10 % of the paper excess, so the old rule **missed every static glass frame**. The new detector compares the whole CNH histogram of each zone against the empty scene. It is sensitive to *any* change: brighter, darker, earlier or later.

### 4.2 The statistic

For zone $z$ in one frame ([`presence.PresenceDetector.zone_chi2`](../src/cupheight/presence.py)):

$$
\chi^2_{r,z}=\frac{1}{B}\sum_{k=0}^{B-1}\frac{\left(h_{z,k}-\bar h^{\text{empty}}_{z,k}\right)^2}{\sigma^2_{z,k}},\qquad
\sigma^2_{z,k}=\underbrace{\operatorname{var}(\bar h^{\text{empty}}_{z,k})}_{\text{sensor noise model}}+\underbrace{s^2_{z,k}}_{\text{empty-frame variance}}+\underbrace{\left(0.05\,\bar h^{\text{empty}}_{z,k}\right)^2}_{\text{5 \% systematic}}+0.05 .
$$

The variance has four terms, and each has a purpose:

1. **Sensor noise** at the expected level, from the calibrated model.
2. **Empirical frame-to-frame variance** of the empty references, bin by bin. It captures zone-specific flicker that the global model misses.
3. **A 5 % fractional systematic term.** The tray return differs by 1–2 % between empty recordings, so a bright tray bin must not flag on drift alone.
4. **A floor of 0.05** for the near-zero early bins.

### 4.3 The decision

$$
\text{occupied} \iff \#\{z\notin\text{far}:\ \chi^2_{r,z} > 8\}\ \ge\ 3 .
$$

The 13 far zones (rows 6–7) are excluded because hands and arms appear there. Requiring several zones protects against a single flickering zone.

![Presence](figures/guide_presence.png)

*Figure 4.1 — (a–c) $\log_{10}\chi^2_r$ per zone for one empty, paper and glass frame. Cyan: zones over threshold. (d) Number of changed zones in every frame of every recording; the empty recordings use leave-one-out references.*

| Class | Changed zones per frame (min / median / max) |
|---|---|
| Empty tray | **0 / 0 / 0** |
| Glass mug | **22** / 33 / 43 |
| Paper cup | **34** / 51 / 51 (all non-far zones) |

The margin is enormous: the decision threshold is 3, and the weakest glass frame has 22. Glass is detected not through its weak rim but through the **redistribution of tray light**. It is 1.2–3× brighter across the footprint, 2–4× brighter near nadir (base reflection), and in row 0 the glass *occludes* the wall return (Figure 4.1c).

### 4.4 Data structure

`PresenceDetector.predict(rec)` returns one row per frame: `n_changed_zones`, `chi2_median` (over non-far zones) and `occupied`. The viewer pipeline also keeps the full `(N,R,C)` χ² array and the `changed` mask.

### 4.5 Strengths and weaknesses

| Strengths | Weaknesses |
|---|---|
| Material-agnostic: detects darker, brighter, earlier or later light | Detects **any** change, not "a vessel". A hand alone, a spill, a moved tray or an object would all be "occupied" (no hand-only data exist to test this) |
| Huge margin on this data (0 vs ≥ 22 zones) | Empty-scene drift (temperature, ageing, dirt) is covered only by the 5 % term and was not tested beyond one session |
| No labels; thresholds checkable on held-out empty recordings | χ² over all 18 bins: a mismatch late in the histogram (tray change) counts as much as an early one |
| Cheap: a few hundred multiply-adds per zone | Excluding the far rows also discards information in those rows |

In the full pipeline, presence is used as a **gate** (Chapter 6): a frame counts only if presence *and* FSB both fire. Presence also provides the "no vessel" output.

---

## 5. FSB: the First-Significant-Return estimator

This chapter is the core of the guide. Its code is [`src/cupheight/fsb.py`](../src/cupheight/fsb.py), about 190 lines.

### 5.1 The physical principle

A dToF histogram is a record of *when* light came back. Three physical facts make the earliest light special:

1. **Causality.** Light from a surface at slant range $r$ cannot arrive before $2r/c$. In bin coordinates, a surface cannot contribute to any bin before its onset $s=k_0+r/\Delta+o_z$, apart from the small leading tail of the timing kernel.
2. **The empty scene defines what "early" means.** In the empty scene, each zone's first significant light comes from the tray (or, in row 0, from the recess wall). The bins before that are dark. Any significant light there now must come from a surface **closer to the sensor than anything in the empty scene**, i.e. *above* the tray. The surface may be diffuse paper, a specular glint, a hand or a handle.
3. **The rim is the highest surface of a vessel.** Rims, inner walls, floors and handles all lie at or below the rim. So the **minimum range** over the zones that see the vessel corresponds to the rim. In terms of height: the **highest** per-zone surface is the best rim candidate.

FSB turns these facts into an estimator in four steps:

1. **Gate (§5.3–5.4):** find zones with significant light in their pre-tray bins.
2. **Fit (§5.5):** locate the onset $s_1$ of the earliest pulse in each such zone.
3. **Convert (§5.7):** turn the onset into a per-zone height $H_z$, then discard implausible ones (§5.8).
4. **Aggregate (§5.9):** take the median of the highest cluster.

FSB relies on four assumptions. Chapter 9 explains what happens when each fails.

| # | Assumption | Fails when |
|---|---|---|
| A1 | The empty scene is stationary (same installation, same sensor state) | tray moved, dirt, recalibration, temperature drift |
| A2 | Nothing of significance is **above** the rim | handle above rim, hand or arm over the vessel, lid, straw, spoon |
| A3 | At least one zone receives detectable early light from the rim | glass with no visible glint; rim outside the FoV; very short vessels |
| A4 | The leading edge of a zone's early pulse belongs to the highest surface in that zone | rim light blended with a later, range-extended surface (inner wall), §5.11 |

### 5.2 Two ways a rim becomes visible: diffuse rings and specular glints

**Opaque, diffuse rims (paper).** A paper rim and its inner wall scatter light in all directions. Every zone whose footprint contains part of the rim or the upper inner wall receives early light. For the 99 mm paper cup, the rim cluster typically has **3–10 zones** (median 6–8; 5th–95th percentile), out of about 52–55 valid early-light zones per frame (Figure 5.6a). The earliest light in those zones comes from the lip and the top of the inner wall. These lie within a few mm of the rim height, so many zones independently report about the same $H_z$.

**Clear glass (specular).** Glass is nearly transparent, and its smooth surfaces reflect specularly. A dToF sensor has its emitter and receiver **co-located**. So a specular surface element returns light only if its **normal points at the sensor**. Model the rounded rim lip as a torus: a circle of lip radius $a\approx1$–$1.25$ mm swept around the cup axis at the rim radius $\rho$. Two geometric facts follow:

1. At any point on a torus, the surface normal lies in the **meridional plane**: the plane containing the cup axis and that point.
2. For the normal to point at the sensor, the sensor must lie in that meridional plane. If the cup axis is vertical, the only meridional plane containing the sensor is the **vertical plane through the cup axis and the sensor's nadir**. It cuts the rim circle at exactly **two points**: one on the near side (closer to the nadir) and one on the far side.

Within that plane, the lip cross-section is a circle. The point whose normal points at the sensor is where the line from the sensor to the lip's centre of curvature meets the lip. That point is at most $a(1-\cos\theta)\lesssim0.15$ mm below the top of the lip, which is negligible. So:

> **A static glass mug shows at most two rim glints, at the near and far ends of the nadir–axis meridian, each at the true rim height.**

If the cup axis passes exactly through the nadir, every meridional plane contains the sensor and the whole rim glints (the best case). If the cup sits near the edge of the FoV, one or both glints can fall outside it.

![Glint geometry](figures/guide_glint_geometry.png)

*Figure 5.1 — (a) Side view of the vertical plane through the sensor and the cup axis. Lip cross-sections are drawn 5× too large. Only the starred points have normals (green) pointing at the sensor; other lip points (grey) reflect elsewhere. (b) Top view at rim depth: the two glint points and the zones they fall into. With the cup slightly off-nadir along +y, the near glint lands in row 5 and the far one in row 0. That is exactly where glints appear in all four static glass recordings.*

This geometry also explains the empirical facts about glass:
- **Glint location:** the glints fall in 1–3 zones, mostly rows 0 and 5.
- **Row 5 is the strong one:** the near glint is closer to the nadir and well separated from the wall structure. Row-0 glints mix with the empty-scene wall return (§5.6).
- **Through-glass light is useless for height:** it is large, but it arrives at tray depth or later.

### 5.3 The pre-tray mask

For each zone, the **pre-tray bins** are those where the pedestal-free empty-scene histogram is below 2 % of its own peak ([`fsb.pre_tray_mask`](../src/cupheight/fsb.py)):

$$
\mathcal{P}_z=\left\{k:\ T_{z,k} < 0.02\,\max_{k'}T_{z,k'}\right\},\qquad T_{z,k}=\bar h^{\text{empty}}_{z,k}-\tfrac12\left(\bar h^{\text{empty}}_{z,0}+\bar h^{\text{empty}}_{z,1}\right).
$$

**Properties (verified on the calibration):**
- In every zone, $\mathcal{P}_z$ is a **contiguous run of leading bins**: 5 to 8 bins, bins $0\ldots k^{\text{tray}}_z-1$. No late bin ever qualifies, so "pre-tray" is literal.
- The first non-pre-tray bin $k^{\text{tray}}_z$ (Figure 3.2c) is:
  - **7** for most tray zones;
  - **6** in six zones near the optical axis — (3,3)–(3,5) and (4,2)–(4,4) — where the tray onset (≈ 7.1) leaves ≥ 2 % of the kernel's early tail in bin 6;
  - **5–6** in row 0, where the wall light arrives early;
  - **8** in the weak and far rows 5–7.

**Why 2 %.** The threshold must exclude every bin into which the *empty* scene puts real light; otherwise normal empty-scene fluctuations would count as "early" energy. It must also keep the bin just before the tray onset whenever that bin is dark, because a short vessel's leading edge lands there. 2 % of the peak is about 1.5–2 counts at tray level: just above the noise and the kernel's leading tail.

**Consequence: the pre-tray mask sets a per-zone minimum detectable height.** A rim whose leading edge falls after $\mathcal P_z$ puts no light in the gate, so it can never be a candidate. Figure 5.4c maps this floor (§5.6).

### 5.4 Pre-tray energy and the candidate gate

For each frame and zone, FSB computes the **positive pre-tray residual energy** ([`FSBEstimator.pre_energy`](../src/cupheight/fsb.py)):

$$
E_z=\sum_{k\in\mathcal P_z}\max\!\Big(0,\ \big(h_{z,k}-p_z\big)-T_{z,k}\Big),\qquad p_z=\tfrac12\,(h_{z,0}+h_{z,1}).
$$

Three design choices are packed into this formula:

- **Per-frame pedestal removal ($p_z$).** CNH bins carry a small frame-dependent offset; bins 0–1 are always empty and measure it.
- **Template subtraction ($-T_{z,k}$).** In row 0, the pre-tray bins are not perfectly dark in the empty scene. Only the *excess* counts.
- **Positive part only.** A glass mug *occludes* the row-0 wall, which makes the residual negative. Missing light is not evidence of a surface above the tray and must not cancel real excess in other bins.

The positive part of zero-mean noise has a positive mean. So $E_z$ is never exactly zero, and the threshold must be learned from empty data:

$$
\tau_z=\max\!\Big(1.5,\ 3\cdot\max_{f\in\text{empty frames}}E_{z,f}\Big)\qquad(\texttt{min\_pre\_energy}=1.5,\ \texttt{empty\_k}=3).
$$

With about 154 empty frames, the maximum is roughly the 99.4th percentile of the empty distribution, and the ×3 factor adds a wide safety margin. The resulting thresholds (Figure 5.2a) are at the floor of 1.5 in 42 zones and up to 6.7 in noisier ones: row 0 and isolated zones such as (3,2).

![Pre-tray energy](figures/guide_pre_energy.png)

*Figure 5.2 — (a) Per-zone thresholds $\tau_z$. (b) $\log_{10}E_z$ for a paper frame: 60 zones exceed their threshold (cyan). (c) The same for a glass frame: only the two row-5 zones (5,2) and (5,3) carry early light. −1.0 means none.*

The gate is a **computational and statistical filter**, not a presence detector. It decides which zones are worth fitting.

| Recording type | Fitted zones per frame (typical) |
|---|---|
| Empty | 0 |
| Paper | ≈ 60 |
| Glass static | ≈ 2 |
| Glass motion | 13–27 (the hand adds early light) |

### 5.5 The two-pulse model and its fit

For each candidate (frame $f$, zone $z$), FSB fits ([`fsb.fit_two_pulse`](../src/cupheight/fsb.py)):

$$
\boxed{\;m_k = a_1\,P_k(s_1) + a_2\,P_k(s_2) + g\,T_{z,k} + c\;}\qquad k=0,\ldots,17 .
$$

| Term | Physical meaning | Parametrisation | Initial value |
|---|---|---|---|
| $a_1P(s_1)$ | **the earliest surface** (rim, glint, hand) | $a_1=e^{\alpha_1}$, $s_1$ free | $s_1^{(0)}$ = (first bin with $h-p>0.5$) − 0.3; $a_1^{(0)} = 0.3\max h$ |
| $a_2P(s_2)$ | **extra light near tray depth**: through-glass light, floor, multipath, tray seen around the vessel | $a_2=e^{\alpha_2}$, $s_2$ free | $s_2^{(0)}=s^{\text{tray}}_z$; $a_2^{(0)}=0.3\max h$ |
| $g\,T_z$ | **the zone's own empty scene**, scaled: tray, wall/edge structure | $g=e^{\gamma}$ | $g^{(0)}=1$ |
| $c$ | pedestal | free | mean of bins 0–1 |

Only $s_1$ (and $a_1$, for validation) is used downstream. $a_2$, $s_2$, $g$ and $c$ are **nuisance parameters**. Their job is to explain everything *except* the earliest surface, so that it cannot distort $s_1$.

**Why the template term matters.** Without $gT_z$, a row-0 zone's wall light (bins 5–6) must be explained by one of the two pulses. If the early pulse absorbs it, $s_1$ is pulled toward the wall and the height reads low. In the glass recordings, row-0 glints read **71–84 mm without the template** and **84–90 mm with it** (true 103). The template fixes most of the bias but not all: §5.6 explains why. The option is `FSBConfig.use_template = True`.

**The loss.** The fit minimises a weighted sum of squares:

$$
\mathcal L=\sum_{k} w_k\,(m_k-h_k)^2,\qquad w_k=\frac{1}{a\,h_k^{+}+b\,(h_k^{+})^2+c_n+0.02},\quad h^+=\max(h,0).
$$

Here $a, b, c_n$ come from the noise model. Two properties of this weighting are worth understanding:

- **The weights come from the data, not the model (Neyman's χ²).** This makes the problem easier (the weights are constant during the fit). The price is a known small bias: downward fluctuations get more weight, which biases fitted amplitudes slightly low in low-count bins. At these signal levels the effect on onsets is negligible.
- **The pre-tray bins dominate the fit.** A pre-tray bin has variance ≈ 0.002 + 0.02, so weight ≈ 45. A tray-level bin (≈ 80 counts) has weight ≈ 0.16. Per unit residual, the dark bins therefore count about **300× more** than the bright ones. This is exactly what is wanted: the model must reproduce the leading edge almost perfectly, while the busy tray region needs only a rough explanation.

**The optimiser.** All $M$ candidates of a recording are stacked into one `(M, 18)` float64 tensor; $M=\sum_f\#\{z:E_{z,f}>\tau_z\}$. Their parameter vectors are optimised together with PyTorch LBFGS: `lr = 1`, `max_iter = 60`, strong-Wolfe line search, autograd gradients. The `IRFParams` tensor is shared, and `binned_pulse` evaluates the soft-edged CDF form of §3.2 for all candidates at once.

> **Implementation note: the batched fit couples the zones.** The loss is a *sum* of $M$ independent problems, but LBFGS keeps **one** curvature history, **one** line-search step and **one** iteration budget for the concatenated vector. Each zone's solution is the same as an independent fit only if every sub-problem converges within the shared 60 iterations. In principle, a zone's fitted parameters can depend slightly on which other zones share its batch. The study's results are deterministic (fixed batches per recording, seeded), but a production port should use independent per-zone solvers. A natural choice is variable projection: for fixed $(s_1,s_2)$ the model is **linear** in $(a_1,a_2,g,c)$, so a 2-D search over onsets with closed-form non-negative amplitudes is enough.

![Two-pulse fits](figures/guide_two_pulse_fits.png)

*Figure 5.3 — Two-pulse decompositions of real zones. Black points: measured ±σ. Red: early pulse. Blue: tray-depth pulse. Purple: scaled template. Dashed: model total. Top axis: the height a surface with that onset would have in this zone.
(a) Paper rim zone: a large early pulse whose leading edge sits at the 99 mm mark.
(b) Paper interior zone: the fitted "early" pulse starts too close to the tray and implies 13 mm, so it is rejected (§5.8).
(c) Glass glint: a small early pulse (a₁ = 13) under a template-dominated tray return.
(d, e) A row-0 glass glint with and without the template: without it, the early pulse absorbs wall light and the height drops from 87 to 71 mm.
(f) A hand zone in a motion recording: a big, bright early pulse at a "height" of 58 mm, a lower surface that the highest-cluster rule ignores.*

### 5.6 Identifiability: when can the early surface be separated?

**Separation in bins.** A surface of height $H$ in zone $z$ starts earlier than the tray by

$$
\Delta s \;=\; s^{\text{tray}}_z - s_1 \;\approx\; \frac{H}{\Delta\cos\theta_z}\;\approx\;\frac{H}{37.5\ \text{mm}} .
$$

A 100 mm vessel gives $\Delta s\approx2.7$ bins, a 40 mm vessel about 1.1 bins. The pulse itself is 7.1 bins long. So rim and tray pulses **always overlap** for any realistic vessel. What separates them is not the pulse bodies but the leading edges: the early pulse's leading edge falls in bins where the tray contributes nothing.

![Identifiability](figures/guide_identifiability.png)

*Figure 5.4 — (a) Rim–tray onset separation vs height. The 0.6-bin onset margin corresponds to $H\approx22$ mm. (b) Noiseless rim + tray histograms: at 20–40 mm the rim adds only a step in the first lit bins. (c) The lowest rim height whose pulse (a₁ = 20) passes the energy gate **and** the onset and height checks, per zone.*

**Three limits follow from Figure 5.4:**

1. **The onset margin.** FSB requires $s_1 < s^{\text{tray}}_z - 0.6$ (§5.8). With $\Delta s=H/(\Delta\cos\theta)$, that means $H\gtrsim 0.6\times37.5\times\cos\theta\approx 20$–$22$ mm.
2. **The energy gate's floor (Figure 5.4c).** A rim pulse must put enough energy into $\mathcal P_z$:
   - **Most zones:** ≈ 21–24 mm for a₁ = 20.
   - **The six centre zones** (pre-tray region ends at bin 6): **44–49 mm**.
   - **Row 0** (wall light): **42–96 mm**.
   - **Weak glints (a₁ = 5):** row 0 needs **73–120 mm**, and the six centre zones 61–66 mm.

   This is why the simulation finds a rim surface in only **79 % of frames at H = 40 mm**. It also explains why the row-0 glints of a 103 mm glass mug are intermittent: they sit just above their detection floor.
3. **Amplitude–onset trade-off.** A soft leading edge can be explained by a small early pulse or a larger, slightly later one. This correlation is what limits timing precision at low amplitude. The Cramér–Rao bound (§5.11) quantifies it.

**Why row-0 glints still read low with the template.** The template models the wall return with a fixed **shape** and a free gain. A glint superimposed on the wall's leading edge is partly explained by a slightly larger $g$, because the wall light starts in the same bins (5–6). The remaining excess is then fitted as a *later* early pulse. The fit cannot separate "slightly more wall" from "a glint at the same time" when both start in the same bins. The highest-cluster rule makes this harmless as long as a row-5 glint is also visible: the row-5 glint is higher and wins.

### 5.7 From onset to height

The fitted onset gives the slant range of the earliest surface, and the zone-centre angle converts it to perpendicular depth:

$$
r_z = \left(s_1 + \kappa\ln\frac{a_1}{a_{\text{ref}}} - o_z - k_0\right)\Delta,\qquad
\boxed{H_z = D - r_z\cos\theta_z}.
$$

The optional term $\kappa\ln(a_1/a_{\text{ref}})$ is an amplitude-dependent onset correction for "range walk" (pile-up makes bright returns appear early). It defaults to **off**: `walk_coef = 0`, `walk_ref_amp = 50`. An earlier test found it did not help, because FSB takes the *highest* cluster: correcting bright zones mostly promotes dimmer ones (§10).

**Worked numbers (paper, frame 40, zone (5,4)):**
- $s_1 = 4.447$, $o_z = 0$, $k_0=0.379$ give $r = (4.447-0.379)\times37.5348 = 152.7$ mm.
- With $\cos\theta = 0.98686$: $H_z = 252.5 - 152.7\times0.98686 = 101.8$ mm.

**Approximation 1: the zone-centre angle.** The earliest surface lies *somewhere* in the zone's footprint, not necessarily on the centre ray. If its true angle is $\theta$, the error is

$$
H_z - H = r\,(\cos\theta - \cos\theta_z) = d\left(1-\frac{\cos\theta_z}{\cos\theta}\right),\qquad d=D-H .
$$

At rim depth ($d=150$ mm), the range of this error over a zone's footprint is:

| Zone ring | Error range (mm) |
|---|---|
| 4 zones adjacent to the axis | −1.2 … +0.4 |
| Row-5 centre zones (5,3), (5,4) | −1.9 … +1.2 |
| Corner zones | −4.7 … +4.2 |

Averaged over cup positions, the angle error is ≈ 0 (median ≤ 0.4 mm in the simulated decomposition, Figure 5.8a). It adds per-placement scatter, not bias.

**Approximation 2: tilt is ignored.** The calibration fitted a tray slope $g_y=-0.070$, but FSB measures height from the plane $z=D$. If the tilt is physical, a vessel standing at lateral offset $y$ (mm) sits on a tray that is $g_y\,y$ deeper. FSB then reads $H - g_y y$, i.e. ±3.5 mm across ±50 mm. In the simulated glass sweep, the median effect is **+0.9 to +1.7 mm**, because that position distribution is skewed.

### 5.8 Validity checks

Each fitted zone must pass three checks ([`FSBEstimator.zone_fits`](../src/cupheight/fsb.py); `valid = ok_amp ∧ ok_onset ∧ ok_height`):

| Check | Rule | Rationale | Blocks | Fits failing (paper / glass) |
|---|---|---|---|---|
| `ok_amp` | $a_1\ge 3$ (`min_amp`) | below ~3 counts, timing σ > 8 mm (§5.11) and noise can mimic an edge | noise-driven fits, tails of neighbours | 3.3 % / 3.3 % |
| `ok_onset` | $s_1 < s^{\text{tray}}_z - 0.6$ (`onset_margin`) | an "early" pulse within 0.6 bins of the tray is indistinguishable from tray/through-glass light or IRF mismatch | interior/floor/multipath light, tray-shape changes | 7.7 % / 22.0 % |
| `ok_height` | $15 \le H_z \le 230$ mm (`h_min`, `h_max`) | heights outside the physically possible range | tray texture, objects lying on the tray, nonsense | 3.1 % / 12.2 % |

Overall, **88.9 %** of paper fits and **76.7 %** of glass fits are valid; the checks can overlap. Glass fails `ok_onset` and `ok_height` more often because many glass candidates are the hand near the tray, or through-glass light just before the tray onset. The rejected interior zone of Figure 5.3b fails both the onset and height checks ($H_z=12.9$ mm).

### 5.9 Aggregation: the highest cluster

**Algorithm** ([`FSBEstimator.aggregate`](../src/cupheight/fsb.py)):

```text
for each frame:
    V ← valid H_z values, sorted descending
    for top in V:                                   # highest first
        cluster ← { H ∈ V : top − agree_mm ≤ H ≤ top }
        if |cluster| ≥ min_support:
            H_fit   ← median(first top_k elements of cluster)
            support ← |cluster|
            early_amp ← max a₁ in the cluster
            break
    (no valid zone → H_fit = NaN, "no rim-height surface")
```

With the defaults `min_support = 1`, `top_k = 99` (the whole cluster) and `agree_mm = 8`, the loop always stops at the highest zone. So:

$$
H_{\text{fit}}=\operatorname{median}\{H_z:\ H_{\max}-8\le H_z\le H_{\max}\}.
$$

**Why not simply the maximum?** The maximum of $n$ noisy, unbiased estimates is biased upward: by about $1.4\sigma$ for $n=8$ Gaussian estimates. The median of the near-top cluster removes most of this order-statistic bias while keeping the "highest surface" logic.

![Height ladder](figures/guide_height_ladder.png)

*Figure 5.5 — (a–c) Valid per-zone heights of one frame, sorted. Green: the agreement window and the cluster. Black line: the cluster median. (a) Paper: 8 rim zones agree (96–102 mm); 43 lower surfaces (inner wall, floor edge, outer wall) are ignored. (b) Glass: one glint. (c) Glass motion, frame 60: the glint is not visible, so the highest surface is a lower one (80.5 mm). This is the one-sided failure that Chapter 6 repairs. (d) Per-frame error over all 8 paper recordings for three aggregation rules.*

| Aggregation rule (paper, per frame) | Bias | SD | MAE |
|---|---|---|---|
| maximum $H_z$ | +4.7 mm | 3.0 | 4.8 |
| median of the top 3 in the cluster | +2.6 | 3.2 | 2.8 |
| **median of the whole cluster (default)** | **+0.4** | 3.4 | **1.7** |

**Why 8 mm.** The window should include every zone that sees the rim but exclude the next surface down. Rim zones scatter by about ±3–4 mm per frame: timing noise plus the zone-angle error of §5.7. So 8 mm is about 2σ. The next surfaces below a paper rim sit ≥ 5–10 mm lower: inner-wall blends at 90–92 mm.

**Nested selection.** `scripts/12_fsb_loro.py` re-selected `agree_mm` ∈ {4, 6, 8, 12} and `top_k` ∈ {1, 3, whole cluster} inside each LORO fold, by the MAE of the 1 s upper-quantile output on the training recordings. Results:
- The default (8 mm, whole cluster) was chosen in **15 of the 18 folds**; 12 mm in the other 3 (paper_static_00, paper_motion_00, paper_motion_02).
- The whole cluster won in every fold.

(The Study 2 report says "14 of 18"; `selection.json` gives 15.) The choice is stable, and the label-free default is what the report recommends.

**Why hands and interiors do not matter.**
- In the motion recordings, valid zones in rows 5–7 below 70 mm have heights of **23–66 mm** (5th–95th percentile): the hand and wrist.
- Inner walls, floors and cavity light are lower still, or fail `ok_onset`.

All are below the rim, so the highest-cluster rule ignores them.

**The other side of the coin.** Since `min_support = 1`, a **single** spurious zone more than 8 mm above the rim becomes the frame's answer. In glass_motion_00, frames 31, 32 and 34 read 110.5–111.0 mm (zone (5,4), true 103). Across the cup recordings, 0–8 % of present frames exceed the reported output by > 5 mm. Upward outliers are rarer than downward ones but not absent. The temporal stage (§6.3) tolerates them only up to 25 % of a window.

### 5.10 Data structures

**Candidate indexing.** `np.argwhere(E > threshold)` on the `(N,R,C)` energy array gives an `(M,3)` integer array of (frame, row, col). Gathering `hist[f, r, c]` gives the `(M,18)` fit batch, and per-candidate calibration quantities (tray onset, template, $\cos\theta$, $o_z$) are gathered with the same index. Nothing else is stored per frame, so memory is $O(M\cdot B)$. Paper: $M\approx4600$ per 77-frame recording.

**`zone_fits` DataFrame** (one row per candidate; `FSBEstimator.last_zone_fits`):

| Column | Meaning |
|---|---|
| `frame`, `row`, `col` | candidate index |
| `E` | pre-tray energy $E_z$ |
| `s1`, `a1` | early-pulse onset (bins) and amplitude |
| `s2`, `a2` | tray-depth pulse onset and amplitude |
| `g`, `c` | template gain, pedestal |
| `chi2` | weighted residual sum of the fit (not used for validation) |
| `s1_init` | initial onset guess |
| `range_mm` | slant range of $s_1$ |
| `H_z` | per-zone height |
| `ok_amp`, `ok_onset`, `ok_height` | individual checks |
| `valid` | conjunction of the three checks |

**`FSBEstimator.predict` output** (one row per frame):

| Column | Meaning |
|---|---|
| `recording`, `frame`, `t` | frame identity |
| `H_fit` | cluster median (NaN if no valid zone) |
| `support` | cluster size |
| `early_amp` | largest $a_1$ in the cluster |
| `n_early_zones` | number of valid zones |
| `present` | `H_fit` is finite |
| `H_hat` | `H_fit`, or 0 |

**Zone "fates"** ([`viewer/pipeline.py`](../src/cupheight/viewer/pipeline.py)) summarise how far each zone got. They are ordered, so `fate ≥ FATE_CLUSTER` selects the cluster:

| Code | Name | Meaning |
|---|---|---|
| 0 | far | looks past the tray; excluded from presence; no early energy |
| 1 | quiet | matches the empty scene |
| 2 | changed | χ² > 8 (counts for presence) but no early energy |
| 3 | rejected | fitted, failed a validity check |
| 4 | lower surface | valid, below the rim cluster |
| 5 | rim cluster | within `agree_mm` of the highest |
| 6 | highest | the top zone |

![Zone fates](figures/guide_zone_fates.png)

*Figure 5.6 — Zone fates for one frame each of paper static, glass static and glass motion, with valid $H_z$ printed. The glass frames show how much of the scene is "changed" (χ²) without carrying any early light. Glass is detected through redistributed tray light; its height comes from one zone.*

### 5.11 Error budget

**Random error per zone and frame.** The Cramér–Rao bound (CRB) for $s_1$ under the five-parameter model $(a_1,s_1,a_2,s_2,c)$ and the calibrated noise model (computed in `16_guide_figures.py` for $\Delta s=2.7$, i.e. $H\approx100$ mm) gives:

| $a_1$ (counts) | 3 | 5 | 10 | 30 | 100 | 300 |
|---|---|---|---|---|---|---|
| CRB $\sigma_{H}$ (mm), tray $a_2$ = 10 | 8.2 | 5.9 | 3.8 | 1.9 | 0.95 | 0.52 |
| CRB $\sigma_{H}$ (mm), tray $a_2$ = 100 | 9.2 | 6.7 | 4.4 | 2.3 | 1.09 | 0.57 |

![Timing precision](figures/guide_timing_precision.png)

*Figure 5.7 — Robust per-zone scatter of $H_z$ over static recordings vs the zone's median early amplitude, with the CRB. At low amplitude the measurements follow the bound. Above $a_1\approx50$ they level off at about 1–2 mm: a floor from model mismatch (blended surfaces, IRF shape) and real micro-motion, not photon noise.*

Typical glass glints have $a_1$ = 13–78, so one glint gives 1–3.5 mm per frame. A paper cluster of ~8 rim zones with $a_1\approx80$–$200$ gives about 1 mm after the median.

**Systematic terms.**

| Source | Size | Sign / behaviour | Notes |
|---|---|---|---|
| Per-zone onset offsets $o_z$ | 0.069 bins RMS (2.6 mm) in rows 1–4; **unknown** (set to 0) in rows 0 and 5–7 | per zone, fixed | glass glints mostly appear in rows 0 and 5, exactly where offsets are uncalibrated |
| Zone-centre angle (§5.7) | ±0.4 to ±4.7 mm per zone | zero-mean over positions | larger in outer zones |
| Tray tilt ignored | ±3.5 mm over ±50 mm offset (if physical) | depends on position | +1.6 mm for a row-5 glint ($y\approx+23$ mm) |
| Anchor $D$ | ≲ 0.25 mm per 5 mm error | — | cancels to first order (§3.3) |
| Glint point vs rim top | ≤ 0.15 mm | low | negligible |
| Template effect on row-5 glints | +0.3 to +2.7 mm vs no template | high | median of per-zone readings over 4 glass statics |
| Range walk (pile-up) | not separable here | bright → early → high | Study 1 physics fit read +5.5 mm high on paper; FSB with walk correction did not improve |
| **Leading-edge blending** | ≈ 0 at H ≤ 120 mm; **−2 to −9 mm at H = 140–180 mm** (simulation) | **low** | the dominant cause of the tall-vessel bias, see below |

**Where the tall-vessel bias really comes from.** The Study 2 report attributes FSB's low reading for tall vessels (simulation slope 0.84–0.94; −2 to −8 mm at ≥ 120 mm) to the zone-centre angle approximation. A decomposition with noiseless simulator frames (`fig_tall_bias` in the figure script; Figure 5.8) does **not** support that explanation:

| H (mm) | FSB error | angle term | tilt term | blending (fit − geometry) |
|---|---|---|---|---|
| 40 | +1.5 | +0.4 | +1.2 | +0.1 |
| 80 | +1.7 | +0.1 | +1.7 | −0.2 |
| 100 | +0.9 | +0.2 | +1.3 | −0.3 |
| 120 | +0.6 | 0.0 | +1.7 | −0.7 |
| 140 | −1.7 | +0.2 | +1.5 | −2.8 |
| 160 | −1.2 | 0.0 | +1.5 | −2.2 |
| 180 | −6.9 | −0.3 | +1.7 | **−9.2** |

(Median over 20 random positions per height, highest glint zone, glass simulator without noise, hand or random glints.)

- The **angle term** is ≈ 0 at all heights.
- **Tilt** adds a constant ≈ +1.5 mm.
- The trend comes from **leading-edge blending**. For a tall vessel, the zones that see the rim look *into* the vessel at large angles. Their footprint contains a long strip of the far inner wall, whose light starts right at rim depth and continues deeper. The rim glint and this inner-wall/cavity light form one early "surface" extended in range. A single box-shaped pulse fitted to it places its onset *later* than the rim (Figure 5.8b: true onset 2.94 bins, fitted 3.53, i.e. 141.5 mm instead of 160).

The same mechanism explains why the rim-circle method reads 3–5 mm low on paper (§10). For real glass, the size of this effect depends on how much light really comes from the inner wall, and the simulator models that light only phenomenologically. **The direction of the bias is robust; its size for real tall vessels is unknown.**

![Tall-vessel bias](figures/guide_tall_vessel_bias.png)

*Figure 5.8 — (a) Decomposition of the noiseless FSB error for simulated glass vs height. (b) A simulated 160 mm mug, zone (6,1): rim glint (red) and inner-wall/cavity light (orange) form one early pulse. The fitted onset (dashed) is 0.6 bins after the true rim onset (green).*

**What explains the +3 mm on static glass?** Real data cannot decide; the candidates, all of the right sign, are:
- tray tilt (+1.6 mm for row-5 glints, if the fitted tilt is physical);
- the template's +0.3 to +2.7 mm effect on row-5 glints;
- the uncalibrated row-5 offsets (±3.7 mm per 0.1 bin).

Multi-height captures (report §8) would separate them.

### 5.12 Computational cost

All numbers are measured by the figure script on the development machine (RTX 6000 Ada; CPU path for comparison).

| Recording | Fits per frame | GPU (ms/frame) | CPU (ms/frame) |
|---|---|---|---|
| paper_static_00 | 59.8 | 7.2 | 34.9 |
| glass_static_00 | 2.0 | 7.0 | 3.8 |

- **GPU time is flat** (latency-bound: about 60 LBFGS iterations of small kernels). CPU time scales with the number of fits.
- The pipeline outside the fits (χ², energies, aggregation, temporal window) costs well under 1 ms per frame.
- At 15 Hz, both paths run in real time on this hardware.
- The worst case is a bright opaque vessel (≈ 60 fits): about 4 × 10⁵ pulse evaluations per frame.

### 5.13 FSB: strengths and weaknesses

| Strengths | Weaknesses |
|---|---|
| **Material-agnostic:** responds to *any* extra early light, diffuse ring or specular glint | Needs at least one rim-height surface: a glass placement with no visible glint gives "uncertain" or a lower height |
| **Label-free:** only empty-tray calibration; no height offset anywhere | Inherits every calibration weakness: offsets unknown in rows 0/5, tilt ignored, template must match the installation |
| **Physically interpretable:** every zone has a fate, a fit and a height (viewer) | **Short vessels:** detection floor ≈ 22 mm in most zones, but 44–49 mm in the six centre zones and up to ~100 mm in row 0 (§5.6) |
| **Robust to hands, interiors and multipath:** they are lower than the rim | **Anything above the rim** (handle top, hand over the cup, lid, spoon) becomes the answer; `min_support = 1` offers no protection |
| **One-sided failure mode** (mostly low), which a simple temporal rule repairs | **Tall vessels read low** in simulation (−2 to −9 mm at ≥ 140 mm, leading-edge blending) |
| Cheap: ≈ 7 ms/frame GPU, 4–35 ms/frame CPU | Batched LBFGS couples the per-zone fits; no per-zone uncertainty or fit-quality check (`chi2` unused) |
| Few, meaningful parameters; the defaults were stable under nested selection | Row-0 glints read 13–19 mm low even with the template; harmless only if another glint is visible |
| | Real-data validation at one height per material only |

---

## 6. From frames to a reported height: gating and the upper quantile

### 6.1 The gate

The pipeline ([`viewer/pipeline.run_pipeline`](../src/cupheight/viewer/pipeline.py), identical to `12_fsb_loro.py`) combines the two detectors:

$$
\texttt{present}_f = \texttt{fsb\_found}_f \wedge \texttt{occupied}_f,\qquad
\hat H_f = \begin{cases}H_{\text{fit},f} & \text{present}\\ 0 & \text{otherwise.}\end{cases}
$$

Why require both?
- **FSB alone cannot say "no vessel":** it only says "no rim-height surface found".
- **Presence alone cannot give a height.**
- **The conjunction is also a safety net.** An early-light artefact on an otherwise unchanged tray (template drift in row 0, for example) cannot produce a height unless at least three zones also changed significantly. On the recorded empty data FSB never fired anyway (0 candidates in every empty frame), so the safety net was never needed. It costs nothing.

### 6.2 The failure model that motivates the temporal rule

Per frame, FSB has three kinds of outcome:

| Outcome | Cause | Frequency in this data |
|---|---|---|
| **correct** ($\approx H\pm\sigma$) | rim visible | most frames |
| **low** (a lower surface, or no surface) | glass glint not visible in this frame (motion, hand shadow, noise below the gate); rim hidden by a hand | glass motion: per-frame bias −3.9 mm, P95 \|error\| 20 mm |
| **high** (> rim + 5 mm) | a single spurious zone above the rim | 0–8 % of present frames per recording |

The asymmetry is the key point: **low outcomes dominate**. The estimator chases the highest surface. Losing the true highest surface can only leave lower ones, while a spurious higher surface needs an actual artefact.

### 6.3 The rolling upper quantile

**Definition** ([`tracking.upper_quantile_track`](../src/cupheight/tracking.py)). For frame $i$:

1. **Window:** $\mathcal W_i = \{j : t_i - 1\,\text{s} < t_j \le t_i\}$, about 15–16 frames at 15 Hz.
2. **Present set:** $\mathcal W^+_i = \{j\in\mathcal W_i : \texttt{present}_j\}$.
3. **Abstain** (NaN) if $|\mathcal W^+_i| < 0.5\,|\mathcal W_i|$ or $|\mathcal W^+_i| < 2$.
4. **Otherwise:** $H^{uq}_i = Q_{0.75}\big(\{\hat H_j\}_{j\in\mathcal W^+_i}\big)$, using NumPy's linear-interpolation quantile.

The function also records `uq_iqr`, the window's inter-quartile range. An optional `max_iqr_mm` gate exists but is off (`None`) in the recommended configuration.

**Why the 75th percentile works: a small robustness calculation.** Suppose a fraction $\varepsilon$ of the window's heights are **low outliers**, all below every good height, and the rest are good heights with distribution $G$. Then the $q$-quantile of the mixture is a quantile of the good frames alone:

$$
Q_q(\text{window}) = Q_{q'}(G),\qquad q'=\frac{q-\varepsilon}{1-\varepsilon}\quad(\varepsilon<q).
$$

With $q=0.75$:

| Low-outlier fraction $\varepsilon$ | 0 | 0.25 | 0.375 | 0.5 | 0.67 | ≥ 0.75 |
|---|---|---|---|---|---|---|
| Effective quantile $q'$ of the good frames | 0.75 | 0.67 | 0.60 | 0.50 | 0.25 | breakdown (an outlier) |

Up to half the window can be missed glints and the output is still the **median** of the good frames.

For **high** outliers (fraction $\eta$), $q' = q/(1-\eta)$, which breaks down at $\eta \ge 1-q = 25\,\%$. The robustness is deliberately **asymmetric**, matched to the asymmetric failure model.

**The price: a small upward bias.** With no outliers, the output is the 75th percentile of the good frames. For Gaussian per-frame scatter $\sigma$, that is $H + 0.674\sigma$. The real data show this trade clearly:

| Subset | Per-frame bias | Upper-quantile bias | Change |
|---|---|---|---|
| paper static | +1.0 | +1.3 | +0.3 (price paid, no gain) |
| paper motion | −0.2 | +0.6 | +0.8 (price) but MAE 2.0 → 0.9 |
| glass static | +2.0 | +3.0 | +1.0 (price) |
| glass motion | **−3.9** | **0.0** | drop-outs removed: MAE 5.1 → 1.4 |

**Latency is asymmetric too.** When a taller vessel replaces a shorter one, the new heights act as high outliers, so the output follows once they fill more than 25 % of the window: about 0.25 s. When a shorter vessel replaces a taller one, the old heights must fall below 25 % of the window: about 0.75 s. In practice, removing a vessel first drops presence, and the window then abstains.

![Temporal](figures/guide_temporal.png)

*Figure 6.1 — Per-frame heights (blue; red triangles: > 8 mm below the output), the reported 1 s upper quantile (black) and the settled estimate (green) for one glass and one paper motion recording. Right: the window ending at glass_motion_00 frame 60. 6 of 16 heights are drop-outs (67–93 mm); the 75th percentile (102.2) stays at the good heights, while the mean (94.8) does not. Around t = 4.4–4.6 s more than 75 % of a window is low, and the output dips to 93.5 mm: the breakdown point in action.*

### 6.4 The reported output and abstention

$$
\texttt{H\_out}_i = \begin{cases}H^{uq}_i & \text{if } H^{uq}_i \text{ is finite and frame } i \text{ is present}\\ \text{"no vessel"} & \text{if not occupied}\\ \text{"height uncertain"} & \text{otherwise.}\end{cases}
$$

- The current frame must itself be present. This prevents reporting a stale window right after the vessel is lifted.
- On the LORO data, the upper-quantile output abstains on about **1 %** of cup frames, essentially the first frame of each recording, where fewer than 2 frames are present.
- The report additionally recommends reporting "height uncertain" while the 1 s window is not yet full. The viewer flags this, but the metrics did not enforce it.

### 6.5 The alternative: the settled estimate

[`tracking.settled_estimate`](../src/cupheight/tracking.py) uses a 0.5 s window and emits the median only if:
- **all** frames in the window are present;
- the window's IQR is < 3 mm;
- (optionally) a tracked position moved < 5 mm. This rule is not used here: `pos_cols = None`.

If no frame in the window is present, it reports 0 ("no cup").

| | Paper static | Paper motion | Glass static | Glass motion |
|---|---|---|---|---|
| Settled: bias / MAE (abstain) | +0.3 / 0.7 (11 %) | −0.7 / 0.9 (23 %) | +3.0 / 3.1 (21 %) | −0.6 / 1.0 (55 %) |
| Upper quantile: bias / MAE (abstain) | +1.3 / 1.3 (1 %) | +0.6 / 0.9 (1 %) | +3.0 / 3.1 (1 %) | 0.0 / 1.4 (1 %) |

The settled estimate is slightly more accurate when it speaks, because it has no quantile bias. But it is silent in up to 55 % of frames, because any drop-out or spread in the window vetoes it. The upper quantile is recommended because it nearly always answers.

### 6.6 Why not a Kalman filter?

The Study 1 code includes a 1-D random-walk Kalman filter with innovation gating ([`tracking.kalman_track`](../src/cupheight/tracking.py)). It is not part of the recommended pipeline; its behaviour on Study 2 data was not evaluated. The design argument is that a Kalman filter models **symmetric Gaussian** measurement noise and converges to the conditional *mean*:

- Large drop-outs (> 4σ) would be gated out.
- Moderate ones (5–15 mm low, common for glass) pass the gate and pull the estimate down.

The upper quantile encodes the actual, asymmetric failure model directly, with no tuning beyond $q$ and the window.

### 6.7 Strengths and weaknesses of the temporal stage

| Strengths | Weaknesses |
|---|---|
| Matches the one-sided failure model; tolerates up to ~50 % drop-outs with little effect | Upward bias of ≈ 0.67σ per frame when there are no drop-outs |
| No parameters beyond window, $q$ and present fraction | Tolerates only 25 % high outliers (spurious surfaces above the rim) |
| Nearly always answers (≈ 1 % abstention) | 1 s window means ≈ 0.25–0.75 s latency (asymmetric); unsuited to fast height changes |
| Trivial to implement in a ring buffer | Can still break down: glass_motion_00 at t ≈ 4.5 s dips 10 mm low |

---

## 7. Worked examples with real numbers

All numbers below come from `experiments/20261209_guide/guide_numbers.json`. The calibration and references are exactly as in LORO: both empty recordings for these cup recordings.

### 7.1 Example A — paper cup, static (`paper_static_00`, frame 40, t = 2.651 s, truth 99 mm)

| Step | Computation | Result |
|---|---|---|
| Presence | 50 of 51 non-far zones have $\chi^2_r>8$ (median $\chi^2_r$ = 6592) | **occupied** |
| Gate | zones with $E_z>\tau_z$ | **60 candidates** |
| Fits | 60 two-pulse fits | 51 valid, 9 rejected |
| Rejections | (0,4) $H_z$ = 121 and (1,3) $H_z$ = 222: $a_1$ = 1.2 and 0.7 < 3. Six zones — interior (2,2), (2,3), (3,2), (3,3) and (5,7), (6,6) — have their onset within 0.6 bins of the tray (three also $H_z$ < 15). (7,1): $a_1$ < 3 | — |
| Top zone (5,4) | $s_1$ = 4.447 (tray onset 7.196), $a_1$ = 81.1; $r=(4.447-0.379)\times37.5348$ = 152.68 mm; $H_z$ = 252.5 − 152.68 × 0.98686 | **101.8 mm** |
| Cluster [93.8, 101.8] | (5,4) 101.8 · (3,5) 99.5 · (5,2) 99.3 · (4,0) 98.9 · (5,3) 96.6 · (4,5) 96.3 · (5,1) 96.2 · (0,0) 96.2 | support 8 |
| Frame height | median of 8 = (98.93 + 96.59)/2 | $H_{\text{fit}}$ = **97.8 mm** |
| Window | 16 frames in (1.651, 2.651] s, all present; heights 96.5–100.7 | $Q_{0.75}$ = **98.7 mm** |
| Output | | **98.7 mm** (error −0.3). Settled: 98.3 |

The two amplitude rejections are a lesson in themselves. Without `min_amp`, zone (0,4), a 1-count wiggle in row 0, would have read 121 mm and become the frame's answer.

### 7.2 Example B — glass mug, static (`glass_static_00`, frame 40, t = 2.654 s, truth 103 mm)

| Step | Computation | Result |
|---|---|---|
| Presence | 32 changed zones (median $\chi^2_r$ = 13.6): the redistributed tray light | **occupied** |
| Gate | (5,2): $E$ = 8.07; (5,3): $E$ = 24.27 (both thresholds 1.5) | **2 candidates** |
| Fit (5,3) | $s_1$ = 4.351, $a_1$ = 13.0; $s_2$ = 8.89, $a_2$ = 10.7, $g$ = 1.41; $r$ = 149.06 mm; $H_z$ = 252.5 − 149.06 × 0.98686 | **105.4 mm** (the near-side rim glint) |
| Fit (5,2) | $s_1$ = 5.222, $a_1$ = 6.7; $r$ = 181.8 mm | 75.0 mm (a lower surface) |
| Cluster [97.4, 105.4] | only (5,3) | support 1, $H_{\text{fit}}$ = **105.4 mm** |
| Window | 16 present; heights 96.0–107.0 | $Q_{0.75}$ = **105.4**, median 104.0 |
| Output | | **105.4 mm** (error +2.4). Settled abstains: IQR > 3 mm |

With a single glint of 13 counts, the per-frame scatter is about 3 mm (CRB ≈ 3.2 mm), so the 75th percentile sits about 1.4 mm above the median.

### 7.3 Example C — glass mug with hand, glint missed (`glass_motion_00`, frame 60, t = 3.971 s, truth 103 mm)

| Step | Computation | Result |
|---|---|---|
| Presence | 38 changed zones | **occupied** |
| Gate | hand + vessel | 16 candidates, 13 valid |
| Valid heights | 80.5 (5,3) · 60.6 (5,4) · 57.9 (5,2) · 51.7 · 43.6 · 42.7 · 39.7 · 39.7 · 36.5 · 34.4 · 34.2 · 29.3 · 22.3 | no glint at ~103 in this frame |
| Frame height | highest cluster = {80.5} | $H_{\text{fit}}$ = **80.5 mm** (error −22.5) |
| Window | 16 present: 10 good (100.7–104.7), 6 low (67.5, 78.3, 80.5, 82.9, 90.8, 93.3); $\varepsilon$ = 0.375, so $q'$ = (0.75 − 0.375)/(1 − 0.375) = 0.60 of the good frames | $Q_{0.75}$ = **102.2 mm** |
| Output | | **102.2 mm** (error −0.8). Median 101.7; the mean would be 94.8 |

This frame shows the whole design in one step: a per-frame error of −22.5 mm becomes −0.8 mm. The hand zones (22–61 mm) never had a chance to matter.

---

## 8. Evaluation and achieved accuracy

### 8.1 Protocol

- **Leave-one-recording-out (LORO):** every recording is held out once. Adjacent frames are near-duplicates, so frames are never split randomly.
- **Calibration:** empty recordings are evaluated with references and thresholds from the *other* empty recording. Cup recordings use both empties.
- **No height labels are used by the estimator.** The only label-informed choice is the nested selection of two robustness settings, made on training folds only, which did not change the default (§5.9).
- **Metrics:** signed bias, MAE, RMSE, P95 |error|, within-recording SD, abstain rate and empty-tray false-positive rate, split by material and static/motion. Bootstrap CIs over recordings are in [metrics_table_study2.md](metrics_table_study2.md).

### 8.2 Results (recommended output: FSB + χ² gate + 1 s upper quantile)

| Subset | Bias | MAE | RMSE | P95 \|e\| | Abstain |
|---|---|---|---|---|---|
| Paper static (4 rec.) | +1.30 | 1.34 | 2.11 | 4.82 | 1 % |
| Paper motion (4) | +0.60 | 0.91 | 1.11 | 2.23 | 1 % |
| Glass static (4) | +2.99 | 3.11 | 3.40 | 5.21 | 1 % |
| Glass motion (4) | +0.03 | 1.40 | 2.15 | 4.28 | 1 % |
| Empty tray (2) | — | — | — | — | false positives **0 %** |

Per-recording medians of the reported output:

| | Static | Motion |
|---|---|---|
| Paper (99 mm) | 99.0–102.7 mm | 99.5–100.1 mm |
| Glass (103 mm) | 104.4–108.0 mm | 102.4–104.0 mm |

### 8.3 Simulation: height sensitivity

`14_sensitivity_study2.py` ran 8 heights × 10 positions × 2 materials, half with hand clutter, and 15 noise realisations per geometry. Median error of the 1 s upper quantile (mm):

| H (mm) | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 |
|---|---|---|---|---|---|---|---|---|
| Glass | −0.4 | +1.2 | 0.0 | +1.6 | −2.3 | −2.0 | −4.3 | −7.6 |
| Paper | +3.7 | +1.6 | +0.7 | +0.4 | −2.4 | −3.3 | −3.2 | −6.9 |

The slope is 0.84–0.94. FSB is unbiased near the real 99–103 mm vessels and reads low for tall ones, mainly through leading-edge blending (§5.11). At 40 mm on glass, a rim surface was found in only 79 % of frames (§5.6). In 5 % of synthetic static glass geometries no glint was drawn at all.

### 8.4 How to read these numbers

1. **One height per material.** "MAE 1–3 mm" means the *offset* at ~100 mm is small. It does not demonstrate that 60 mm or 150 mm vessels read correctly on real hardware.
2. **The 4 mm label difference between paper (99) and glass (103) is not a sensitivity test.** It is confounded with material.
3. **Glass static is the weakest subset** (+3 mm). Its likely contributors are listed in §5.11, and none has been isolated.
4. **Only four glass placements.** All four showed a near-side glint. How often a real placement shows no glint is unknown.

---

## 9. Strengths, weaknesses and a failure catalogue

### 9.1 The system in one table

| | Strengths | Weaknesses |
|---|---|---|
| **Physics** | Uses the one region of the histogram that is clean (pre-tray bins) and the one fact that holds for every vessel (the rim is the highest surface) | Needs *some* early light from the rim; cannot see what it cannot illuminate (missing glints) |
| **Generalisation** | Same code and parameters for opaque and clear vessels; no material switch; no training data | Validated at one height per material and on one installation |
| **Labels** | Label-free; no offsets; defaults stable under nested LORO | Systematic offsets of a few mm (glass static +3) cannot be calibrated away without labels |
| **Robustness** | Hands, interiors and multipath are lower surfaces, so they are ignored; 0 % empty-tray false positives | Anything *above* the rim wins; presence fires on any change |
| **Explainability** | Every number traceable to a zone, a fit and a rule (FSB Explorer viewer) | — |
| **Cost** | ≈ 60 tiny fits per frame worst case; real time on GPU and CPU | The batched LBFGS implementation is not embedded-ready (§5.5) |

### 9.2 Failure catalogue

| # | Situation | What FSB does | Output | Evidence | Mitigation |
|---|---|---|---|---|---|
| F1 | Glass placement with **no visible glint** (glints outside the FoV, rim not rounded, glint below the gate) | finds a lower surface or none | low height or "uncertain" | 0 of 4 real placements; 5 % of synthetic geometries | report "uncertain" when support = 1 with low $a_1$ *(untested)*; glass placement survey (report §8.2) |
| F2 | Glass row-0 glint only | row-0 glints read 13–19 mm low | low | 3 real zone series | prefer non-row-0 glints; calibrate offsets in row 0 |
| F3 | **Short vessel** | onset too close to the tray, or no pre-tray energy | "uncertain" | detection floor ≈ 22 mm (most zones), 44–49 mm (centre zones), up to ~100 mm (row 0); sim: 79 % found at 40 mm | lower `pre_frac`/`onset_margin` with care; longer integration |
| F4 | **Tall vessel** (≥ 140 mm) | early pulse blends rim with inner wall | reads low by 2–9 mm (sim) | simulation only | a blended-edge model or an empirical correction from multi-height captures |
| F5 | **Handle top above the rim**, lid, straw, spoon | it is the highest surface | high | not in data | support/shape plausibility; rim-circle cross-check |
| F6 | Hand or finger **over** the rim | the hand is the highest surface | high, if > 25 % of the window | not observed (hands were below rim height) | — |
| F7 | **Hand alone**, no vessel | presence fires; FSB finds hand surfaces (23–66 mm) | a plausible but wrong height | **untested**, no hand-only captures | hand-only captures (report §8.5); require a rim-like pattern |
| F8 | Vessel at the **edge of the FoV** | rim partly outside; remaining rim zones at large angles | fewer zones; blending; possible F1 | motion recordings sweep the cup by ~60–105 mm | — |
| F9 | Vessel centred **under the sensor** | glass shows a full glint ring | better (more support) | geometry (§5.2) | — |
| F10 | **Empty-scene change** (tray swapped, dirt, puddle, recess modified) | χ² fires; template mismatch can create early "energy" in row 0 | false "occupied"; possible false height | thresholds from one session | re-capture the empty scene; monitor χ² on frames reported "no vessel" |
| F11 | **Sensor configuration change** (`start_bin`, bins, integration) | calibration invalid | anything | the viewer warns on config mismatch | rebuild calibration |
| F12 | Temperature, ambient light, other glass types, coloured or frosted vessels, liquid in the vessel | unknown | — | out of scope (44–45 °C only) | dedicated captures |

---

## 10. Methods that were tried and rejected

| Method | Idea | Result (MAE or bias, mm) | Why it failed | Lesson |
|---|---|---|---|---|
| **B0** constant 101 mm | always answer the mean label | 2.0 everywhere, **100 % false positives** | carries no information | always report B0: a single-height dataset rewards constants |
| **B1** standard ranging | tray minus nearest valid distance | paper 21 / 32; glass abstains / 50 | mixed pixels; one target per zone | on-chip ranging is the wrong observable |
| **B2** CNH leading edge vs baseline (CFD 30 %) | timing shift of the first edge | paper 18 / 8; glass abstains / 30 | an edge-crossing *threshold* is biased by mixtures and amplitude | fit the edge with the IRF instead (FSB) |
| Study 1 **physics fit** (anchored on paper) | full differentiable cup forward model, 64 zones jointly | paper 1.7 / 2.1; glass abstains / −62 | model is paper-specific; Study 1 presence misses glass | material-specific models do not transfer |
| Study 1 **sim-to-real CNN** (paper) | CNN trained on simulated paper frames | paper 0.6 / 0.8; glass −32 / −28 | never saw glass | — |
| **CNN v2** (paper + glass + empty simulation) | domain-randomised mixed-material training | paper 1.3 / 0.8; glass **+20.8 / +37.5** | the simulator reproduces glass *brightness*, not the cues the network uses; synthetic glass MAE was 3.3 | sim-to-real for glass needs real glass training data or a much better optical model |
| **Analysis-by-synthesis glass fit** | fit the glass forward model to all zones | self-calibrated H ≈ 47; anchored held-out 84 | likelihood dominated by through-glass light; height lives in a few counts in 1–2 zones; glint lobe hits its 0.5° bound | when information is sparse, a full-scene likelihood drowns it |
| **Rim-circle fit (C)** | force all detections onto one circle (1.17 M hypotheses) | static glass **1.0–1.2** (better); paper 3–5 low; tall glass (sim) 5–15 low | blended edges sit later than the earliest rim point; hand returns pull it down | a geometric prior helps only when the detections obey it |
| **FSB/rim-circle hybrid** | rim-circle for sparse support, FSB for dense | static glass 1.2; glass motion 2.5 | designed after seeing LORO results; inherits the tall-vessel failure | exploratory only |
| **Range-walk correction** | earlier onsets for brighter pulses | no improvement | the highest-cluster rule promotes the dimmer zones | — |
| **Footprint / angular size** (not built) | rim angular size vs height | 1 mm of H ≈ 0.02 zones vs ±0.2-zone edge uncertainty, i.e. ±10 mm | too weak a cue at 8×8 resolution | plausibility check at most |

*(Pairs are static / motion unless marked as bias. Sources: [final_report_study2.md](final_report_study2.md) and [final_report.md](final_report.md).)*

**The overarching lesson.** The simplest physics-informed estimator generalised across materials. The methods that model the whole scene (forward-model fits, CNNs) are more accurate *on the material they were built for* and fail on the other. FSB models only the one thing all vessels share: the first light above the tray, and the fact that the rim is highest.

---

## 11. Parameter reference and tuning guide

**Ground rules.** These are inherited from the project's methodology:
1. **Never tune a parameter that acts as a direct height offset.** All parameters below are robustness parameters.
2. Tune on **held-out** recordings, with nested LORO where labels are involved.
3. **Always re-check the empty-tray false-positive rate.**
4. The FSB Explorer viewer (`scripts/20_viewer.py`) flags any setting that differs from the report defaults.

### 11.1 `FSBConfig` ([`fsb.py`](../src/cupheight/fsb.py))

| Field | Default | Meaning | Raise it → | Lower it → | Notes / safe range |
|---|---|---|---|---|---|
| `pre_frac` | 0.02 | pre-tray bins: empty profile < this × its peak | more bins count as pre-tray, so short vessels become detectable, but empty-scene light leaks into $E_z$ | fewer bins; higher detection floor | 0.01–0.05; re-derive thresholds after changing |
| `min_pre_energy` | 1.5 | floor of the per-zone gate threshold | fewer candidates (weak glints lost) | more noise candidates (filtered later by `min_amp`) | 1–3 |
| `empty_k` | 3.0 | threshold = `empty_k` × max empty-frame energy | safer vs drift; loses weak glints in noisy zones | more sensitive; more false candidates | 2–5; needs ≥ 100 empty frames |
| `min_amp` | 3.0 | minimum early-pulse amplitude $a_1$ | rejects weak glints | admits noise fits (see the 121 mm zone in §7.1) | 2–5; timing σ ≈ 8 mm at $a_1$ = 3 |
| `onset_margin` | 0.6 bins | early onset must precede the tray onset by this | rejects short vessels (floor ≈ 37.5 × margin mm) | admits through-glass/floor light as "surfaces" | 0.4–1.0 |
| `h_min` | 15 mm | minimum plausible height | rejects short vessels | admits tray texture and objects on the tray | 10–25 |
| `h_max` | 230 mm | maximum plausible height | — | protects against absurd early light | > tallest vessel; < D |
| `agree_mm` | 8 mm | cluster window below the highest zone | more zones in the median; inner-wall blends creep in (low) | fewer zones; closer to the max (high) | 6–12 (nested LORO: 8 in 15/18 folds, 12 in 3) |
| `min_support` | 1 | minimum cluster size | protects against single spurious high zones (F5/F6) but **breaks glass** (usually 1 glint) | — | keep 1 for material-agnostic use |
| `single_zone_snr` | 0.0 | *declared but not used* by `fsb.py` | — | — | inert; a placeholder for an SNR test on single-zone clusters |
| `top_k` | 99 | median of the top-k heights in the cluster (99 = all) | — | towards the max (upward bias, §5.9) | keep the whole cluster |
| `use_template` | True | include $g\,T_z$ in the fit | — | row-0 glints drop a further 7–16 mm (to 71–84 mm; truth 103) | keep True |
| `walk_coef` | 0.0 | range-walk correction (bins per ln amplitude) | brighter zones read lower | — | 0 (label-free; did not help) |
| `walk_ref_amp` | 50 | reference amplitude for the walk term | — | — | only with `walk_coef` ≠ 0 |
| `device` | "cuda" | torch device for the fits | — | — | "cpu" works (§5.12) |

**Internal constants** (in code, not in the config): LBFGS `max_iter = 60`; weight floor 0.02; onset initialisation = first bin with residual > 0.5, minus 0.3; amplitude initialisation 0.3 × max; pedestal from bins 0–1.

### 11.2 `PresenceConfig` ([`presence.py`](../src/cupheight/presence.py))

| Field | Default | Meaning | Raise it → | Lower it → |
|---|---|---|---|---|
| `frac_sys` | 0.05 | fractional systematic term in the χ² variance | tolerant of tray drift; glass margin shrinks slowly | drift-sensitive |
| `zone_chi2` | 8.0 | per-zone reduced-χ² threshold | fewer changed zones | more sensitive |
| `min_zones` | 3 | changed zones needed for "occupied" | robust to single-zone flicker | — |
| `exclude_far` | True | ignore zones that look past the tray | — | hands in rows 6–7 would count |

The margin is wide (empty 0 vs glass ≥ 22 changed zones), so these parameters are not sensitive on this data. Re-check them after any change to the installation.

### 11.3 Temporal settings (`TemporalConfig` in [`viewer/pipeline.py`](../src/cupheight/viewer/pipeline.py); `tracking.py`)

| Field | Default | Meaning | Trade-off |
|---|---|---|---|
| `uq_window_s` | 1.0 s | upper-quantile window | longer: more robust, slower |
| `uq_q` | 0.75 | quantile | higher: more drop-out tolerance, more upward bias, less high-outlier tolerance ($1-q$) |
| `uq_min_frac` | 0.5 | minimum present fraction in the window | higher: more abstention |
| `max_iqr_mm` (function argument) | None | optional abstention on window spread | — |
| `settled_window_s` | 0.5 s | settled-estimate window | — |
| `settled_spread_mm` | 3.0 mm | settled IQR gate | lower: more abstention |

### 11.4 Re-calibrating for a new installation

1. Record ≥ 2 empty-tray captures (≥ 5 s each), ideally at different times and temperatures. Use the same sensor CONFIG as in operation.
2. Build the calibration with `build_sensor_calib(empties, noise_recs=empties)`. Check the diagnostics: IRF residual ≲ 1 %, radial onset RMS ≲ 0.1 bins.
3. Run `FSBEstimator.fit_empty_stats(empties)` for the thresholds.
4. Run the presence detector and FSB on each empty capture, using the *other* captures as references. Expect 0 changed zones and 0 candidates.
5. Optionally, record a vessel of known height to *check* (not tune) the offset.

---

## Appendix A — Pseudocode

```text
# ---------------- calibration (once per installation) ----------------
CALIBRATE(empty_recordings):
    bg      ← mean histogram per zone over all empty frames              # (R,C,B)
    tray    ← zones in rows 1–4 whose median std-range < 600 mm           # 32 zones
    far     ← zones whose median std-range ≥ 600 mm                       # rows 6–7
    irf, onset_z ← fit shared IRF + per-zone (onset, amp, offset) to bg[tray]
    D       ← median std-range of the 4 centre zones                      # 252.5 mm
    k0, gx, gy ← least squares: onset_z = k0 + mean_radial_range_z(D,gx,gy)/Δ
    o_z     ← residuals on tray zones, 0 elsewhere
    noise   ← fit var(m) = a·m + b·m² + c from frame differences
    T_z     ← bg − mean(bg[bins 0,1])                                     # template
    pre_z   ← { k : T_z[k] < 0.02 · max(T_z) }                            # pre-tray bins
    s_tray_z ← k0 + D/(Δ·cosθ_z) + o_z
    E_empty ← PRE_ENERGY(every empty frame)
    τ_z     ← max(1.5, 3 · max over frames of E_empty_z)

PRE_ENERGY(h):                                   # h: (R,C,B), one frame
    p_z ← mean(h_z[0], h_z[1])
    return Σ_{k ∈ pre_z} max(0, h_z[k] − p_z − T_z[k])

# ---------------- per frame ----------------
PROCESS_FRAME(h, t):
    # presence
    χ²_z ← mean_k (h_z[k] − bg_z[k])² / (noise.var(bg_z[k]) + var_empty_z[k] + (0.05·bg_z[k])² + 0.05)
    occupied ← count{ z ∉ far : χ²_z > 8 } ≥ 3

    # FSB
    E ← PRE_ENERGY(h)
    C ← { z : E_z > τ_z }                                            # candidates
    for z in C (batched):
        fit  h_z ≈ a1·P(s1) + a2·P(s2) + g·T_z + c   (a1,a2,g ≥ 0)
             weights 1/(noise.var(max(h_z,0)) + 0.02), LBFGS, 60 iterations
             init s1 = firstbin(h_z − p_z > 0.5) − 0.3, s2 = s_tray_z, g = 1
        r_z ← (s1 − o_z − k0)·Δ
        H_z ← D − r_z·cosθ_z
        valid_z ← a1 ≥ 3  and  s1 < s_tray_z − 0.6  and  15 ≤ H_z ≤ 230
    V ← { H_z : valid_z }
    if V empty: H_fit ← NaN
    else:       H_fit ← median{ H ∈ V : H ≥ max(V) − 8 }

    present ← (H_fit is finite) and occupied
    push (t, present, H_fit) into ring buffer

    # temporal
    W  ← buffer entries with t − 1 s < t_j ≤ t
    W+ ← entries of W that are present
    if not occupied:                                  return "no vessel"
    if not present or |W+| < max(2, 0.5·|W|):          return "height uncertain"
    return quantile_0.75({ H_fit_j : j ∈ W+ })
```

---

## Appendix B — Code map

| Concept | Function / class | Chapter |
|---|---|---|
| CNH decoding, `Recording` | `io.decode_cnh`, `io.Recording`, `io.load_recording`, `io.load_recording_file` | 2 |
| Zone geometry | `geometry.zone_center_dirs`, `zone_tan_edges`, `zone_sub_rays`, `plane_range` | 2.1, 3.3 |
| IRF model | `pulse.IRFParams`, `kernel_cdf`, `emg_cdf`, `pulse`, `binned_pulse` | 3.2 |
| IRF fit | `calib.fit_irf`, `calib.fit_onsets` | 3.2 |
| Range calibration | `calib.zone_mean_tray_range`, `calib.fit_range_calib` | 3.3 |
| Noise model | `calib.NoiseModel`, `calib.fit_noise_model` | 3.4 |
| Calibration container | `calib.SensorCalib`, `calib.build_sensor_calib` | 3.5–3.6 |
| Presence | `presence.PresenceConfig`, `PresenceDetector.zone_chi2`, `.predict` | 4 |
| Pre-tray mask | `fsb.pre_tray_mask` | 5.3 |
| Energy gate, thresholds | `FSBEstimator.pre_energy`, `.fit_empty_stats` | 5.4 |
| Two-pulse fit | `fsb.fit_two_pulse` | 5.5 |
| Height conversion, validity | `FSBEstimator.zone_fits` | 5.7–5.8 |
| Highest cluster | `FSBEstimator.aggregate` (+ `viewer.pipeline._cluster_membership`) | 5.9 |
| Full pipeline, fates, references | `viewer.pipeline.run_pipeline`, `resolve_references`, `FATE_*` | 5.10, 6 |
| Upper quantile, settled, Kalman | `tracking.upper_quantile_track`, `settled_estimate`, `kalman_track` | 6 |
| Per-frame explanation (viewer) | `viewer.explain.frame_steps`, `zone_html` | — |
| LORO evaluation | `scripts/12_fsb_loro.py`, `scripts/15_evaluate_study2.py`, `evaluate.evaluate` | 8 |
| Sensitivity simulation | `scripts/14_sensitivity_study2.py`, `synth.render_glass`, `glass_model.GlassForwardModel` | 8.3, 5.11 |
| This guide's figures and numbers | `scripts/16_guide_figures.py` | all |

---

## Appendix C — Reproduction

```bash
PY=/home/tony/venv/py312/bin/python
$PY scripts/12_fsb_loro.py            # FSB LORO predictions + nested selection
$PY scripts/14_sensitivity_study2.py  # synthetic height sweep
$PY scripts/15_evaluate_study2.py     # metrics table, traces
$PY scripts/16_guide_figures.py       # figures/guide_*.png + experiments/<date>_guide/guide_numbers.json
/home/tony/venv/pyqt6/bin/python scripts/20_viewer.py   # FSB Explorer GUI (per-frame, per-zone inspection)
```

**Rendering this document.** VS Code's Markdown preview and GitHub render the math and the Mermaid diagram directly. For a PDF:

```bash
pandoc reports/algorithm_guide_study2.md -o algorithm_guide_study2.pdf \
       --resource-path=reports --pdf-engine=xelatex -V geometry:margin=2cm
```

Add a Mermaid filter (e.g. `mermaid-filter`) for the pipeline diagram in §1.4.

---

## Appendix D — Glossary

| Term | Meaning |
|---|---|
| **CNH** | compact normalised histogram: ST's per-zone, ambient-subtracted time histogram (here 18 bins × 37.5 mm) |
| **dToF** | direct time of flight: timing individual photon returns of a pulsed laser |
| **IRF** | instrument response function: the histogram a single flat surface produces |
| **onset** $s$ | bin coordinate where a return's box begins |
| **pre-tray bins** | bins that are dark in the empty scene (< 2 % of peak) |
| **template** | a zone's pedestal-free empty-scene histogram, used as a fit component |
| **candidate** | a (frame, zone) whose pre-tray energy exceeds its threshold, and so is fitted |
| **glint** | a specular return from the rim lip, at the two meridian points (§5.2) |
| **meridian (nadir–axis)** | the vertical plane through the sensor's nadir and the vessel axis |
| **rim cluster** | valid zones within `agree_mm` of the highest valid zone |
| **support** | the number of zones in the rim cluster |
| **present / occupied** | FSB found a surface ∧ χ² says the scene changed / χ² only |
| **upper quantile (upper_q_1s)** | 75th percentile of present-frame heights over the trailing 1 s |
| **settled** | 0.5 s median emitted only when all frames are present and the IQR is < 3 mm |
| **LORO** | leave-one-recording-out cross-validation |
| **leading-edge blending** | a range-extended early surface (rim + inner wall) fitted as one pulse, which places the onset late |
| **far zones** | zones that look past the tray (rows 6–7, ~1075 mm) |
| **mixed pixel** | a zone whose footprint contains several surfaces at different ranges |

---

## Appendix E — References

1. ST UM3183, *Getting started with the VL53L7CH/VL53L8CH time-of-flight sensor AI enabler*: CNH definition, aggregation, sharpener. [Link](https://www.st.com/resource/en/user_manual/um3183-getting-started-with-the-vl53l8ch-time-of-flight-sensor-ai-enabler-stmicroelectronics.pdf); local copy in `docs/`.
2. [VL53L8CH CNH ZMQ-V2 Client Protocol Reference](../docs/VL53L8CH_CNH_ZMQ_V2_Client_Protocol_Reference.md): the recording format.
3. C. Sifferman et al., *Unlocking the Performance of Proximity Sensors by Utilizing Transient Histograms*, 2023. [arXiv:2308.13473](https://arxiv.org/abs/2308.13473)
4. C. Sifferman et al., *Using a Distance Sensor to Detect Deviations in a Planar Surface*, 2024. [arXiv:2408.03838](https://arxiv.org/abs/2408.03838)
5. C. Sifferman et al., *Recovering Parametric Scenes from Very Few ToF Pixels*, 2025. [arXiv:2509.16132](https://arxiv.org/abs/2509.16132)
6. C. Sifferman et al., *Efficient Detection of Objects Near a Robot Manipulator via Miniature ToF Sensors*, 2025. [arXiv:2509.16122](https://arxiv.org/abs/2509.16122)
7. Project documents: [study2_plan.md](../docs/study2_plan.md), [literature.md](../docs/literature.md), [final_report.md](final_report.md) (Study 1), [final_report_study2.md](final_report_study2.md), [eda_summary.md](eda_summary.md), [glass_eda_summary.md](glass_eda_summary.md).
