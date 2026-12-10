# Study 2: glass-mug characterisation (g-eda)

Empty-scene reference: both `base_black_*`. Figures: `figures/glass_eda_maps.png`, `figures/glass_eda_histograms.png`.

## QA

| recording       |   n_frames |    fps |   seq_gaps |   valid_frac |   temp_min_c |   temp_max_c | raw_block_ok   |
|:----------------|-----------:|-------:|-----------:|-------------:|-------------:|-------------:|:---------------|
| glass_static_00 |         77 | 15.07  |          0 |            1 |           44 |           45 | True           |
| glass_static_01 |         77 | 15.082 |          0 |            1 |           44 |           44 | True           |
| glass_static_02 |         77 | 15.081 |          0 |            1 |           44 |           44 | True           |
| glass_static_03 |         77 | 15.076 |          0 |            1 |           44 |           44 | True           |
| glass_motion_00 |         77 | 15.115 |          0 |            1 |           44 |           45 | True           |
| glass_motion_01 |         77 | 15.122 |          0 |            1 |           44 |           45 | True           |
| glass_motion_02 |         77 | 15.122 |          0 |            1 |           44 |           45 | True           |
| glass_motion_3  |         77 | 15.119 |          0 |            1 |           44 |           45 | True           |

## Signal strength (mean total excess signal_per_spad over empty, kcps)

|                 |   excess |
|:----------------|---------:|
| base_black_00   |      182 |
| base_black_01   |      182 |
| paper_static_00 |   140565 |
| paper_static_01 |   144436 |
| paper_static_03 |   150810 |
| paper_static_04 |   148522 |
| paper_motion_00 |   153378 |
| paper_motion_01 |   130619 |
| paper_motion_02 |   158638 |
| paper_motion_03 |   154953 |
| glass_static_00 |    11154 |
| glass_static_01 |    16831 |
| glass_static_02 |    15064 |
| glass_static_03 |    14679 |
| glass_motion_00 |    29207 |
| glass_motion_01 |    29094 |
| glass_motion_02 |    28704 |
| glass_motion_3  |    31097 |

## Per static recording

|                 |   excess_total |   n_early_zones_median |   fsb_H_median |
|:----------------|---------------:|-----------------------:|---------------:|
| glass_static_00 |        11154.3 |                      2 |        99.3305 |
| glass_static_01 |        16831.5 |                      3 |       105.392  |
| glass_static_02 |        15063.7 |                      2 |       106.026  |
| glass_static_03 |        14678.5 |                      1 |       103.922  |

Glint zones (row, col, median FSB height in mm):

* glass_static_00: [[5, 2, 60.1], [5, 3, 99.3]]
* glass_static_01: [[0, 5, 71.0], [0, 6, 74.8], [5, 2, 105.4], [5, 3, 48.4]]
* glass_static_02: [[0, 1, 83.5], [5, 4, 106.0], [6, 2, 35.1]]
* glass_static_03: [[5, 3, 103.9], [5, 4, 38.8], [5, 5, 26.4]]

## Findings

1. **Clear glass is nearly invisible to standard ranging.** Total excess signal is about 10 % of the paper cup's.
   The Phase 1 presence threshold (20 000) misses every static glass frame. Standard-ranging distances inside
   the footprint read 265–290 mm, deeper than the tray, because they come from through-glass and
   multi-bounce tray light.
2. **Rim information comes from specular glints.** Pre-tray (rim-height) returns appear in only 1–3 zones.
   * They sit mainly in rows 0 and 5, i.e. on opposite sides of the rim along the column through the cup
     centre, roughly on the line from the sensor nadir through the cup centre.
   * This is expected for a rounded rim lip seen by a co-located emitter/receiver. The lip normals lie in the
     radial-vertical plane, so a specular return exists only where the rim crosses the plane containing the
     sensor axis and the cup axis: two points, or a full ring if the cup is centred under the sensor.
3. **The strongest glint gives the rim height directly.** A two-pulse fit (calibrated IRF) of the strongest
   glint zone gives H = 98.8–104.0 mm (true 103). Weaker row-0 glints read deeper (60–85 mm). They are mixed
   with the row-0 wall seen in the empty scene, or come from lower surfaces (outer wall, handle).
4. **The base acts as a mirror near nadir.** The brightest tray-depth zones are near the sensor axis
   (rows 2–3, cols 3–4: 2–4× the empty-tray return), consistent with specular reflection from the flat base.
   Across the footprint the tray-depth return is 1.2–3× brighter (glass reflections, refocused tray light).
   Row 5, which is dark in the empty scene, brightens 3–9×.
5. **Glass occludes the row-0 wall structure** (early bins in row 0 fall below the empty scene).
6. **The glass motion recordings contain the operator's hand** (rows 5–7, 200–245 mm), as in the paper
   motion recordings. The hand gives strong early returns at heights of 30–60 mm, below the rim.
7. **Paper vs glass histograms:** paper produces a dense ring of rim and inner-wall returns (dozens of zones);
   glass produces a sparse, intermittent set of glints. A material-agnostic estimator must work from the
   *earliest* consistent surface, not from amplitude patterns tuned to paper.
