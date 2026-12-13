# Cup Height Sensing — VL53L8CH ToF

This project estimates the height of a paper cup in a refrigerator dispenser recess from ST VL53L8CH
8×8 CNH histograms.

- Project context and rules: [AGENTS.md](AGENTS.md)
- Study plan: [docs/study_plan.md](docs/study_plan.md)
- Literature: [docs/literature.md](docs/literature.md)

## Setup
```bash
/home/tony/venv/py312/bin/pip install -e .
/home/tony/venv/py312/bin/python -m pytest tests
```

## Results
- Study 1 (paper cup): [reports/final_report.md](reports/final_report.md), metrics in [reports/metrics_table.md](reports/metrics_table.md).
- Study 2 (paper + clear glass): [reports/final_report_study2.md](reports/final_report_study2.md), metrics in
  [reports/metrics_table_study2.md](reports/metrics_table_study2.md).

## Run order
```bash
PY=/home/tony/venv/py312/bin/python
$PY scripts/00_qa.py && $PY scripts/01_eda.py && $PY scripts/03_baselines.py
$PY scripts/04_physics_loro.py && $PY scripts/05_sensitivity.py
$PY scripts/06_ml_sim2real.py && $PY scripts/06b_ml_sensitivity.py && $PY scripts/07_evaluate.py
# Study 2
$PY scripts/10_glass_eda.py && $PY scripts/11_glass_transfer.py && $PY scripts/12_fsb_loro.py
$PY scripts/13_ml_v2.py && $PY scripts/14_sensitivity_study2.py && $PY scripts/15_evaluate_study2.py
```

## Layout
- `recordings/`: raw HDF5 data (read-only).
- `data/manifest.csv`: labels and CV groups.
- `src/cupheight/`: library.
- `scripts/`: phase entry points.
- `experiments/`, `models/`, `reports/`: outputs.

## FSB Explorer (interactive viewer)
A PyQt6 + pyqtgraph app that opens any recording (`.h5`), applies the Study 2 recommended estimator
(χ² presence → FSB two-pulse fits → highest-cluster median → 1 s upper quantile), and shows every step.
It uses a separate environment with PyQt6:

```bash
VPY=/home/tony/venv/pyqt6/bin
$VPY/pip install -e ".[viewer]"        # cupheight + its deps (numpy, torch, h5py, …) + pyqtgraph
$VPY/python scripts/20_viewer.py recordings/glass_static_00.h5   # or: $VPY/cupheight-viewer
$VPY/python -m pytest tests/test_viewer_pipeline.py tests/test_viewer_gui.py
```

- **Walkthrough (left):**
  - **Explain:** the frame's output, a numbered walkthrough with live numbers, and the heights in the current 1 s window.
  - **Info:** file details, QA, CONFIG, label, empty references and calibration.
  - **Parameters:** editable FSB, presence and temporal settings, with *Re-run* and *Reset to report defaults*.
- **Zone grid:** 8×8 CNH histograms coloured by each zone's fate (fit rejected, lower surface, rim cluster, highest zone). Each shows the measured histogram, the empty scene, the pre-tray bins and the fitted model.
- **Zone maps:** synchronised heat maps of presence χ², pre-tray energy ÷ threshold, fate, H<sub>z</sub>, early amplitude, standard-ranging distance and signal, and one selectable calibration map.
- **Geometry:** a side view along the selected zone's row or column. It shows how slant range along each ray becomes H<sub>z</sub> = D − range·cos θ.
- **Recording summary:** the metrics, plus bias and MAE when the manifest knows the label.
- **Selected zone (right):** the fit split into components (empty template, tray pulse, early pulse, constant), with residuals, a ✓/✗ check table, a waterfall over all frames, and H<sub>z</sub> over time.
- **Timeline (bottom):**
  - per-frame heights, coloured by support;
  - the upper-quantile output, the settled output and B1 standard ranging;
  - χ² changed zones, candidates and support;
  - presence / FSB / output state strips.

  Click or drag the marker to change frame.

**Empty references:** the default is `recordings/base_black_*.h5`, with the calibration built from them, as in the report. If the opened file is itself an empty reference, it is excluded and the calibration is rebuilt from the others (leave-one-out).

**Keys:** ←/→ step, Space play, U next "height uncertain", C next decision change, H select highest zone, F5 re-run, Ctrl+S screenshot.

**Exports:** per-frame CSV and zone-fit CSV are written to `reports/viewer/`.

## FSB Live (real-time viewer)
`scripts/21_live_viewer.py` is the live variant. It subscribes to the sensor SBC over the ZeroMQ V2 protocol ([docs/VL53L8CH_CNH_ZMQ_V2_Client_Protocol_Reference.md](docs/VL53L8CH_CNH_ZMQ_V2_Client_Protocol_Reference.md)) and runs the same estimator on every frame. It has the same panels as the file viewer, plus a large live output: *No vessel* / *Height uncertain* / *### mm*.

```bash
VPY=/home/tony/venv/pyqt6/bin
$VPY/python scripts/21_live_viewer.py                      # host orangepi, PUB 5555, REP 5556
$VPY/python scripts/21_live_viewer.py --host 192.168.1.84 --tray-frames 48
$VPY/python scripts/21_live_viewer.py --headless --yes --csv live.csv   # console output, no GUI
```

**Tray capture (replaces `base_black_*.h5`).**
- The estimator needs an empty-tray reference from the live sensor. Use **Tray ▸ Capture tray…** (or `--headless`, which prompts). It samples *N* frames: 32 by default, set in the Tray tab or with `--tray-frames`.
- The capture is **validated** before use:
  - the standard-ranging tray must be flat (a vessel adds ≥ 15 mm residual);
  - the tray onset fit must be single-surface;
  - each half of the capture, used as the reference for the other, must show no presence (this catches hands and motion);
  - there must be no lost frames;
  - and it is compared with the previous capture.
- Accepted captures are saved to `data/tray_captures/` in the recordings' `.h5` format, so they also open in `20_viewer.py` and work there as empty references.
- The newest capture whose sensor configuration matches is **loaded automatically** on the next start.

**Live behaviour:**
- **Pause:** press Space, or click the timeline or slider. This freezes the display so you can inspect the last 60 s; acquisition and estimation keep running. **Go live** (L) returns to the newest frame.
- **Re-run** applies new parameters to the whole history.
- **Status:** the toolbar shows connection state, frame rate, sequence gaps, publisher restarts and latency. The *Event log* tab lists events.
- **Configuration changes:** if the sensor configuration changes and no longer matches the tray reference, estimation is suspended until the tray is captured again.
- **Study-configuration warning:** the app also warns if the configuration differs from the study's (start_bin −3, 15 Hz, 14 ms). For example, with `start_bin = 0`, tall rims fall outside the CNH window.
- **Per-frame fitting:**
  - Live processing fits each frame on its own, in worker processes, so results don't depend on timing.
  - **File ▸ Save history as .h5**, then opening it in `20_viewer.py` with *fit_mode = each frame separately* and the saved tray capture chosen as the empty reference (Parameters ▸ Choose empty recordings…), reproduces them. The exception is the first second of the saved history, whose live windows included earlier frames.
  - On the study recordings this mode reads about 0.5–1 mm differently on paper; glass is unchanged.
- **WSL:** the host name must resolve inside WSL (Linux `/etc/hosts`, not only the Windows hosts file), or pass `--host <IP>`.
