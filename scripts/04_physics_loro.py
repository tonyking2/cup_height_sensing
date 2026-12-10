"""Phase 4: leave-one-recording-out evaluation of the physics (forward-model) estimator.

For every held-out in-scope recording:

* nuisance calibration uses only the *static* paper recordings that are not held out
  (motion recordings contain the operator's hand and are test-only);
* two modes: ``selfcal`` (label-free; heights free during calibration) and
  ``anchored`` (training heights fixed to their 99 mm label);
* for a held-out empty-tray recording the sensor calibration (IRF, background) is
  rebuilt from the *other* empty-tray recording only.

Writes ``experiments/<date>_physics_loro/{predictions.csv, calibrations.json, config.json}``.
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from cupheight import RECORDINGS_DIR
from cupheight.calib import build_sensor_calib
from cupheight.io import STUDY1_VESSELS, load_all
from cupheight.physics import PhysicsConfig, PhysicsEstimator
from cupheight.utils import make_run_dir, provenance, seed_everything, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="physics_loro")
    ap.add_argument("--modes", default="selfcal,anchored")
    args = ap.parse_args()
    cfg = PhysicsConfig()
    seed_everything(cfg.seed)
    out = make_run_dir(args.run)
    recs = load_all(vessels=STUDY1_VESSELS)
    base = [r for n, r in recs.items() if n.startswith("base_")]
    static = [r for n, r in recs.items() if n.startswith("paper_static")]
    cal_full = build_sensor_calib(base, noise_recs=base + static)
    rows, cals = [], []
    for held in recs.values():
        if held.name.startswith("base_"):
            others = [b for b in base if b.name != held.name]
            cal = build_sensor_calib(others, noise_recs=others + static)
        else:
            cal = cal_full
        train = [r for r in static if r.name != held.name]
        for mode in args.modes.split(","):
            t0 = time.time()
            est = PhysicsEstimator(cal, cfg)
            info = est.calibrate(train, mode)
            df = est.predict(held)
            df["mode"] = mode
            df["estimator"] = f"physics_{mode}"
            df["label_height_mm"] = held.label_height_mm
            rows.append(df)
            cals.append({"held_out": held.name, **info, "seconds": time.time() - t0})
            print(f"{held.name:16s} {mode:8s} H_med={df.loc[df.present, 'H_fit'].median():7.2f} "
                  f"present={df.present.mean():.2f} ({time.time() - t0:.0f}s)", flush=True)
    pd.concat(rows).to_csv(out / "predictions.csv", index=False)
    write_json(out / "calibrations.json", cals)
    write_json(out / "config.json", {
        "physics_config": cfg.to_dict(),
        "provenance": provenance([RECORDINGS_DIR / f"{r.name}.h5" for r in recs.values()]),
    })
    print("wrote", out)


if __name__ == "__main__":
    main()
