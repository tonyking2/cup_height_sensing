"""Phase 3: baseline estimators B0-B3 under leave-one-recording-out.

* B0 constant 99 mm (reference only).
* B1 standard ranging, B2 CNH leading edge: label-free (only the empty scene is used).
* B3 residual early energy: single scale fitted on the non-held-out *static* cup recordings.
* For a held-out empty-tray recording, the empty-scene reference comes from the other one.

Writes ``experiments/<date>_baselines_loro/predictions.csv``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cupheight import RECORDINGS_DIR
from cupheight.baselines import (b0_constant, b1_standard_ranging, b2_leading_edge, b3_residual_energy,
                                 fit_b3_scale)
from cupheight.calib import build_sensor_calib
from cupheight.io import STUDY1_VESSELS, load_all
from cupheight.utils import make_run_dir, provenance, write_json


def main() -> None:
    out = make_run_dir("baselines_loro")
    recs = load_all(vessels=STUDY1_VESSELS)
    base = [r for n, r in recs.items() if n.startswith("base_")]
    static = [r for n, r in recs.items() if n.startswith("paper_static")]
    rows, info = [], []
    for held in recs.values():
        refs = [b for b in base if b.name != held.name] if held.name.startswith("base_") else base
        cal = build_sensor_calib(refs, noise_recs=refs)
        base_dist = np.median(np.concatenate([b.distance[..., 0] for b in refs]), 0)
        train = [r for r in static if r.name != held.name]
        scale = fit_b3_scale(train, cal)
        info.append({"held_out": held.name, "empty_refs": [b.name for b in refs], "b3_scale": scale,
                     "b3_train": [r.name for r in train]})
        for name, df in [
            ("B0_constant", b0_constant(held)),
            ("B1_std_ranging", b1_standard_ranging(held, cal, base_dist)),
            ("B2_leading_edge", b2_leading_edge(held, cal)),
            ("B3_residual_energy", b3_residual_energy(held, cal, scale)),
        ]:
            df["estimator"] = name
            df["label_height_mm"] = held.label_height_mm
            rows.append(df)
    pred = pd.concat(rows)
    pred.to_csv(out / "predictions.csv", index=False)
    write_json(out / "info.json", {"folds": info,
                                   "provenance": provenance([RECORDINGS_DIR / f"{r.name}.h5" for r in recs.values()])})
    summ = pred[pred.present].groupby(["estimator", "recording"])["H_hat"].median().unstack(0).round(1)
    print(summ)
    print("wrote", out)


if __name__ == "__main__":
    main()
