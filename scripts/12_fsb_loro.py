"""Study 2, Phases g-fsb / g-rimring / g-presence: LORO evaluation of the material-agnostic estimators.

For every held-out recording (paper, glass, empty):

* the empty-scene calibration (IRF, background, FSB thresholds) uses only the *other*
  empty recording when an empty recording is held out, else both;
* **FSB** (label-free): two robustness settings (``agree_mm``, ``top_k``) are chosen
  from a small grid by MAE on the *training* cup recordings (all cup recordings except
  the held-out one; both materials), i.e. nested inside LORO. The label-free default
  (8 mm, whole cluster) is also reported;
* **rim-circle fit** (method C, label-free) for comparison;
* **presence** from the residual-vs-empty detector; height is only reported when
  occupied (FSB itself abstains when no rim-height surface is found).

Writes ``experiments/<date>_fsb_loro/{predictions.csv, selection.json}``.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from cupheight import RECORDINGS_DIR
from cupheight.calib import build_sensor_calib
from cupheight.fsb import FSBConfig, FSBEstimator
from cupheight.io import load_all
from cupheight.presence import PresenceDetector
from cupheight.rimring import RimCircleConfig, RimCircleFitter
from cupheight.tracking import upper_quantile_track
from cupheight.utils import make_run_dir, provenance, seed_everything, write_json

GRID = {"agree_mm": (4.0, 6.0, 8.0, 12.0), "top_k": (1, 3, 99)}


def main() -> None:
    seed_everything(0)
    out = make_run_dir("fsb_loro")
    recs = load_all(vessels=("none", "paper", "glass"))
    base = [r for n, r in recs.items() if n.startswith("base_")]
    cups = [r for n, r in recs.items() if not n.startswith("base_")]
    cals = {}

    def calib_for(held):
        refs = [b for b in base if b.name != held.name]
        key = tuple(b.name for b in refs)
        if key not in cals:
            cals[key] = (build_sensor_calib(refs, noise_recs=refs), refs)
        return cals[key]

    # per-recording FSB predictions for every grid setting (all with the full empty reference)
    cal_all, refs_all = calib_for(cups[0])
    grid_mae = {}
    for agree, k in itertools.product(GRID["agree_mm"], GRID["top_k"]):
        est = FSBEstimator(cal_all, FSBConfig(agree_mm=agree, top_k=k))
        est.fit_empty_stats(refs_all)
        for r in cups:
            d = upper_quantile_track(est.predict(r).assign(label_height_mm=r.label_height_mm))
            e = (d["H_uq"] - r.label_height_mm).abs()
            grid_mae[(agree, k, r.name)] = float(e.mean())

    rows, sel = [], {}
    for held in recs.values():
        cal, refs = calib_for(held)
        train = [r.name for r in cups if r.name != held.name]
        scores = {(a, k): np.mean([grid_mae[(a, k, n)] for n in train])
                  for a, k in itertools.product(GRID["agree_mm"], GRID["top_k"])}
        best = min(scores, key=scores.get)
        sel[held.name] = {"agree_mm": best[0], "top_k": best[1], "train_mae": scores[best]}
        pres = PresenceDetector(cal, refs).predict(held)
        for name, fcfg in [("fsb_default", FSBConfig()), ("fsb_nested", FSBConfig(agree_mm=best[0], top_k=best[1]))]:
            est = FSBEstimator(cal, fcfg)
            est.fit_empty_stats(refs)
            d = est.predict(held)
            d["occupied"] = pres["occupied"].to_numpy()
            d["present"] = d["present"] & d["occupied"]
            d["H_hat"] = np.where(d["present"], d["H_fit"], 0.0)
            d["estimator"] = name
            d["label_height_mm"] = held.label_height_mm
            rows.append(d)
        fsb = FSBEstimator(cal)
        fsb.fit_empty_stats(refs)
        rc = RimCircleFitter(cal, fsb, RimCircleConfig(above_penalty=100.0, trunc=2.0, above_margin_bins=0.1,
                                                       rho_grid=(37.0, 39.0, 41.0, 43.0, 45.0, 47.0)))
        d = rc.predict(held, window=1)
        d["present"] = d["present"] & pres["occupied"].to_numpy()
        d["H_hat"] = np.where(d["present"], d["H_fit"], 0.0)
        d["estimator"] = "rimcircle"
        d["label_height_mm"] = held.label_height_mm
        rows.append(d)
        pp = pres.assign(present=pres["occupied"], H_hat=np.where(pres["occupied"], 1.0, 0.0), H_fit=np.nan,
                         estimator="presence_only", label_height_mm=held.label_height_mm)
        rows.append(pp)
        print(held.name, sel[held.name], flush=True)
    pred = pd.concat(rows, ignore_index=True)
    pred.to_csv(out / "predictions.csv", index=False)
    write_json(out / "selection.json", {"grid": GRID, "selected": sel,
                                        "grid_mae": {f"{a}|{k}|{n}": v for (a, k, n), v in grid_mae.items()},
                                        "provenance": provenance([RECORDINGS_DIR / f"{r.name}.h5" for r in recs.values()])})
    print("wrote", out)


if __name__ == "__main__":
    main()
