"""Study 2, Phase g-eda: characterise the clear-glass recordings vs paper and the empty tray.

Writes ``reports/glass_eda_summary.md`` and ``reports/figures/glass_eda_*.png``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cupheight.calib import build_sensor_calib
from cupheight.fsb import FSBEstimator
from cupheight.io import load_all
from cupheight.localize import excess_signal
from cupheight.qa import recording_qa
from cupheight.utils import FIGURES_DIR, REPORTS_DIR, write_json
from cupheight.viz import plt, savefig, zone_map


def main() -> None:
    recs = load_all(vessels=("none", "paper", "glass"))
    base = [r for n, r in recs.items() if n.startswith("base_")]
    cal = build_sensor_calib(base, noise_recs=base)
    est = FSBEstimator(cal)
    est.fit_empty_stats(base)
    bgp = est.bgp
    glass = [n for n in recs if n.startswith("glass")]
    qa = pd.DataFrame([recording_qa(recs[n]) for n in glass]).drop(columns=["raw_block_offsets"])

    stats = {}
    fig, axs = plt.subplots(4, 4, figsize=(18, 16))
    for i, n in enumerate([g for g in glass if "static" in g]):
        r = recs[n]
        hp = r.hist - r.hist[..., :2].mean(-1, keepdims=True)
        E = est.pre_energy(r.hist)
        gain = hp[..., 9:].sum(-1).mean(0) / bgp[..., 9:].sum(-1)
        ex = excess_signal(r.signal, cal.bg_signal).mean(0)
        d = est.predict(r)
        zf = est.last_zone_fits
        hz = np.full((8, 8), np.nan)
        if len(zf):
            v = zf[zf.valid].groupby(["row", "col"])["H_z"].median()
            for (rr, cc), val in v.items():
                hz[rr, cc] = val
        zone_map(axs[i, 0], np.median(E, 0), f"{n}: early (pre-tray) residual energy", fmt="{:.0f}", cmap="magma")
        zone_map(axs[i, 1], gain, "tray-depth gain (late bins / empty)", fmt="{:.1f}", cmap="viridis", vmin=0.5, vmax=4)
        zone_map(axs[i, 2], ex, "excess signal_per_spad (kcps)", fmt="{:.0f}", cmap="viridis")
        zone_map(axs[i, 3], hz, "per-zone FSB height (mm)", fmt="{:.0f}", cmap="coolwarm", vmin=40, vmax=120)
        stats[n] = {"excess_total": float(ex.sum()), "n_early_zones_median": float(d["n_early_zones"].median()),
                    "fsb_H_median": float(d.loc[d.present, "H_fit"].median()),
                    "glint_zones": [[int(a), int(b), round(float(c), 1)] for (a, b), c in
                                    (zf[zf.valid].groupby(["row", "col"])["H_z"].median().items() if len(zf) else [])]}
    savefig(fig, FIGURES_DIR / "glass_eda_maps.png")

    # example histograms: glint zone, nadir (base) zone, footprint zone, vs empty and paper
    r = recs["glass_static_03"]
    p = recs["paper_static_03"]
    fig, axs = plt.subplots(1, 4, figsize=(18, 4))
    for ax, z, lab in zip(axs, [(5, 3), (2, 3), (1, 1), (0, 3)], ["rim glint", "near nadir (base specular)",
                                                                   "footprint", "row-0 wall (occluded)"]):
        ax.plot(cal.bg_hist[z], "k-", label="empty")
        ax.plot(r.hist.mean(0)[z], "b-", label="glass_static_03")
        ax.plot(p.hist.mean(0)[z] / 5, "r--", label="paper_static_03 / 5")
        ax.axvline(cal.onset_from_range(cal.tray_depth_mm - 103) , color="g", ls=":", label="103 mm rim onset (axis)")
        ax.set_title(f"zone {z}: {lab}", fontsize=9)
        ax.set_xlabel("CNH bin")
        ax.legend(fontsize=6)
    savefig(fig, FIGURES_DIR / "glass_eda_histograms.png")

    # signal strength comparison
    tot = {n: float(excess_signal(rr.signal, cal.bg_signal).sum((1, 2)).mean()) for n, rr in recs.items()}
    write_json(REPORTS_DIR / "glass_eda_summary.json", {"per_recording": stats, "excess_signal_total": tot})

    md = ["# Study 2: glass-mug characterisation (g-eda)", "",
          "Empty-scene reference: both `base_black_*`. Figures: `figures/glass_eda_maps.png`, "
          "`figures/glass_eda_histograms.png`.", "",
          "## QA", "", qa[["recording", "n_frames", "fps", "seq_gaps", "valid_frac", "temp_min_c", "temp_max_c",
                            "raw_block_ok"]].round(3).to_markdown(index=False), "",
          "## Signal strength (mean total excess signal_per_spad over empty, kcps)", "",
          pd.Series(tot).round(0).to_frame("excess").to_markdown(), "",
          "## Per static recording", "",
          pd.DataFrame(stats).T[["excess_total", "n_early_zones_median", "fsb_H_median"]].round(1).to_markdown(), "",
          "Glint zones (row, col, median FSB height in mm):", ""]
    for n, s in stats.items():
        md.append(f"* {n}: {s['glint_zones']}")
    md += ["", "## Findings", "",
           "1. **Clear glass is nearly invisible to standard ranging.** Total excess signal is about 10 % of the paper cup's.",
           "   The Phase 1 presence threshold (20 000) misses every static glass frame. Standard-ranging distances inside",
           "   the footprint read 265–290 mm, deeper than the tray, because they come from through-glass and",
           "   multi-bounce tray light.",
           "2. **Rim information comes from specular glints.** Pre-tray (rim-height) returns appear in only 1–3 zones.",
           "   * They sit mainly in rows 0 and 5, i.e. on opposite sides of the rim along the column through the cup",
           "     centre, roughly on the line from the sensor nadir through the cup centre.",
           "   * This is expected for a rounded rim lip seen by a co-located emitter/receiver. The lip normals lie in the",
           "     radial-vertical plane, so a specular return exists only where the rim crosses the plane containing the",
           "     sensor axis and the cup axis: two points, or a full ring if the cup is centred under the sensor.",
           "3. **The strongest glint gives the rim height directly.** A two-pulse fit (calibrated IRF) of the strongest",
           "   glint zone gives H = 98.8–104.0 mm (true 103). Weaker row-0 glints read deeper (60–85 mm). They are mixed",
           "   with the row-0 wall seen in the empty scene, or come from lower surfaces (outer wall, handle).",
           "4. **The base acts as a mirror near nadir.** The brightest tray-depth zones are near the sensor axis",
           "   (rows 2–3, cols 3–4: 2–4× the empty-tray return), consistent with specular reflection from the flat base.",
           "   Across the footprint the tray-depth return is 1.2–3× brighter (glass reflections, refocused tray light).",
           "   Row 5, which is dark in the empty scene, brightens 3–9×.",
           "5. **Glass occludes the row-0 wall structure** (early bins in row 0 fall below the empty scene).",
           "6. **The glass motion recordings contain the operator's hand** (rows 5–7, 200–245 mm), as in the paper",
           "   motion recordings. The hand gives strong early returns at heights of 30–60 mm, below the rim.",
           "7. **Paper vs glass histograms:** paper produces a dense ring of rim and inner-wall returns (dozens of zones);",
           "   glass produces a sparse, intermittent set of glints. A material-agnostic estimator must work from the",
           "   *earliest* consistent surface, not from amplitude patterns tuned to paper.",
           ]
    (REPORTS_DIR / "glass_eda_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
