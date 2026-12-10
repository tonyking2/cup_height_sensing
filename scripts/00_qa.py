"""Phase 1: decode/cache all in-scope recordings and write the QA report."""

from __future__ import annotations

import numpy as np

from cupheight.io import STUDY1_VESSELS, load_all, load_manifest
from cupheight.qa import config_consistency, recording_qa, zone_masks
from cupheight.utils import REPORTS_DIR, write_json


def main() -> None:
    recs = load_all(vessels=STUDY1_VESSELS)
    qa = [recording_qa(r) for r in recs.values()]
    import pandas as pd

    df = pd.DataFrame(qa)
    out = REPORTS_DIR / "qa"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "qa_summary.csv", index=False)
    diff = config_consistency(list(load_manifest(vessels=STUDY1_VESSELS)["file"]))
    masks = zone_masks([r for n, r in recs.items() if n.startswith("base_")])
    write_json(
        out / "zone_masks.json",
        {k: v.astype(int if v.dtype == bool else float).tolist() for k, v in masks.items()},
    )
    cfg = next(iter(recs.values())).config
    lines = [
        "# Phase 1 QA report",
        "",
        f"Recordings checked: {len(df)} (in-scope only; glass excluded).",
        "",
        "## Per-recording summary",
        "",
        df.drop(columns=["raw_block_offsets"]).round(3).to_markdown(index=False),
        "",
        "## CONFIG consistency",
        "",
        "All CONFIG `ranging`/`cnh` fields identical across files."
        if diff.shape[1] == 0
        else "Fields that differ:\n\n" + diff.to_markdown(),
        "",
        f"CNH: start_bin={cfg['cnh']['start_bin']}, num_bins={cfg['cnh']['num_bins']}, "
        f"subsample={cfg['cnh']['subsample']}, bin_width={cfg['cnh']['bin_width_mm']} mm, "
        f"window {cfg['cnh']['min_distance_mm']}-{cfg['cnh']['max_distance_mm']} mm.",
        "",
        "## Raw CNH block layout",
        "",
        f"Parsed arrays found at byte offsets {df['raw_block_offsets'].iloc[0]}; "
        f"byte-identical in every frame: {bool(df['raw_block_ok'].all())}.",
        "",
        "## Zone masks from empty tray",
        "",
        "`far` = zones whose empty-scene return is beyond the tray (>= 600 mm). "
        "`tray` = near, valid, signal >= 200 kcps/spad.",
        "",
        "```",
        "far:\n" + np.array2string(masks["far"].astype(int)),
        "tray:\n" + np.array2string(masks["tray"].astype(int)),
        "```",
    ]
    (out / "qa_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
