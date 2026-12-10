"""Study 2, Phase g-sens: synthetic height sensitivity for paper and clear glass (H = 40..180 mm).

For each material, height and random position, one noiseless frame is rendered
(paper: Study 1 forward model with jittered self-calibrated nuisance; glass:
:func:`render_glass` with label-free priors, one random glint draw per geometry),
then 15 independent sensor-noise realisations emulate a 1 s static window. Hand
clutter is added to half of the geometries. Estimators: FSB per frame, FSB with the
rolling 75th-percentile over the window, and (if present) the mixed-material CNN v2.

Writes ``experiments/<date>_sensitivity2/{sweep.csv, summary.csv}`` and ``reports/figures/sens2_*.png``.
"""

from __future__ import annotations

import types

import numpy as np
import pandas as pd
import torch

from cupheight import PROJECT_ROOT
from cupheight.calib import build_sensor_calib
from cupheight.forward_model import CupForwardModel
from cupheight.fsb import FSBEstimator
from cupheight.glass_model import GlassForwardModel
from cupheight.io import load_all
from cupheight.ml.model import HeightNet
from cupheight.ml.train import predict
from cupheight.physics import PhysicsConfig, PhysicsEstimator
from cupheight.rimring import RimCircleConfig, RimCircleFitter, support_hybrid
from cupheight.synth import add_hand, add_noise, make_nuisance, render, render_glass, sample_nuisance
from cupheight.utils import FIGURES_DIR, make_run_dir, seed_everything
from cupheight.viz import plt, savefig

HEIGHTS = (40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0, 180.0)
N_POS, N_WIN = 10, 15


def main() -> None:
    seed_everything(0)
    out = make_run_dir("sensitivity2")
    rng = np.random.default_rng(0)
    gen = torch.Generator(device="cuda").manual_seed(0)
    recs = load_all(vessels=("none", "paper"))
    base = [r for n, r in recs.items() if n.startswith("base_")]
    pstatic = [r for n, r in recs.items() if n.startswith("paper_static")]
    cal = build_sensor_calib(base, noise_recs=base + pstatic)
    est = PhysicsEstimator(cal, PhysicsConfig())
    ref = est.calibrate(pstatic, "selfcal")["nuisance"]
    pfm = CupForwardModel(cal, n_sub=12)
    gfm = GlassForwardModel(cal, n_sub=12)
    fsb = FSBEstimator(cal)
    fsb.fit_empty_stats(base)
    rc = RimCircleFitter(cal, fsb, RimCircleConfig(above_penalty=100.0, trunc=2.0, above_margin_bins=0.1,
                                                   rho_grid=(37.0, 39.0, 41.0, 43.0, 45.0, 47.0)))
    net = None
    ck_path = PROJECT_ROOT / "models" / "ml_v2_all.pt"
    if ck_path.exists():
        ck = torch.load(ck_path, weights_only=False)
        c = ck["config"]
        net = HeightNet(torch.zeros_like(pfm.bg_sig), c["width"], c["depth"], c["dropout"]).to(pfm.dev)
        net.load_state_dict(ck["state_dict"])

    rows = []
    for material in ("paper", "glass"):
        for H in HEIGHTS:
            for p in range(N_POS):
                uvh = torch.tensor([[rng.uniform(-0.25, 0.2), rng.uniform(-0.3, 0.1), H]], device=pfm.dev, dtype=pfm.dt)
                if material == "paper":
                    nu = make_nuisance(sample_nuisance(ref, rng, 1.0), pfm.dev)
                    h0 = render(pfm, nu, uvh, gen, noise=False)
                else:
                    h0 = render_glass(gfm, uvh, gen, rng, noise=False)
                hand = p % 2 == 1
                if hand:
                    h0, _ = add_hand(pfm, h0, gen, prob=1.0)
                hw = add_noise(pfm, h0.repeat(N_WIN, 1, 1, 1), gen)
                rec = types.SimpleNamespace(hist=hw.cpu().numpy().astype(float), n_frames=N_WIN,
                                            t=np.arange(N_WIN) / 15.0, name=f"{material}_{H}_{p}")
                d = fsb.predict(rec)
                hy = support_hybrid(d, rc.predict(rec, window=1), 3)
                Hy = hy["H_fit"].to_numpy()
                oky = np.isfinite(Hy)
                Hf = d["H_fit"].to_numpy()
                ok = np.isfinite(Hf)
                q75 = float(np.quantile(Hf[ok], 0.75)) if ok.sum() >= N_WIN // 2 else np.nan
                row = {"material": material, "H": H, "pos": p, "hand": hand, "u": float(uvh[0, 0]), "v": float(uvh[0, 1]),
                       "fsb_frame_med": float(np.nanmedian(Hf)) if ok.any() else np.nan,
                       "fsb_frame_mae": float(np.nanmean(np.abs(Hf - H))) if ok.any() else np.nan,
                       "fsb_found_frac": float(ok.mean()), "fsb_q75": q75,
                       "hybrid_q75": float(np.quantile(Hy[oky], 0.75)) if oky.sum() >= N_WIN // 2 else np.nan}
                if net is not None:
                    o = predict(net, hw)
                    row["cnn_frame_med"] = float(np.median(o["H"]))
                    row["cnn_frame_mae"] = float(np.mean(np.abs(o["H"] - H)))
                    row["cnn_q75"] = float(np.quantile(o["H"], 0.75))
                    row["cnn_present"] = float((o["logit"] > 0).mean())
                rows.append(row)
        print(material, "done", flush=True)
    sw = pd.DataFrame(rows)
    sw.to_csv(out / "sweep.csv", index=False)

    summ = []
    for (m, hand), g in sw.groupby(["material", "hand"]):
        for col in [c for c in ["fsb_q75", "hybrid_q75", "fsb_frame_med", "cnn_q75", "cnn_frame_med"] if c in sw]:
            gg = g[g[col].notna()]
            if len(gg) < 3:
                continue
            slope, icpt = np.polyfit(gg["H"], gg[col], 1)
            e = gg[col] - gg["H"]
            summ.append({"material": m, "hand": hand, "estimator": col, "slope": slope, "intercept": icpt,
                         "bias": e.mean(), "mae": e.abs().mean(), "p90_abs": e.abs().quantile(0.9),
                         "abstain_rate": 1 - len(gg) / len(g)})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "summary.csv", index=False)
    print(summ.round(2).to_string(index=False))

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, m in zip(axs, ["paper", "glass"]):
        g = sw[sw.material == m]
        for col, lab in [("fsb_q75", "FSB (1 s upper quantile)"), ("hybrid_q75", "FSB/rim-circle hybrid"),
                         ("cnn_q75", "CNN v2 (1 s upper quantile)")]:
            if col in g:
                st = g.groupby("H")[col].agg(["mean", "std"])
                ax.errorbar(st.index, st["mean"], st["std"], marker="o", capsize=3, label=lab)
        ax.plot([30, 190], [30, 190], "k--", lw=0.8)
        ax.set_title(f"Synthetic sweep: {m} (half with hand clutter)", fontsize=9)
        ax.set_xlabel("true H (mm)")
        ax.set_ylabel("estimated H (mm)")
        ax.legend(fontsize=7)
    savefig(fig, FIGURES_DIR / "sens2_sweep.png")
    print("wrote", out)


if __name__ == "__main__":
    main()
