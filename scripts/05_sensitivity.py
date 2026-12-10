"""Phase 5: simulation-based sensitivity / robustness study (heights 40-180 mm).

The single labelled height cannot reveal whether an estimator *tracks* height. Here
the calibrated forward model (nuisance self-calibrated on all static recordings,
label-free) renders synthetic frames at many heights and positions with measured
sensor noise. Estimators:

* ``physics_ideal``: physics fit with the true nuisance (upper bound on performance);
* ``physics_mismatch``: frames rendered with jittered nuisance, fitted with the
  reference nuisance (model-mismatch robustness);
* ``B2_leading_edge`` (label-free) and ``B3_residual_energy`` (scale fitted at 99 mm, synthetic).

Also reports the Cramér-Rao bound on H. Writes ``experiments/<date>_sensitivity/`` and
``reports/figures/sens_*.png``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from cupheight import RECORDINGS_DIR
from cupheight.baselines import cfd_edge
from cupheight.calib import build_sensor_calib
from cupheight.fit import fit_frames
from cupheight.geometry import zone_center_dirs
from cupheight.io import STUDY1_VESSELS, load_all
from cupheight.physics import PhysicsConfig, PhysicsEstimator
from cupheight.synth import crb_height, make_nuisance, render, sample_nuisance
from cupheight.utils import FIGURES_DIR, make_run_dir, provenance, seed_everything, write_json
from cupheight.viz import plt, savefig

HEIGHTS = (40.0, 60.0, 80.0, 99.0, 120.0, 140.0, 160.0, 180.0)


def b2_from_hist(h: np.ndarray, cal) -> np.ndarray:
    e_bg = cfd_edge(cal.bg_hist, 0.3)
    e = cfd_edge(h, 0.3)
    cosz = zone_center_dirs(*h.shape[1:3], cal.fov_deg)[..., 2]
    ex = h.sum(-1) - cal.bg_hist.sum(-1)[None]
    ok = (ex > 0.2 * ex.reshape(len(h), -1).max(1)[:, None, None]) & ~cal.far_mask[None]
    dh = np.where(ok, (e_bg[None] - e) * cal.mm_per_bin * cosz[None], -np.inf)
    return dh.reshape(len(h), -1).max(1)


def b3_energy(h: np.ndarray, cal) -> np.ndarray:
    k = int(np.floor(cal.onset_from_range(cal.tray_depth_mm)))
    return np.clip(h[..., :k] - cal.bg_hist[None, ..., :k], 0, None).sum((1, 2, 3))


def main() -> None:
    cfg = PhysicsConfig()
    seed_everything(cfg.seed)
    rng = np.random.default_rng(0)
    gen = torch.Generator(device="cuda").manual_seed(0)
    out = make_run_dir("sensitivity")
    recs = load_all(vessels=STUDY1_VESSELS)
    base = [r for n, r in recs.items() if n.startswith("base_")]
    static = [r for n, r in recs.items() if n.startswith("paper_static")]
    cal = build_sensor_calib(base, noise_recs=base + static)
    est = PhysicsEstimator(cal, cfg)
    info = est.calibrate(static, "selfcal")
    fm, nu_ref = est.fm, est.nu
    ref = nu_ref.as_dict()

    n_pos, n_rep = 12, 2
    U = rng.uniform(-0.25, 0.2, n_pos)
    V = rng.uniform(-0.3, 0.1, n_pos)
    rows = []
    for H in HEIGHTS:
        for p in range(n_pos):
            for k in range(n_rep):
                rows.append((U[p], V[p], H, p, k))
    meta = pd.DataFrame(rows, columns=["u", "v", "H", "pos", "rep"])
    uvh = torch.tensor(meta[["u", "v", "H"]].to_numpy(), device=fm.dev, dtype=fm.dt)

    results = []
    for scen in ["physics_ideal", "physics_mismatch"]:
        if scen == "physics_ideal":
            h = render(fm, nu_ref, uvh, gen)
        else:
            chunks = []
            for i in range(0, len(uvh), 16):  # new nuisance draw every 16 frames
                nu_j = make_nuisance(sample_nuisance(ref, rng, 1.0), fm.dev)
                chunks.append(render(fm, nu_j, uvh[i:i + 16], gen))
            h = torch.cat(chunks)
        uv0 = (uvh[:, :2] + 0.05 * torch.randn(len(uvh), 2, device=fm.dev, generator=gen)).cpu().numpy()
        res = fit_frames(fm, h, uv0, nu_ref, h_starts=cfg.frame_starts, n_steps=cfg.frame_steps)
        hn = h.cpu().numpy()
        df = meta.copy()
        df["scenario"] = scen
        df["H_phys"] = res.state[:, 2]
        df["H_b2"] = b2_from_hist(hn, cal)
        df["E_b3"] = b3_energy(hn, cal)
        results.append(df)
    res_df = pd.concat(results, ignore_index=True)
    for scen, g in res_df.groupby("scenario"):
        s = 99.0 / g.loc[g.H == 99.0, "E_b3"].mean()
        res_df.loc[g.index, "H_b3"] = s * g["E_b3"]
    res_df.to_csv(out / "sweep.csv", index=False)

    # CRB at a central position
    crb_uvh = torch.tensor([[-0.05, -0.1, H] for H in HEIGHTS], device=fm.dev, dtype=fm.dt)
    crb = crb_height(fm, nu_ref, crb_uvh)

    summ = []
    for scen, g in res_df.groupby("scenario"):
        for col in ["H_phys", "H_b2", "H_b3"]:
            slope, icpt = np.polyfit(g["H"], g[col], 1)
            per_h = g.groupby("H")[col].agg(["mean", "std"])
            err = g[col] - g["H"]
            summ.append({"scenario": scen, "estimator": col, "slope": slope, "intercept": icpt,
                         "mae": float(err.abs().mean()), "bias": float(err.mean()),
                         "rmse": float(np.sqrt((err**2).mean())),
                         **{f"bias@{int(H)}": float(per_h.loc[H, "mean"] - H) for H in HEIGHTS},
                         **{f"std@{int(H)}": float(per_h.loc[H, "std"]) for H in HEIGHTS}})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "summary.csv", index=False)
    print(summ[["scenario", "estimator", "slope", "intercept", "mae", "bias", "rmse"]].round(3))
    print("CRB(H) mm:", dict(zip(HEIGHTS, np.round(crb, 3))))

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, scen in zip(axs[:2], ["physics_ideal", "physics_mismatch"]):
        g = res_df[res_df.scenario == scen]
        for col, lab in [("H_phys", "physics fit"), ("H_b2", "B2 leading edge"), ("H_b3", "B3 energy (99-scaled)")]:
            m = g.groupby("H")[col].agg(["mean", "std"])
            ax.errorbar(m.index, m["mean"], m["std"], marker="o", capsize=3, label=lab)
        ax.plot([30, 190], [30, 190], "k--", lw=0.8)
        ax.set_ylim(0, 230)  # B3 leaves the plot above ~110 mm (strongly non-linear)
        ax.set_xlabel("true H (mm)")
        ax.set_ylabel("estimated H (mm)")
        ax.set_title(f"Synthetic sweep: {scen}", fontsize=9)
        ax.legend(fontsize=7)
    axs[2].semilogy(HEIGHTS, crb, "o-")
    axs[2].set_xlabel("H (mm)")
    axs[2].set_ylabel("CRB std(H) per frame (mm)")
    axs[2].set_title("Cramér-Rao bound (sensor noise only)", fontsize=9)
    savefig(fig, FIGURES_DIR / "sens_sweep.png")

    g = res_df[(res_df.scenario == "physics_mismatch") & (res_df.H == 99.0)]
    fig, ax = plt.subplots(figsize=(5, 4))
    sc = ax.scatter(g["u"], g["v"], c=g["H_phys"] - 99.0, cmap="coolwarm", vmin=-15, vmax=15, s=60)
    plt.colorbar(sc, label="physics error at H=99 (mm)")
    ax.set_xlabel("u (tan)")
    ax.set_ylabel("v (tan)")
    ax.set_title("Position dependence (mismatch scenario)", fontsize=9)
    savefig(fig, FIGURES_DIR / "sens_position.png")

    write_json(out / "results.json", {
        "calibration": info, "crb_mm": dict(zip([str(h) for h in HEIGHTS], crb.tolist())),
        "summary": summ.to_dict(orient="records"), "config": cfg.to_dict(),
        "provenance": provenance([RECORDINGS_DIR / f"{r.name}.h5" for r in recs.values()]),
    })
    print("wrote", out)


if __name__ == "__main__":
    main()
