"""Figures and computed numbers for ``reports/algorithm_guide_study2.md`` (the FSB algorithm guide).

Runs the recommended Study 2 pipeline (``cupheight.viewer.pipeline.run_pipeline``, which reproduces
``12_fsb_loro`` exactly, including the leave-one-out empty references) on every in-scope recording and
produces didactic figures:

* schematics (geometry, specular-glint geometry), IRF anatomy, calibration maps;
* presence chi^2 maps and class separation, pre-tray energy, two-pulse decompositions, zone fates,
  height ladders, temporal traces;
* analyses: onset separation vs height (identifiability), timing precision vs amplitude (measured vs
  Cramér-Rao bound), and a decomposition of the simulated tall-vessel bias (geometry vs leading-edge blending).

Writes ``reports/figures/guide_*.png`` and ``experiments/<date>_guide/{guide_numbers.json, config.json}``.
"""

from __future__ import annotations

import copy
import json
import time

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap

from cupheight import RECORDINGS_DIR
from cupheight.calib import build_sensor_calib
from cupheight.fit import uvh_to_state
from cupheight.forward_model import GLASS_MUG, PAPER_CUP
from cupheight.fsb import FSBConfig, FSBEstimator, fit_two_pulse
from cupheight.geometry import zone_center_dirs, zone_tan_edges
from cupheight.io import load_all
from cupheight.pulse import binned_pulse, kernel_cdf, pulse
from cupheight.utils import EXPERIMENTS_DIR, FIGURES_DIR, make_run_dir, provenance, seed_everything, write_json
from cupheight.viewer.pipeline import (FATE_CHANGED, FATE_CLUSTER, FATE_FAR, FATE_NAMES, FATE_QUIET, FATE_REJECTED,
                                       FATE_SURFACE, FATE_TOP, ReferenceCache, ViewerSettings, run_pipeline)
from cupheight.viz import plt, savefig

EXAMPLES = {"paper": ("paper_static_00", 40), "glass": ("glass_static_00", 40), "dropout": ("glass_motion_00", 60)}
ROW0_EXAMPLE = ("glass_static_01", 40, (0, 5))
FATE_COLORS = {FATE_FAR: "#bdbdbd", FATE_QUIET: "#f7f7f7", FATE_CHANGED: "#c6dbef", FATE_REJECTED: "#fdae6b",
               FATE_SURFACE: "#9e9ac8", FATE_CLUSTER: "#41ab5d", FATE_TOP: "#006d2c"}
C_EARLY, C_TRAY, C_TMPL, C_TOTAL, C_EMPTY = "#d62728", "#1f77b4", "#9467bd", "k", "#7f7f7f"


# ----------------------------------------------------------------------------- helpers
def records(df: pd.DataFrame) -> list[dict]:
    """JSON-safe list of row dicts (numpy bools/ints converted)."""
    return json.loads(df.to_json(orient="records"))


def kind(name: str) -> str:
    return "empty" if name.startswith("base") else name.split("_")[0]


def zone_map(ax, a: np.ndarray, title: str, fmt: str = "{:.0f}", cmap="viridis", vmin=None, vmax=None):
    """(R,C) zone map with per-cell labels whose colour follows the cell luminance."""
    cm = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    im = ax.imshow(a, cmap=cm, vmin=vmin, vmax=vmax)
    for (r, c), v in np.ndenumerate(a):
        if np.isfinite(v):
            rgb = cm(im.norm(v))[:3]
            lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=6.5, color="k" if lum > 0.55 else "w")
    ax.set_title(title, fontsize=8)
    ax.set_xticks(range(a.shape[1]))
    ax.set_yticks(range(a.shape[0]))
    ax.tick_params(labelsize=6)
    plt.colorbar(im, ax=ax, fraction=0.046)
    return im


def height_axis(ax, cal, cosz: float, zoff: float, label: str = "height of a surface with this onset (mm)"):
    """Secondary top axis: onset bin coordinate -> height above the tray in this zone."""
    D, k0, mpb = cal.tray_depth_mm, cal.k0, cal.mm_per_bin

    def fwd(s):
        return D - (np.asarray(s) - zoff - k0) * mpb * cosz

    def inv(h):
        return (D - np.asarray(h)) / (mpb * cosz) + zoff + k0

    sec = ax.secondary_xaxis("top", functions=(fwd, inv))
    sec.set_xlabel(label, fontsize=7)
    sec.tick_params(labelsize=6)
    return sec


def shade_pre(ax, pre: np.ndarray, **kw):
    for k in np.flatnonzero(pre):
        ax.axvspan(k, k + 1, color="#fff3b0", zorder=0, lw=0, **kw)


def single_fit(res, frame: int, r: int, c: int, use_template: bool) -> dict:
    """Re-run FSB's two-pulse fit for one zone (same initialisation as ``FSBEstimator.zone_fits``)."""
    cal = res.calib
    h = res.rec.hist[frame, r, c]
    hp = h - h[:2].mean()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ht = torch.as_tensor(h[None], device=dev, dtype=torch.float64)
    s1 = torch.as_tensor([np.argmax(hp > 0.5) - 0.3], device=dev, dtype=torch.float64)
    s2 = torch.as_tensor([res.tray_onset[r, c]], device=dev, dtype=torch.float64)
    tm = torch.as_tensor(res.bgp[r, c][None], device=dev, dtype=torch.float64) if use_template else None
    out = {k: float(v.cpu()[0]) for k, v in fit_two_pulse(ht, cal.irf.tensor(), cal.noise, s1, s2, template=tm).items()}
    rng = cal.range_from_onset(out["s1"] - cal.zone_onset_offset[r, c])
    out["H_z"] = float(cal.tray_depth_mm - rng * res.cosz[r, c])
    p = cal.irf.tensor()
    pul = binned_pulse(torch.tensor([out["s1"], out["s2"]], dtype=torch.float64), h.size, p).numpy()
    out["early"] = out["a1"] * pul[0]
    out["tray"] = out["a2"] * pul[1]
    out["template"] = out["g"] * res.bgp[r, c] if use_template else np.zeros_like(h)
    out["const"] = np.full_like(h, out["c"])
    out["total"] = out["early"] + out["tray"] + out["template"] + out["const"]
    return out


def plot_decomposition(ax, res, frame, r, c, title, curves=None, H_true=None):
    """Measured histogram with the fitted two-pulse decomposition of one zone."""
    cal = res.calib
    cv = res.zone_curves(frame, r, c)
    if curves is not None:
        cv = cv | curves
    k = np.arange(cv["measured"].size)
    shade_pre(ax, cv["pre_mask"])
    ax.step(np.r_[k, k[-1] + 1], np.r_[cv["empty"], cv["empty"][-1]], where="post", color=C_EMPTY, lw=1,
            ls=":", label="empty scene")
    ax.errorbar(k + 0.5, cv["measured"], cv["sigma"], fmt="o", ms=3, color="k", lw=0.8, label="measured ±σ")
    if "early" in cv:
        x = k + 0.5
        ax.plot(x, cv["early"], color=C_EARLY, lw=1.6, label="early pulse a₁P(s₁)")
        ax.plot(x, cv["tray"], color=C_TRAY, lw=1.2, label="tray-depth pulse a₂P(s₂)")
        if np.any(cv["template"] != 0):
            ax.plot(x, cv["template"], color=C_TMPL, lw=1.2, label="template g·T")
        ax.plot(x, cv["total"], color=C_TOTAL, lw=1.0, ls="--", label="model total")
        s1 = cv["s1"] if "s1" in cv else float(res.zone_fit(frame, r, c)["s1"])
        ax.axvline(s1, color=C_EARLY, lw=0.8, ls="--")
    ax.axvline(res.tray_onset[r, c], color=C_TRAY, lw=0.8, ls="-.")
    if H_true is not None:
        s_true = (cal.tray_depth_mm - H_true) / (cal.mm_per_bin * res.cosz[r, c]) + cal.zone_onset_offset[r, c] + cal.k0
        ax.axvline(s_true, color="g", lw=0.8, ls=":")
    ax.set_xlim(0, k[-1] + 1)
    ax.set_xlabel("bin coordinate s (CNH bins)", fontsize=7)
    ax.set_ylabel("CNH counts (decoded)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_title(title, fontsize=8)
    height_axis(ax, cal, res.cosz[r, c], cal.zone_onset_offset[r, c])


def fate_map(ax, res, frame, title):
    f = res.fate[frame]
    cmap = ListedColormap([FATE_COLORS[i] for i in range(7)])
    ax.imshow(f, cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, 7.5), 7))
    for (r, c), v in np.ndenumerate(res.hz_map[frame]):
        if np.isfinite(v):
            ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                    color="w" if f[r, c] in (FATE_TOP, FATE_CLUSTER) else "k")
    ax.set_xticks(range(f.shape[1]))
    ax.set_yticks(range(f.shape[0]))
    ax.tick_params(labelsize=6)
    ax.set_xlabel("col", fontsize=7)
    ax.set_ylabel("row", fontsize=7)
    ax.set_title(title, fontsize=8)


# ----------------------------------------------------------------------------- figures
def fig_geometry(cal):
    D = cal.tray_depth_mm
    t = np.tan(np.radians(cal.fov_deg) / 2)
    cup, H, cx = PAPER_CUP, 99.0, 25.0
    zr = D - H
    r_bot = cup.r_top_outer - 0.15 * H
    fig, axs = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    for e in zone_tan_edges(8, cal.fov_deg):
        ax.plot([0, e * D], [0, D], color="#cccccc", lw=0.6, zorder=0)
    ax.plot([-t * D, 0, t * D], [D, 0, D], color="#888888", lw=1)
    ax.plot([-140, 140], [D, D], color="k", lw=2)
    ax.text(-135, D + 9, "tray (D ≈ %.1f mm below the sensor)" % D, fontsize=8)
    xs = [cx - cup.r_top_outer, cx - r_bot, cx + r_bot, cx + cup.r_top_outer]
    ax.plot(xs, [zr, D, D, zr], color="#8c510a", lw=2.5)
    ax.plot([cx - cup.r_top_outer, cx - cup.r_top_inner], [zr, zr], color="#8c510a", lw=4)
    ax.plot([cx + cup.r_top_inner, cx + cup.r_top_outer], [zr, zr], color="#8c510a", lw=4)
    ax.plot(0, 0, "ks", ms=9)
    ax.text(4, -6, "sensor (emitter + SPAD array)", fontsize=8)
    pr = np.array([cx + cup.r_top_outer, zr])
    r = np.hypot(*pr)
    th = np.degrees(np.arctan2(pr[0], pr[1]))
    ax.plot([0, pr[0]], [0, pr[1]], color="#d62728", lw=1.8)
    ax.text(pr[0] * 0.45 + 4, pr[1] * 0.45, f"slant range r = {r:.0f} mm\n(CNH timing)", color="#d62728", fontsize=8)
    ax.plot([0, 0], [0, zr], color="#1f77b4", lw=1, ls="--")
    ax.plot([0, pr[0]], [zr, zr], color="#1f77b4", lw=1, ls="--")
    ax.text(-62, zr * 0.55, f"perpendicular depth\nd = r·cos θ = {zr:.0f} mm", color="#1f77b4", fontsize=8)
    ax.annotate("", xy=(pr[0] + 12, zr), xytext=(pr[0] + 12, D), arrowprops=dict(arrowstyle="<->", color="g"))
    ax.text(pr[0] + 15, (zr + D) / 2, f"H = D − r·cos θ\n= {H:.0f} mm", color="g", fontsize=8)
    arc = mpatches.Arc((0, 0), 60, 60, theta1=90 - th, theta2=90, angle=0, color="k")
    ax.add_patch(arc)
    ax.text(5, 38, f"θ = {th:.1f}°", fontsize=8)
    ax.set_xlim(-140, 140)
    ax.set_ylim(D + 20, -20)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm, sensor frame)")
    ax.set_ylabel("z (mm, down)")
    ax.set_title("(a) Side view: 8 zones across 45°, paper cup 99 mm (to scale)", fontsize=9)
    ax = axs[1]
    for depth, col, lab in [(D, "#999999", "zone grid at the tray"), (zr, "#d62728", "zone grid at rim depth")]:
        e = zone_tan_edges(8, cal.fov_deg) * depth
        for v in e:
            ax.plot([e[0], e[-1]], [v, v], color=col, lw=0.6)
            ax.plot([v, v], [e[0], e[-1]], color=col, lw=0.6)
        ax.plot([], [], color=col, label=lab + f" ({(e[1] - e[0]):.0f} mm/zone)")
    ax.add_patch(mpatches.Circle((cx, 10), cup.r_top_outer, fill=False, color="#8c510a", lw=2.5, label="rim (OD 90)"))
    ax.plot(0, 0, "k+", ms=12)
    ax.text(2, -6, "nadir", fontsize=8)
    e = zone_tan_edges(8, cal.fov_deg) * D
    cen = 0.5 * (e[:-1] + e[1:])
    for i, v in enumerate(cen):
        ax.text(v, e[0] - 6, str(i), ha="center", fontsize=7)
        ax.text(e[0] - 6, v, str(i), va="center", fontsize=7)
    ax.text(0, e[0] - 14, "col", ha="center", fontsize=8)
    ax.text(e[0] - 16, 0, "row", va="center", rotation=90, fontsize=8)
    ax.set_xlim(e[0] - 20, e[-1] + 5)
    ax.set_ylim(e[-1] + 5, e[0] - 20)
    ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("(b) Top view: native [row, col] zone order (orientation not established)", fontsize=9)
    savefig(fig, FIGURES_DIR / "guide_geometry.png")


def fig_anatomy(res_empty, res_p, res_g, fp, fg):
    cal = res_p.calib
    rp, cp = int(res_p.frames.loc[fp, "top_row"]), int(res_p.frames.loc[fp, "top_col"])
    rg, cg = int(res_g.frames.loc[fg, "top_row"]), int(res_g.frames.loc[fg, "top_col"])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    cases = [(axs[0], res_empty, 40, 3, 3, None, "(a) empty tray, zone (3,3)"),
             (axs[1], res_p, fp, rp, cp, 99.0, f"(b) paper cup, rim zone ({rp},{cp})"),
             (axs[2], res_g, fg, rg, cg, 103.0, f"(c) glass mug, glint zone ({rg},{cg})")]
    for ax, res, f, r, c, H, title in cases:
        h = res.rec.hist[f, r, c]
        k = np.arange(h.size)
        shade_pre(ax, res.pre_mask[r, c])
        ax.bar(k, h, width=1, align="edge", color="#9ecae1", edgecolor="#3182bd", lw=0.5, label="measured frame")
        ax.step(np.r_[k, k[-1] + 1], np.r_[res.calib.bg_hist[r, c], res.calib.bg_hist[r, c, -1]], where="post",
                color=C_EMPTY, ls=":", lw=1.2, label="empty-scene mean")
        ax.axvline(res.tray_onset[r, c], color=C_TRAY, ls="-.", lw=1, label="tray onset (calibrated)")
        if H is not None:
            s = (cal.tray_depth_mm - H) / (cal.mm_per_bin * res.cosz[r, c]) + cal.zone_onset_offset[r, c] + cal.k0
            ax.axvline(s, color="g", ls=":", lw=1.2, label=f"expected onset of a {H:.0f} mm rim")
        ax.axvspan(0, 4, color="#eeeeee", zorder=-1)
        ax.text(0.2, ax.get_ylim()[1] * 0.92, "bins 0–3:\nnothing this close", fontsize=7, va="top")
        ax.set_xlim(0, h.size)
        ax.set_xlabel("bin coordinate s (CNH bins; bin k covers [k, k+1))", fontsize=7)
        ax.set_ylabel("CNH counts", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_title(title, fontsize=9)
        sec = ax.secondary_xaxis("top", functions=(lambda s: (np.asarray(s) - cal.k0) * cal.mm_per_bin,
                                                   lambda r_: np.asarray(r_) / cal.mm_per_bin + cal.k0))
        sec.set_xlabel("slant range of a pulse starting here (mm)", fontsize=7)
        sec.tick_params(labelsize=6)
    axs[0].legend(fontsize=6, loc="upper right")
    axs[1].legend(fontsize=6, loc="upper right")
    savefig(fig, FIGURES_DIR / "guide_histogram_anatomy.png")


def fig_irf(cal):
    p = cal.irf.tensor()
    x = torch.linspace(-2, 12, 1401, dtype=torch.float64)
    cdf = kernel_cdf(x, p).numpy()
    pdf = np.gradient(cdf, x.numpy())
    w = cal.irf.w_narrow
    from torch.special import ndtr

    from cupheight.pulse import emg_cdf
    pdf_n = w * np.gradient(ndtr(x / p[2]).numpy(), x.numpy())
    pdf_t = (1 - w) * np.gradient(emg_cdf(x, p[3], p[4]).numpy(), x.numpy())
    T = pulse(x, p).numpy()
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    ax = axs[0]
    ax.plot(x, pdf, "k", label="kernel K")
    ax.plot(x, pdf_n, "--", label=f"narrow Gaussian (w={w:.2f}, σ={cal.irf.sigma_narrow:.2f})")
    ax.plot(x, pdf_t, "--", label=f"EMG tail (σ={cal.irf.sigma_tail:.2f}, τ={cal.irf.tau_tail:.2f})")
    ax.set_xlim(-1.5, 5)
    ax.set_title("(a) timing kernel K(x)", fontsize=9)
    ax.legend(fontsize=6)
    ax = axs[1]
    ax.plot(x, T, "k")
    ax.axvspan(0, cal.irf.width, color="#fde0dd", zorder=0)
    ax.text(1.2, 0.3, f"box width W = {cal.irf.width:.2f} bins\n= {cal.irf.width * cal.mm_per_bin:.0f} mm of range",
            fontsize=7)
    ax.set_title("(b) unit pulse T(x) = box ⊗ K (onset at x = 0)", fontsize=9)
    ax = axs[2]
    k = np.arange(18)
    for s in (4.0, 4.25, 4.5, 4.75, 5.0):
        P = binned_pulse(torch.tensor([s], dtype=torch.float64), 18, p)[0].numpy()
        ax.step(np.r_[k, 18], np.r_[P, P[-1]], where="post", label=f"s = {s:.2f}")
    ax.set_xlim(2, 15)
    ax.set_title("(c) bin-integrated pulse P_k(s): sub-bin shifts", fontsize=9)
    ax.legend(fontsize=6)
    ax = axs[3]
    s = torch.tensor([4.4], dtype=torch.float64, requires_grad=True)
    P = binned_pulse(s, 18, p)[0]
    J = torch.stack([torch.autograd.grad(P[i], s, retain_graph=True)[0][0] for i in range(18)]).numpy()
    ax.bar(k + 0.5, J, width=0.9, color=np.where(J < 0, "#d62728", "#1f77b4"))
    ax.set_xlim(2, 15)
    ax.set_title("(d) ∂P_k/∂s at s = 4.4: timing information\nlives only in the edge bins", fontsize=9)
    for a in axs:
        a.set_xlabel("bins", fontsize=7)
        a.tick_params(labelsize=6)
    savefig(fig, FIGURES_DIR / "guide_irf.png")


def fig_calib_maps(res, est_thr):
    cal = res.calib
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.5))
    zone_map(axs[0, 0], cal.zone_onset_offset, "(a) per-zone onset offset (bins)", "{:+.2f}", "RdBu_r", -0.2, 0.2)
    zone_map(axs[0, 1], res.tray_onset, "(b) predicted tray onset (bins)", "{:.2f}", "viridis")
    first = np.argmax(~res.pre_mask, -1).astype(float)
    zone_map(axs[0, 2], first, "(c) first non-pre-tray bin", "{:.0f}", "magma")
    zone_map(axs[1, 0], est_thr, "(d) FSB candidate threshold on E_z", "{:.1f}", "cividis")
    m = np.where(cal.far_mask, 2, np.where(cal.tray_mask, 1, 0)).astype(float)
    zone_map(axs[1, 1], m, "(e) masks: 1 = clean tray (IRF/range fit), 2 = far, 0 = other", "{:.0f}",
             ListedColormap(["#fee8c8", "#a1d99b", "#969696"]), -0.5, 2.5)
    zone_map(axs[1, 2], cal.bg_hist.max(-1), "(f) empty-scene peak (counts)", "{:.0f}", "viridis")
    savefig(fig, FIGURES_DIR / "guide_calibration_maps.png")


def fig_presence(results, res_e, res_p, res_g, fp, fg):
    s = ViewerSettings().presence
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.3), gridspec_kw={"width_ratios": [1, 1, 1, 1.4]})
    for ax, res, f, title in [(axs[0], res_e, 40, "(a) empty tray"), (axs[1], res_p, fp, "(b) paper cup"),
                              (axs[2], res_g, fg, "(c) glass mug")]:
        chi = np.log10(np.clip(res.chi2[f], 1e-2, None))
        chi = np.where(res.calib.far_mask, np.nan, chi)
        zone_map(ax, chi, f"{title}: log10 χ²ᵣ (far zones blank)", "{:.1f}", "inferno", -1, 3.5)
        for r, c in np.argwhere(res.changed[f]):
            ax.add_patch(mpatches.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="c", lw=1.5))
    ax = axs[3]
    order = sorted(results, key=lambda n: ({"empty": 0, "glass": 1, "paper": 2}[kind(n)], n))
    colors = {"empty": "#7f7f7f", "glass": "#1f77b4", "paper": "#d95f02"}
    for i, n in enumerate(order):
        y = results[n].frames["n_changed_zones"].to_numpy()
        ax.plot(np.full(y.size, i) + np.random.default_rng(i).uniform(-0.25, 0.25, y.size), y, ".", ms=2,
                color=colors[kind(n)])
    ax.axhline(s.min_zones - 0.5, color="r", lw=1, ls="--")
    ax.text(0.2, s.min_zones + 1, f"decision: ≥ {s.min_zones} zones with χ²ᵣ > {s.zone_chi2:g}", color="r", fontsize=7)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=75, fontsize=6)
    ax.set_ylabel("changed zones per frame", fontsize=7)
    ax.set_title("(d) all frames, all recordings (empty: leave-one-out reference)", fontsize=9)
    savefig(fig, FIGURES_DIR / "guide_presence.png")


def fig_glint_geometry(cal):
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.2))
    ax = axs[0]
    D = cal.tray_depth_mm
    H = 103.0
    d = D - H
    cyc, rho, a = -20.0, 40.0, 6.0  # lip radius exaggerated (real ≈ 1 mm)
    ax.plot([-120, 120], [D, D], "k", lw=2)
    ax.plot(0, 0, "ks", ms=9)
    ax.plot([0, 0], [0, D], color="#999999", ls=":", lw=1)
    ax.text(2, D - 6, "nadir", fontsize=8)
    ax.plot([cyc, cyc], [d - 15, D], color="#8c510a", ls="-.", lw=0.8)
    ax.text(cyc + 2, D - 20, "cup axis", fontsize=8, color="#8c510a")
    for sgn, name in [(1, "near glint"), (-1, "far glint")]:
        cx = cyc + sgn * rho
        ax.add_patch(mpatches.Circle((cx, d), a, fill=False, color="#1f77b4", lw=1.5))
        ax.plot([cx - sgn * 0, cx], [d, D], color="#9ecae1", lw=1)
        L = np.hypot(cx, d)
        gx, gz = cx - a * cx / L, d - a * d / L
        ax.plot([0, gx], [0, gz], color="#d62728", lw=1.2)
        ax.annotate("", xy=(gx - 18 * cx / L, gz - 18 * d / L), xytext=(gx, gz),
                    arrowprops=dict(arrowstyle="->", color="g", lw=1.5))
        ax.plot(gx, gz, "*", color="gold", ms=14, mec="k")
        ax.text(gx + 6 * sgn, gz - 12, name, fontsize=8, ha="center")
        th = np.radians(55)
        px, pz = cx + a * np.sin(th) * sgn, d - a * np.cos(th)
        ax.plot([0, px], [0, pz], color="#bbbbbb", lw=0.8, ls="--")
    ax.text(-115, 205, "lip cross-sections (radius exaggerated ×5)\nred: specular rays (normal ∥ ray)\n"
                      "grey dashed: other lip points reflect elsewhere", fontsize=7.5)
    ax.set_xlim(-120, 120)
    ax.set_ylim(D + 12, -15)
    ax.set_aspect("equal")
    ax.set_title("(a) side view in the vertical plane through the sensor and the cup axis", fontsize=9)
    ax.set_xlabel("y (mm)")
    ax.set_ylabel("z (mm, down)")
    ax = axs[1]
    e = zone_tan_edges(8, cal.fov_deg) * d
    for v in e:
        ax.plot([e[0], e[-1]], [v, v], color="#cccccc", lw=0.6)
        ax.plot([v, v], [e[0], e[-1]], color="#cccccc", lw=0.6)
    cxy = np.array([8.0, cyc])
    ang = np.linspace(0, 2 * np.pi, 400)
    ax.plot(cxy[0] + rho * np.cos(ang), cxy[1] + rho * np.sin(ang), color="#8c510a", lw=2.5, label="rim")
    u = cxy / np.linalg.norm(cxy)
    ax.plot([cxy[0] - 70 * u[0], cxy[0] + 70 * u[0]], [cxy[1] - 70 * u[1], cxy[1] + 70 * u[1]], "g--", lw=1,
            label="vertical plane through nadir and axis")
    pitch = e[1] - e[0]
    for sgn in (1, -1):
        g = cxy + sgn * rho * u
        col, row = int((g[0] - e[0]) // pitch), int((g[1] - e[0]) // pitch)
        ax.add_patch(mpatches.Rectangle((e[col], e[row]), pitch, pitch, color="gold", alpha=0.5))
        ax.plot(*g, "*", color="gold", ms=16, mec="k")
        ax.text(g[0] + 4, g[1] + (8 if sgn > 0 else -5), f"glint → zone ({row},{col})", fontsize=8)
    ax.plot(0, 0, "k+", ms=12)
    ax.text(2, -3, "nadir", fontsize=8)
    ax.plot(*cxy, "x", color="#8c510a")
    ax.set_xlim(e[0], e[-1])
    ax.set_ylim(e[-1], e[0])
    ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title(f"(b) top view at rim depth ({d:.0f} mm): only 2 rim points can glint", fontsize=9)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    savefig(fig, FIGURES_DIR / "guide_glint_geometry.png")


def fig_pre_energy(res_p, res_g, fp, fg):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    zone_map(axs[0], res_p.threshold, "(a) per-zone threshold max(1.5, 3·max E_empty)", "{:.1f}", "cividis")
    for ax, res, f, title in [(axs[1], res_p, fp, "(b) paper"), (axs[2], res_g, fg, "(c) glass")]:
        E = res.pre_energy[f]
        zone_map(ax, np.log10(np.clip(E, 0.1, None)), f"{title}: log10 pre-tray energy E_z (cyan: > threshold)",
                 "{:.1f}", "viridis", -1, 2.7)
        for r, c in np.argwhere(E > res.threshold):
            ax.add_patch(mpatches.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="c", lw=1.5))
    savefig(fig, FIGURES_DIR / "guide_pre_energy.png")


def fig_two_pulse(res_p, res_g, res_r0, res_d, fp, fg, fr0, fd, zone_r0):
    zf_p = res_p.zone_fits[res_p.zone_fits.frame == fp]
    rp, cp = int(res_p.frames.loc[fp, "top_row"]), int(res_p.frames.loc[fp, "top_col"])
    rej = zf_p[~zf_p.valid.astype(bool) & ~zf_p.ok_height.astype(bool)].sort_values("a1", ascending=False).iloc[0]
    rg, cg = int(res_g.frames.loc[fg, "top_row"]), int(res_g.frames.loc[fg, "top_col"])
    zf_d = res_d.zone_fits[(res_d.zone_fits.frame == fd) & res_d.zone_fits.valid.astype(bool)]
    hand = zf_d[(zf_d.row >= 5) & (zf_d.H_z < 70)].sort_values("a1", ascending=False)
    hand = hand.iloc[0] if len(hand) else zf_d.sort_values("H_z").iloc[0]
    r0, c0 = zone_r0
    nt = single_fit(res_r0, fr0, r0, c0, use_template=False)
    wt = res_r0.zone_fit(fr0, r0, c0)
    fig, axs = plt.subplots(2, 3, figsize=(17, 9.5))
    zp = res_p.zone_fit(fp, rp, cp)
    plot_decomposition(axs[0, 0], res_p, fp, rp, cp,
                       f"(a) paper rim zone ({rp},{cp}): H_z = {zp.H_z:.1f} mm, a₁ = {zp.a1:.0f} → valid", H_true=99)
    rr, rc = int(rej.row), int(rej.col)
    why = [n for n, k in (("onset too close to tray", "ok_onset"), ("H_z < h_min", "ok_height"), ("a₁ too small", "ok_amp"))
           if not bool(rej[k])]
    plot_decomposition(axs[0, 1], res_p, fp, rr, rc,
                       f"(b) paper interior ({rr},{rc}): H_z = {rej.H_z:.1f} mm → rejected ({', '.join(why)})",
                       H_true=99)
    zg = res_g.zone_fit(fg, rg, cg)
    plot_decomposition(axs[0, 2], res_g, fg, rg, cg,
                       f"(c) glass glint ({rg},{cg}): H_z = {zg.H_z:.1f} mm, a₁ = {zg.a1:.1f}", H_true=103)
    plot_decomposition(axs[1, 0], res_r0, fr0, r0, c0,
                       f"(d) glass row-0 glint ({r0},{c0}) WITH template: H_z = {wt.H_z:.1f} mm", H_true=103)
    plot_decomposition(axs[1, 1], res_r0, fr0, r0, c0,
                       f"(e) same zone WITHOUT template: H_z = {nt['H_z']:.1f} mm", H_true=103,
                       curves={k: nt[k] for k in ("early", "tray", "template", "const", "total", "s1")})
    hr, hc = int(hand.row), int(hand.col)
    plot_decomposition(axs[1, 2], res_d, fd, hr, hc,
                       f"(f) glass motion, hand zone ({hr},{hc}): H_z = {hand.H_z:.1f} mm (lower surface)", H_true=103)
    axs[0, 0].legend(fontsize=6, loc="upper right")
    fig.text(0.5, 0.005, "yellow: pre-tray bins · blue dash-dot: calibrated tray onset · red dashed: fitted s₁ · "
             "green dotted: onset expected for the true rim height", ha="center", fontsize=8)
    savefig(fig, FIGURES_DIR / "guide_two_pulse_fits.png")
    return {"paper_rim_zone": [rp, cp], "paper_rejected_zone": [rr, rc], "glass_glint_zone": [rg, cg],
            "row0_zone": [r0, c0], "row0_frame": fr0, "row0_with_template": float(wt.H_z),
            "row0_without_template": nt["H_z"], "hand_zone": [hr, hc], "hand_H_z": float(hand.H_z)}


def fig_fates(res_p, res_g, res_d, fp, fg, fd):
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.3))
    for ax, res, f, t in [(axs[0], res_p, fp, "paper static"), (axs[1], res_g, fg, "glass static"),
                          (axs[2], res_d, fd, "glass motion (hand; glint missed)")]:
        d = res.frames.loc[f]
        fate_map(ax, res, f, f"{t}, frame {f}: H_fit = {d.H_fit:.1f} mm, support {int(d.support)}")
    handles = [mpatches.Patch(color=FATE_COLORS[i], label=FATE_NAMES[i]) for i in range(7)]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(FIGURES_DIR / "guide_zone_fates.png", dpi=130)
    plt.close(fig)


def fig_ladder(results, res_p, res_g, res_d, fp, fg, fd, agree):
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.6), gridspec_kw={"width_ratios": [1.3, 0.7, 1, 1.3]})
    for ax, res, f, truth, t in [(axs[0], res_p, fp, 99, "(a) paper static"), (axs[1], res_g, fg, 103, "(b) glass static"),
                                 (axs[2], res_d, fd, 103, "(c) glass motion, glint missed")]:
        zf = res.zone_fits[(res.zone_fits.frame == f) & res.zone_fits.valid.astype(bool)].sort_values("H_z",
                                                                                                       ascending=False)
        hz = zf.H_z.to_numpy()
        top = hz[0]
        inc = hz >= top - agree
        x = np.arange(hz.size)
        ax.axhspan(top - agree, top, color="#c7e9c0", zorder=0, label=f"agreement window ({agree:g} mm)")
        ax.bar(x[inc], hz[inc], color="#41ab5d", width=0.7, label="rim cluster")
        ax.bar(x[~inc], hz[~inc], color="#9e9ac8", width=0.7, label="lower surfaces")
        ax.axhline(np.median(hz[inc]), color="k", lw=1.2, label=f"cluster median {np.median(hz[inc]):.1f}")
        ax.axhline(truth, color="g", lw=1, ls="--", label=f"tape-measure {truth} mm")
        ax.set_xticks(x)
        ax.set_xticklabels([f"({r},{c})" for r, c in zip(zf.row, zf.col)], rotation=90, fontsize=5.5)
        ax.set_ylabel("H_z (mm)", fontsize=7)
        ax.set_title(f"{t}, frame {f}", fontsize=9)
        ax.legend(fontsize=6, loc="upper right")
    rows = []
    for n, res in results.items():
        if kind(n) != "paper":
            continue
        zf = res.zone_fits[res.zone_fits.valid.astype(bool)]
        for f, g in zf.groupby("frame"):
            hz = np.sort(g.H_z.to_numpy())[::-1]
            cl = hz[hz >= hz[0] - agree]
            rows.append({"max": hz[0] - 99, "top3": np.median(cl[:3]) - 99, "cluster": np.median(cl) - 99})
    df = pd.DataFrame(rows)
    ax = axs[3]
    bins = np.arange(-12, 16, 1)
    for col, c in [("max", "#d62728"), ("top3", "#ff7f0e"), ("cluster", "#2ca02c")]:
        ax.hist(df[col], bins=bins, histtype="step", lw=1.5, color=c,
                label=f"{col}: bias {df[col].mean():+.1f}, sd {df[col].std():.1f} mm")
    ax.set_xlabel("per-frame error vs 99 mm (paper, all 8 recordings)", fontsize=7)
    ax.set_title("(d) why the median of the cluster, not the maximum", fontsize=9)
    ax.legend(fontsize=7)
    savefig(fig, FIGURES_DIR / "guide_height_ladder.png")
    return {k: {"bias": float(df[k].mean()), "sd": float(df[k].std()), "mae": float(df[k].abs().mean())}
            for k in ("max", "top3", "cluster")}


def min_detectable_height(res, cfg: FSBConfig, a1: float) -> np.ndarray:
    """(R,C) lowest height whose rim pulse (amplitude a1) passes the energy gate and the onset/height checks."""
    cal = res.calib
    p = cal.irf.tensor()
    Hs = np.arange(5.0, 200.0, 0.5)
    out = np.full(res.pre_mask.shape[:2], np.nan)
    for r in range(out.shape[0]):
        for c in range(out.shape[1]):
            s = cal.k0 + cal.zone_onset_offset[r, c] + (cal.tray_depth_mm - Hs) / (cal.mm_per_bin * res.cosz[r, c])
            P = binned_pulse(torch.as_tensor(s), res.pre_mask.shape[-1], p).numpy()
            E = a1 * (P * res.pre_mask[r, c][None]).sum(-1)
            ok = (E > res.threshold[r, c]) & (s < res.tray_onset[r, c] - cfg.onset_margin) & (Hs >= cfg.h_min)
            if ok.any():
                out[r, c] = Hs[np.argmax(ok)]
    return out


def fig_identifiability(cal, cfg: FSBConfig, res):
    mpb = cal.mm_per_bin
    cosz = zone_center_dirs(8, 8, cal.fov_deg)[..., 2]
    H = np.linspace(0, 200, 401)
    fig, axs = plt.subplots(1, 3, figsize=(20, 4.8), gridspec_kw={"width_ratios": [1, 1, 0.75]})
    ax = axs[0]
    for cz, lab in [(cosz.max(), "centre zone"), (np.median(cosz), "median zone"), (cosz.min(), "corner zone")]:
        ax.plot(H, H / (mpb * cz), label=f"{lab} (cos θ = {cz:.3f})")
    ax.axhline(cfg.onset_margin, color="r", ls="--", lw=1)
    ax.text(150, cfg.onset_margin + 0.1, f"onset_margin = {cfg.onset_margin} bins", color="r", fontsize=7)
    ax.axhline(cal.irf.width, color="k", ls=":", lw=1)
    ax.text(5, cal.irf.width + 0.1, f"box width W = {cal.irf.width:.2f} bins: rim and tray pulses overlap below this",
            fontsize=7)
    ax.axvline(cfg.h_min, color="grey", lw=1)
    ax.text(cfg.h_min + 2, 2.5, f"h_min = {cfg.h_min:g} mm", fontsize=7, rotation=90)
    ax.set_xlabel("vessel height H (mm)")
    ax.set_ylabel("tray onset − rim onset (bins)")
    ax.set_title("(a) separation of the rim and tray pulses: Δs ≈ H / (Δ·cos θ)", fontsize=9)
    ax.legend(fontsize=7)
    ax = axs[1]
    p = cal.irf.tensor()
    k = np.arange(18)
    s_tray = 7.1
    for i, h in enumerate((20, 40, 60, 100, 140)):
        s1 = s_tray - h / mpb
        P = (20 * binned_pulse(torch.tensor([s1], dtype=torch.float64), 18, p)[0]
             + 40 * binned_pulse(torch.tensor([s_tray], dtype=torch.float64), 18, p)[0]).numpy()
        ax.step(np.r_[k, 18], np.r_[P, P[-1]] + i * 25, where="post", label=f"H = {h} mm (Δs = {h / mpb:.2f})")
        ax.axvline(s1, ymin=0, ymax=1, color=f"C{i}", lw=0.6, ls=":")
    ax.set_xlabel("bin coordinate s")
    ax.set_ylabel("counts (offset per curve)")
    ax.set_title("(b) noiseless rim (a₁ = 20) + tray (a₂ = 40) histograms at nadir", fontsize=9)
    ax.legend(fontsize=7)
    mdh = {a: min_detectable_height(res, cfg, a) for a in (5.0, 20.0)}
    zone_map(axs[2], mdh[20.0], "(c) lowest detectable rim height (mm), a₁ = 20", "{:.0f}", "magma_r", 10, 60)
    savefig(fig, FIGURES_DIR / "guide_identifiability.png")
    return {f"a1={a:g}": np.round(v, 1) for a, v in mdh.items()}


def crb_sigma_s(cal, a1: float, a2: float, ds: float, s2: float = 7.1, B: int = 18) -> float:
    """Cramér-Rao bound on s1 (bins) for the 5-parameter model a1 P(s1) + a2 P(s2) + c (sensor noise model)."""
    p = cal.irf.tensor()
    x = torch.tensor([a1, s2 - ds, a2, s2, 0.0], dtype=torch.float64, requires_grad=True)

    def f(x):
        P = binned_pulse(x[[1, 3]], B, p)
        return x[0] * P[0] + x[2] * P[1] + x[4]

    J = torch.autograd.functional.jacobian(f, x)
    m = f(x).detach()
    var = torch.as_tensor(cal.noise.var(m.numpy())) + 0.02
    I = (J / var[:, None]).T @ J
    return float(torch.linalg.pinv(I)[1, 1].sqrt())


def fig_precision(results, cal):
    rows = []
    for n, res in results.items():
        if "static" not in n:
            continue
        zf = res.zone_fits[res.zone_fits.valid.astype(bool)]
        for (r, c), g in zf.groupby(["row", "col"]):
            if len(g) >= 30:
                rows.append({"rec": n, "material": kind(n), "row": r, "col": c, "n": len(g), "a1": g.a1.median(),
                             "sd": g.H_z.std(), "mad_sd": 1.4826 * np.median(np.abs(g.H_z - g.H_z.median()))})
    df = pd.DataFrame(rows)
    a = np.logspace(np.log10(2), np.log10(400), 40)
    crb = {a2: np.array([crb_sigma_s(cal, ai, a2, 2.7) * cal.mm_per_bin * 0.97 for ai in a]) for a2 in (10, 100)}
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for m, c in [("paper", "#d95f02"), ("glass", "#1f77b4")]:
        g = df[df.material == m]
        ax.scatter(g.a1, g.mad_sd, s=14, color=c, alpha=0.7, label=f"{m}: per-zone robust sd of H_z (static)")
    for a2, ls in [(10, "-"), (100, "--")]:
        ax.plot(a, crb[a2], "k", ls=ls, label=f"Cramér–Rao bound, tray a₂ = {a2}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("early-pulse amplitude a₁ (counts)")
    ax.set_ylabel("height sd per zone per frame (mm)")
    ax.set_title("Timing precision: measured vs bound (Δs = 2.7 bins ≈ 100 mm)", fontsize=9)
    ax.legend(fontsize=7)
    savefig(fig, FIGURES_DIR / "guide_timing_precision.png")
    tab = {f"a1={ai:g}": {f"a2={a2}": crb_sigma_s(cal, ai, a2, 2.7) * cal.mm_per_bin * 0.97 for a2 in (10, 100)}
           for ai in (3, 5, 10, 30, 100, 300)}
    return {"crb_sigma_H_mm": tab, "measured": records(df.round(3))}


def fig_tall_bias(base, pstatic):
    """Decompose the simulated tall-vessel FSB bias for glass into geometry and leading-edge blending."""
    import cupheight.synth as S
    from cupheight.glass_model import GlassForwardModel

    cal = build_sensor_calib(base, noise_recs=base + pstatic)
    gfm = GlassForwardModel(cal, n_sub=12)
    fsb = FSBEstimator(cal)
    fsb.fit_empty_stats(base)
    cosz = zone_center_dirs(8, 8, cal.fov_deg)[..., 2]
    te = zone_tan_edges(8, cal.fov_deg)
    pitch = te[1] - te[0]
    prior = copy.deepcopy(S.GLASS_PRIOR)
    S.GLASS_PRIOR.update(extra_glints=(0, 0), glint_prob=1.0, spill=(0.0, 0.0))
    rng = np.random.default_rng(0)
    gen = torch.Generator(device=gfm.dev).manual_seed(0)
    rho_mid = 0.5 * (GLASS_MUG.r_top_inner + GLASS_MUG.r_top_outer)
    rows = []
    try:
        for H in (40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0, 180.0):
            for p in range(20):
                uvh = torch.tensor([[rng.uniform(-0.25, 0.2), rng.uniform(-0.3, 0.1), H]], device=gfm.dev,
                                   dtype=gfm.dt)
                h0 = render_glass_det(gfm, uvh, gen, rng)
                s = uvh_to_state(gfm, uvh)[0].cpu().numpy()
                rr = np.hypot(s[0], s[1])
                u = np.array([s[0], s[1]]) / max(rr, 1e-6)
                geo = {}
                for sgn in (-1.0, 1.0):
                    pt = np.array([s[0] + sgn * rho_mid * u[0], s[1] + sgn * rho_mid * u[1], gfm.D - H])
                    ps = pt @ gfm.rot.cpu().numpy().astype(float)
                    col = int(np.floor((ps[0] / ps[2] - te[0]) / pitch))
                    row = int(np.floor((ps[1] / ps[2] - te[0]) / pitch))
                    if 0 <= row < 8 and 0 <= col < 8:
                        r = np.linalg.norm(ps)
                        geo[(row, col)] = {"Hz_geo": cal.tray_depth_mm - r * cosz[row, col],
                                           "angle": r * (ps[2] / r - cosz[row, col]),
                                           "tilt": (cal.tray_depth_mm - ps[2]) - H}
                zf = fsb.zone_fits(h0.cpu().numpy().astype(float)[None])
                zf = zf[zf.valid.astype(bool)]
                for (row, col), gg in geo.items():
                    z = zf[(zf.row == row) & (zf.col == col)]
                    if len(z):
                        rows.append({"H": H, "pos": p, "row": row, "col": col, "err_fit": float(z.H_z.iloc[0]) - H,
                                     "err_geo": gg["Hz_geo"] - H, "angle": gg["angle"], "tilt": gg["tilt"]})
    finally:
        S.GLASS_PRIOR.clear()
        S.GLASS_PRIOR.update(prior)
    df = pd.DataFrame(rows)
    df["blend"] = df["err_fit"] - df["err_geo"]
    top = df.loc[df.groupby(["H", "pos"])["err_fit"].idxmax()]
    st = top.groupby("H")[["err_fit", "err_geo", "angle", "tilt", "blend"]].median()
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axs[0]
    for col, lab, c in [("err_fit", "FSB error (noiseless simulator)", "k"), ("angle", "zone-centre angle term", "#1f77b4"),
                        ("tilt", "tray-tilt term (FSB ignores tilt)", "#9467bd"),
                        ("blend", "leading-edge blending (fit − geometry)", "#d62728")]:
        ax.plot(st.index, st[col], "o-", color=c, label=lab)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("simulated vessel height H (mm)")
    ax.set_ylabel("median error of the highest glint zone (mm)")
    ax.set_title("(a) glass: decomposition of the noiseless FSB error (20 positions per H)", fontsize=9)
    ax.legend(fontsize=7)
    ax = axs[1]
    ex = blend_example(gfm, fsb, cal, cosz, te, pitch, rho_mid)
    k = np.arange(ex["total"].size) + 0.5
    for key, lab, c in [("glint", "rim glint (point)", "#d62728"), ("cav", "inner wall / cavity light", "#ff7f0e"),
                        ("tray", "through-glass + visible tray", "#1f77b4"), ("total", "total", "k")]:
        ax.plot(k, ex[key], color=c, lw=1.6 if key != "total" else 1.0, ls="-" if key != "total" else "--", label=lab)
    ax.plot(k, ex["early_fit"], color="#d62728", lw=1, ls=":", label="fitted early pulse a₁P(s₁)")
    ax.axvline(ex["s_true"], color="g", lw=1.2, label=f"true rim onset (H = {ex['H']:.0f})")
    ax.axvline(ex["s1"], color="#d62728", lw=1.2, ls="--", label=f"fitted s₁ → H_z = {ex['H_z']:.1f}")
    ax.set_xlim(0, 12)
    ax.set_xlabel("bin coordinate s")
    ax.set_ylabel("counts (noiseless simulator)")
    ax.set_title(f"(b) H = {ex['H']:.0f} mm, zone ({ex['row']},{ex['col']}): rim + inner-wall light form one early "
                 "pulse", fontsize=9)
    ax.legend(fontsize=7)
    savefig(fig, FIGURES_DIR / "guide_tall_vessel_bias.png")
    return {"median_by_H": records(st.round(2).reset_index()), "n_rows": int(len(df)),
            "example": {k_: v for k_, v in ex.items() if np.ndim(v) == 0}}


@torch.no_grad()
def blend_example(gfm, fsb, cal, cosz, te, pitch, rho_mid, uv=(0.1, -0.09), H=160.0, glint_amp=30.0):
    """Deterministic glass frame (default nuisance) with one analytic glint per meridian rim point."""
    from cupheight.glass_model import GLASS_NUISANCE_SPEC
    from cupheight.synth import make_nuisance
    nu = make_nuisance({k: v[0] for k, v in GLASS_NUISANCE_SPEC.items()} | {"rho_glint": 0.0}, gfm.dev,
                       GLASS_NUISANCE_SPEC)
    s = uvh_to_state(gfm, torch.tensor([[uv[0], uv[1], H]], device=gfm.dev, dtype=gfm.dt))
    comps = gfm.components(s, nu)
    parts = {"cav": (nu["rho_cav"] * comps["cav"])[0], "base": (nu["rho_base"] * comps["base"])[0],
             "tray": (comps["bg"] + nu["through_gain"] * comps["through"])[0]}
    parts = {k: v.double().cpu().numpy() for k, v in parts.items()}
    glint = np.zeros_like(parts["tray"])
    sx, sy = (float(v) for v in s[0, :2])
    u = np.array([sx, sy]) / max(np.hypot(sx, sy), 1e-6)
    p = cal.irf.tensor()
    rot = gfm.rot.cpu().numpy().astype(float)
    onsets = {}
    for sgn in (-1.0, 1.0):
        ps = np.array([sx + sgn * rho_mid * u[0], sy + sgn * rho_mid * u[1], gfm.D - H]) @ rot
        col = int(np.floor((ps[0] / ps[2] - te[0]) / pitch))
        row = int(np.floor((ps[1] / ps[2] - te[0]) / pitch))
        if 0 <= row < 8 and 0 <= col < 8:
            on = cal.k0 + np.linalg.norm(ps) / cal.mm_per_bin + cal.zone_onset_offset[row, col]
            glint[row, col] += glint_amp * binned_pulse(torch.tensor([on], dtype=torch.float64), glint.shape[-1], p)[0].numpy()
            onsets[(row, col)] = on
    total = parts["tray"] + parts["cav"] + parts["base"] + glint
    zf = fsb.zone_fits(total[None])
    zf = zf[zf.valid.astype(bool)]
    best = None
    for (row, col), on in onsets.items():
        z = zf[(zf.row == row) & (zf.col == col)]
        if len(z) and (best is None or z.H_z.iloc[0] - H < best[2]):
            best = (row, col, float(z.H_z.iloc[0]) - H, z.iloc[0], on)
    row, col, _, z, on = best
    early = float(z.a1) * binned_pulse(torch.tensor([float(z.s1)], dtype=torch.float64), glint.shape[-1], p)[0].numpy()
    return {"row": row, "col": col, "H": H, "H_z": float(z.H_z), "s1": float(z.s1), "s_true": float(on),
            "a1": float(z.a1), "glint": glint[row, col], "cav": parts["cav"][row, col] + parts["base"][row, col],
            "tray": parts["tray"][row, col], "total": total[row, col], "early_fit": early}


@torch.no_grad()
def render_glass_det(gfm, uvh, gen, rng):
    from cupheight.synth import render_glass
    return render_glass(gfm, uvh, gen, rng, noise=False)[0]


def fig_temporal(results, fd):
    fig, axs = plt.subplots(1, 3, figsize=(18, 4.6), gridspec_kw={"width_ratios": [1.3, 1.3, 0.8]})
    for ax, n, truth in [(axs[0], "glass_motion_00", 103), (axs[1], "paper_motion_00", 99)]:
        d = results[n].frames
        pres = d.present.astype(bool)
        low = pres & (d.H_fit < d.H_uq - 8)
        ax.plot(d.t[pres & ~low], d.H_fit[pres & ~low], "o", ms=3, color="#9ecae1", label="per-frame H_fit")
        ax.plot(d.t[low], d.H_fit[low], "v", ms=5, color="#d62728", label="per-frame, > 8 mm below output")
        ax.plot(d.t, d.H_out, "-", color="k", lw=1.8, label="reported: 1 s upper quantile (q = 0.75)")
        sp = d.settled_present.astype(bool)
        ax.plot(d.t[sp], d.H_settled[sp], "s", ms=3, color="#2ca02c", label="settled (0.5 s median, gated)")
        ax.axhline(truth, color="g", ls="--", lw=1, label=f"tape-measure {truth} mm")
        ax.set_ylim(50, 120)
        ax.set_xlabel("t (s)")
        ax.set_ylabel("height (mm)")
        ax.set_title(n, fontsize=9)
        ax.legend(fontsize=6.5, loc="lower left")
    axs[0].axvline(results["glass_motion_00"].frames.t[fd], color="grey", ls=":", lw=1)
    ax = axs[2]
    res = results["glass_motion_00"]
    w = res.window_info(fd)
    h = np.sort(w["heights"])
    ax.plot(h, np.arange(1, h.size + 1) / h.size, "o-", ms=3)
    for v, lab, c in [(np.quantile(h, 0.75), "q = 0.75 (reported)", "k"), (np.median(h), "median", "#ff7f0e"),
                      (np.mean(h), "mean", "#9467bd")]:
        ax.axvline(v, color=c, lw=1.2, label=f"{lab}: {v:.1f}")
    ax.axvline(103, color="g", ls="--", lw=1)
    ax.set_xlabel("heights of present frames in the window (mm)")
    ax.set_ylabel("empirical CDF")
    ax.set_title(f"window ending at frame {fd} (glass_motion_00)", fontsize=9)
    ax.legend(fontsize=7)
    savefig(fig, FIGURES_DIR / "guide_temporal.png")


# ----------------------------------------------------------------------------- numbers
def worked_example(res, frame: int) -> dict:
    cal = res.calib
    d = res.frames.loc[frame]
    s = res.settings
    zf = res.zone_fits[res.zone_fits.frame == frame].copy()
    E = res.pre_energy[frame]
    cand = [{"row": int(r), "col": int(c), "E": float(E[r, c]), "threshold": float(res.threshold[r, c])}
            for r, c in np.argwhere(E > res.threshold)]
    mem = np.argwhere(res.fate[frame] >= FATE_CLUSTER)
    cluster = sorted(({"row": int(r), "col": int(c), "H_z": float(res.hz_map[frame, r, c])} for r, c in mem),
                     key=lambda x: -x["H_z"])
    out = {"recording": res.rec.name, "frame": frame, "t": float(d.t), "label_mm": res.rec.label_height_mm,
           "presence": {"n_changed_zones": int(d.n_changed_zones), "zone_chi2_threshold": s.presence.zone_chi2,
                        "min_zones": s.presence.min_zones, "chi2_median": float(d.chi2_median),
                        "occupied": bool(d.occupied)},
           "n_candidates": len(cand), "candidates": cand,
           "fits": records(zf.drop(columns=["frame"]).round(4)),
           "n_valid": int(zf.valid.astype(bool).sum()), "cluster": cluster,
           "H_fit": float(d.H_fit), "support": int(d.support), "fsb_found": bool(d.fsb_found),
           "present": bool(d.present), "H_uq": float(d.H_uq), "uq_present": bool(d.uq_present),
           "H_out": float(d.H_out), "H_settled": float(d.H_settled)}
    if np.isfinite(d.H_fit):
        r, c = int(d.top_row), int(d.top_col)
        z = res.zone_fit(frame, r, c)
        out["top_zone"] = {"row": r, "col": c, "s1": float(z.s1), "zone_offset": float(cal.zone_onset_offset[r, c]),
                           "k0": cal.k0, "mm_per_bin": cal.mm_per_bin, "range_mm": float(z.range_mm),
                           "cos_theta": float(res.cosz[r, c]), "D": cal.tray_depth_mm, "H_z": float(z.H_z),
                           "a1": float(z.a1), "tray_onset": float(res.tray_onset[r, c]),
                           "chi2_presence": float(res.chi2[frame, r, c])}
    w = res.window_info(frame)
    out["window"] = {"n": w["n"], "n_present": w["n_present"], "frac": w["frac"], "full": w["full"],
                     "heights": np.round(w["heights"], 2).tolist(), "q75": w["quantile"],
                     "median": float(np.median(w["heights"])) if len(w["heights"]) else None}
    return out


def timing(results, recs, refs):
    """GPU vs CPU cost of the FSB zone fits (the only heavy step)."""
    out = {}
    cal = results["paper_static_00"].calib
    for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        for n in ("paper_static_00", "glass_static_00"):
            est = FSBEstimator(cal, FSBConfig(device=dev))
            est.fit_empty_stats(refs)
            est.zone_fits(recs[n].hist[:5])
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            zf = est.zone_fits(recs[n].hist)
            if dev == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            out[f"{n}|{dev}"] = {"seconds": dt, "frames": recs[n].n_frames, "zone_fits": len(zf),
                                 "ms_per_frame": 1e3 * dt / recs[n].n_frames,
                                 "fits_per_frame": len(zf) / recs[n].n_frames}
    return out


def main() -> None:
    seed_everything(0)
    out = make_run_dir("guide")
    recs = load_all(vessels=("none", "paper", "glass"))
    cache = ReferenceCache()
    settings = ViewerSettings()
    results = {}
    pipe_time = {}
    for n, r in recs.items():
        t0 = time.perf_counter()
        results[n] = run_pipeline(r, settings, cache)
        pipe_time[n] = time.perf_counter() - t0
        print(n, f"{pipe_time[n]:.1f}s", flush=True)
    res_p, fp = results[EXAMPLES["paper"][0]], EXAMPLES["paper"][1]
    res_g, fg = results[EXAMPLES["glass"][0]], EXAMPLES["glass"][1]
    res_d, fd = results[EXAMPLES["dropout"][0]], EXAMPLES["dropout"][1]
    res_e = results["base_black_00"]
    n0, f0, z0 = ROW0_EXAMPLE
    res_r0 = results[n0]
    ok = res_r0.zone_fits[(res_r0.zone_fits.row == z0[0]) & (res_r0.zone_fits.col == z0[1])
                          & res_r0.zone_fits.valid.astype(bool)]
    fr0 = int(ok.frame[ok.frame >= f0].min()) if (ok.frame >= f0).any() else int(ok.frame.min())
    base = [r for n, r in recs.items() if n.startswith("base_")]
    cal = res_p.calib

    fig_geometry(cal)
    fig_anatomy(res_e, res_p, res_g, fp, fg)
    fig_irf(cal)
    fig_calib_maps(res_p, res_p.threshold)
    fig_presence(results, res_e, res_p, res_g, fp, fg)
    fig_glint_geometry(cal)
    fig_pre_energy(res_p, res_g, fp, fg)
    zones = fig_two_pulse(res_p, res_g, res_r0, res_d, fp, fg, fr0, fd, z0)
    fig_fates(res_p, res_g, res_d, fp, fg, fd)
    ladder = fig_ladder(results, res_p, res_g, res_d, fp, fg, fd, settings.fsb.agree_mm)
    min_det = fig_identifiability(cal, settings.fsb, res_p)
    prec = fig_precision(results, cal)
    fig_temporal(results, fd)
    pstatic = [r for n, r in recs.items() if n.startswith("paper_static")]
    tall = fig_tall_bias(base, pstatic)
    print("figures done", flush=True)

    # row-0 template effect on every glass static recording (per-zone median H_z, with vs without template)
    row0 = {}
    for n in [k for k in results if k.startswith("glass_static")]:
        res = results[n]
        est = FSBEstimator(res.calib, FSBConfig(use_template=False, device=settings.fsb.device))
        est.fit_empty_stats(res.refs.recs)
        zt = res.zone_fits[res.zone_fits.valid.astype(bool)]
        zn = est.zone_fits(res.rec.hist)
        zn = zn[zn.valid.astype(bool)]
        for (r, c), g in zt.groupby(["row", "col"]):
            if len(g) >= 20:
                g2 = zn[(zn.row == r) & (zn.col == c)]
                row0[f"{n}|({r},{c})"] = {"n": len(g), "with_template": float(g.H_z.median()),
                                         "without_template": float(g2.H_z.median()) if len(g2) else None}
    # presence class separation
    pres = {}
    for k in ("empty", "glass", "paper"):
        v = np.concatenate([results[n].frames.n_changed_zones.to_numpy() for n in results if kind(n) == k])
        pres[k] = {"min": int(v.min()), "median": float(np.median(v)), "max": int(v.max())}
    # hand / lower surfaces in motion recordings
    hand = {}
    for n in [k for k in results if "motion" in k]:
        zf = results[n].zone_fits
        v = zf[zf.valid.astype(bool) & (zf.row >= 5) & (zf.H_z < 70)]
        hand[n] = {"n": int(len(v)), "H_z_p5": float(v.H_z.quantile(0.05)) if len(v) else None,
                   "H_z_p95": float(v.H_z.quantile(0.95)) if len(v) else None}
    # how often each validity check rejects a fitted zone (all cup recordings)
    rej = {}
    for k in ("paper", "glass"):
        zf = pd.concat([results[n].zone_fits for n in results if kind(n) == k])
        rej[k] = {"fits": int(len(zf)), "valid_frac": float(zf.valid.astype(bool).mean()),
                  **{f"fail_{c}": float((~zf[c].astype(bool)).mean()) for c in ("ok_amp", "ok_onset", "ok_height")}}
    # upward per-frame outliers (frame height > reported output + 5 mm)
    up = {}
    for n, res in results.items():
        d = res.frames
        if kind(n) != "empty":
            m = d.present.astype(bool) & d.H_uq.notna()
            up[n] = float((d.H_fit[m] > d.H_uq[m] + 5).mean())
    per_rec = {n: res.summary for n, res in results.items()}
    sel = json.load(open(sorted(EXPERIMENTS_DIR.glob("*_fsb_loro/selection.json"))[-1]))["selected"]
    nested = pd.Series([f"{v['agree_mm']:g}|{v['top_k']}" for v in sel.values()]).value_counts().to_dict()
    nums = {
        "calibration": {"k0": cal.k0, "mm_per_bin": cal.mm_per_bin, "tray_depth_mm": cal.tray_depth_mm,
                        "tilt_gx": cal.tilt_gx, "tilt_gy": cal.tilt_gy, "irf": cal.irf.to_dict(),
                        "noise": {"a": cal.noise.a, "b": cal.noise.b, "c": cal.noise.c},
                        "diagnostics": cal.diagnostics, "n_tray_zones": int(cal.tray_mask.sum()),
                        "n_far_zones": int(cal.far_mask.sum()), "sources": cal.sources,
                        "zone_offset_rms_bins": float(np.sqrt(np.mean(cal.zone_onset_offset[cal.tray_mask] ** 2))),
                        "threshold_min": float(res_p.threshold.min()), "threshold_max": float(res_p.threshold.max()),
                        "n_threshold_above_floor": int((res_p.threshold > settings.fsb.min_pre_energy).sum()),
                        "cos_min": float(res_p.cosz.min()), "cos_max": float(res_p.cosz.max())},
        "examples": {k: worked_example(results[n], f) for k, (n, f) in EXAMPLES.items()},
        "zones": zones, "row0_template": row0, "presence_classes": pres, "hand_lower_surfaces": hand,
        "ladder_paper": ladder, "precision": prec, "tall_bias": tall, "nested_selection_counts": nested,
        "pipeline_seconds": pipe_time, "timing": timing(results, recs, base), "per_recording": per_rec,
        "min_detectable_height": min_det, "rejections": rej, "upward_outlier_frac": up,
    }
    write_json(out / "guide_numbers.json", nums)
    write_json(out / "config.json", {"examples": EXAMPLES, "row0_example": ROW0_EXAMPLE,
                                     "fsb": settings.fsb.to_dict(), "presence": settings.presence.to_dict(),
                                     "temporal": settings.temporal.to_dict(),
                                     "provenance": provenance([RECORDINGS_DIR / f"{n}.h5" for n in recs])})
    print("wrote", out)


if __name__ == "__main__":
    main()
