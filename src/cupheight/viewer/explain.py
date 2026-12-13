"""Qt-free text for the viewer: step-by-step walkthrough of a frame, zone details, file info, summary.

All functions return small HTML snippets (rendered by ``QTextBrowser``) built from a
:class:`~cupheight.viewer.pipeline.PipelineResult`.
"""

from __future__ import annotations

from html import escape

import numpy as np

from .pipeline import FATE_CLUSTER, FATE_NAMES, PipelineResult

OK, BAD, NEUTRAL = "#1a9850", "#d73027", "#555555"


def _num(x, fmt: str = "{:.1f}", none: str = "—") -> str:
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return none
    return fmt.format(xf) if np.isfinite(xf) else none


def headline(res: PipelineResult, frame: int) -> tuple[str, str]:
    """(text, colour) of the reported output for ``frame``."""
    d = res.frames.iloc[frame]
    if d["uq_present"]:
        return f"{d['H_out']:.1f} mm", OK
    if not d["occupied"]:
        return "No vessel", NEUTRAL
    return "Height uncertain", BAD


def frame_steps(res: PipelineResult, frame: int) -> list[dict]:
    """Numbered walkthrough of how the output of ``frame`` is produced (live numbers)."""
    d = res.frames.iloc[frame]
    s = res.settings
    steps: list[dict] = []

    n_far = int(res.calib.far_mask.sum()) if s.presence.exclude_far else 0
    occ = bool(d["occupied"])
    steps.append({"title": "Presence (χ² against the empty scene)", "ok": occ, "text": (
        f"{int(d['n_changed_zones'])} zones have a reduced χ² above {s.presence.zone_chi2:g} "
        f"(need ≥ {s.presence.min_zones}; {n_far} zones that look past the tray are ignored) → "
        + ("<b>vessel present</b>." if occ else "<b>empty tray</b>."))})

    n_c = int(d["n_candidates"])
    thr = res.threshold
    steps.append({"title": "Early-light candidates", "ok": n_c > 0, "text": (
        f"{n_c} zones have extra energy in their <i>pre-tray</i> bins (bins that are empty in the empty scene) "
        f"above the per-zone threshold ({thr.min():.1f}–{thr.max():.1f}). Only light from surfaces above the "
        "tray can land there; only these zones are fitted.")})

    zf = res.zone_fits[res.zone_fits["frame"] == frame]
    n_valid = int(zf["valid"].astype(bool).sum()) if len(zf) else 0
    if len(zf):
        rej = []
        for col, why in [("ok_amp", f"early amplitude a1 &lt; {s.fsb.min_amp:g}"),
                         ("ok_onset", f"onset not ≥ {s.fsb.onset_margin:g} bins before the tray"),
                         ("ok_height", f"height outside {s.fsb.h_min:g}–{s.fsb.h_max:g} mm")]:
            n = int((~zf[col].astype(bool)).sum())
            if n:
                rej.append(f"{n}× {why}")
        text = (f"Two-pulse fit (early pulse + tray-depth pulse + scaled empty template + constant) in {len(zf)} "
                f"zones → <b>{n_valid} valid surfaces</b>"
                + (f"; rejected: {'; '.join(rej)}" if rej else "")
                + ". Each valid zone gives H<sub>z</sub> = D − range·cos θ.")
    else:
        text = "No zone fitted."
    steps.append({"title": "Two-pulse fits per zone", "ok": n_valid > 0, "text": text})

    if np.isfinite(d["H_fit"]):
        mem = np.argwhere(res.fate[frame] >= FATE_CLUSTER)
        hz = sorted(((int(r), int(c), float(res.hz_map[frame, r, c])) for r, c in mem), key=lambda t: -t[2])
        tr, tc_ = int(d["top_row"]), int(d["top_col"])
        lst = ", ".join(f"({r},{c}) {h:.1f}" for r, c, h in hz)
        n_low = n_valid - len(hz)
        text = (f"Highest valid zone ({tr},{tc_}) at {res.hz_map[frame, tr, tc_]:.1f} mm. Zones within "
                f"{s.fsb.agree_mm:g} mm of it: {lst}. Frame height = median = <b>{d['H_fit']:.1f} mm</b> "
                f"(support {int(d['support'])})."
                + (f" {n_low} lower surfaces ignored (inner wall, hand, missed glint…)." if n_low > 0 else ""))
        ok = True
    else:
        text, ok = "No valid surface → this frame has no height.", False
    steps.append({"title": "Highest cluster = rim", "ok": ok, "text": text})

    pres = bool(d["present"])
    if pres:
        text = "Surface found <b>and</b> χ² says occupied → the frame's height enters the temporal window."
    elif d["fsb_found"]:
        text = "A surface was found but presence says empty → frame ignored (gated)."
    else:
        text = "No rim-height surface → frame counts as <i>not present</i> in the window."
    steps.append({"title": "Gate", "ok": pres, "text": text})

    w = res.window_info(frame)
    tc = s.temporal
    head = (f"Last {tc.uq_window_s:g} s = {w['n']} frames, {w['n_present']} present "
            f"({w['frac']:.0%}; need ≥ {tc.uq_min_frac:.0%} and ≥ 2). ")
    if d["uq_present"]:
        text = head + f"{tc.uq_q:.0%} quantile of their heights = <b>{d['H_uq']:.1f} mm</b> → reported."
    elif np.isfinite(d["H_uq"]) and not pres:
        text = head + f"Quantile = {d['H_uq']:.1f} mm, but the current frame is not present → height uncertain."
    elif not occ and w["n_present"] == 0:
        text = head + "No vessel."
    else:
        text = head + "Too few present frames → <b>height uncertain</b>."
    if not w["full"]:
        text += " <i>Window not yet full (the report advises reporting 'height uncertain').</i>"
    steps.append({"title": f"Rolling upper quantile ({tc.uq_window_s:g} s, q = {tc.uq_q:g})",
                  "ok": bool(d["uq_present"]), "text": text})

    if d["settled_present"]:
        st = f"{d['H_settled']:.1f} mm"
    elif d["H_settled"] == 0:
        st = "no cup"
    else:
        st = "abstains (not all frames present or IQR too large)"
    b1 = f"{d['H_b1']:.1f} mm" if d["b1_present"] else "no presence (Study 1 signal rule)"
    steps.append({"title": "Comparisons", "ok": None, "text": (
        f"FSB settled ({tc.settled_window_s:g} s median, IQR &lt; {tc.settled_spread_mm:g} mm): {st}. "
        f"B1 standard ranging (tray − nearest valid distance): {b1}.")})
    return steps


def steps_html(steps: list[dict]) -> str:
    rows = []
    for i, st in enumerate(steps, 1):
        mark, col = ("✓", OK) if st["ok"] is True else (("✗", BAD) if st["ok"] is False else ("•", NEUTRAL))
        rows.append(f"<p style='margin:4px 0'><b style='color:{col}'>{mark} {i}. {escape(st['title'])}</b><br>"
                    f"{st['text']}</p>")
    return "".join(rows)


def zone_html(res: PipelineResult, frame: int, row: int, col: int) -> str:
    """Everything known about one zone in one frame."""
    s, cal, rec = res.settings, res.calib, res.rec
    fate = int(res.fate[frame, row, col])
    chi = res.chi2[frame, row, col]
    E, thr = res.pre_energy[frame, row, col], res.threshold[row, col]
    out = [f"<h3 style='margin:2px'>Zone ({row},{col}) — frame {frame}</h3>",
           f"<p><b>Fate:</b> {FATE_NAMES[fate]}</p><table cellspacing=2>"]

    def tr(name, val, ok=None, hint=""):
        mark = "" if ok is None else (f"<b style='color:{OK}'>✓</b>" if ok else f"<b style='color:{BAD}'>✗</b>")
        out.append(f"<tr><td>{name}</td><td align=right><b>{val}</b></td><td>{mark}</td><td><small>{hint}"
                   "</small></td></tr>")

    far = bool(cal.far_mask[row, col])
    tr("Presence χ²", _num(chi, "{:.2f}"), None if (far and s.presence.exclude_far) else chi > s.presence.zone_chi2,
       "far zone (ignored)" if far and s.presence.exclude_far else f"&gt; {s.presence.zone_chi2:g} counts as changed")
    tr("Pre-tray energy", _num(E, "{:.2f}"), E > thr, f"threshold {thr:.2f}")
    tr("Tray onset", _num(res.tray_onset[row, col], "{:.2f}") + " bin", None, "expected tray-return onset")
    tr("cos θ (zone centre)", _num(res.cosz[row, col], "{:.4f}"))
    z = res.zone_fit(frame, row, col)
    if z is not None:
        tr("Early onset s1", _num(z["s1"], "{:.2f}") + " bin", bool(z["ok_onset"]),
           f"must be &lt; {res.tray_onset[row, col] - s.fsb.onset_margin:.2f}")
        tr("Early amplitude a1", _num(z["a1"], "{:.1f}"), bool(z["ok_amp"]), f"≥ {s.fsb.min_amp:g}")
        tr("Tray pulse s2 / a2", f"{z['s2']:.2f} / {z['a2']:.1f}")
        tr("Template gain g / const c", f"{z['g']:.2f} / {z['c']:.2f}")
        tr("Fit χ² (weighted)", _num(z["chi2"], "{:.1f}"))
        tr("Slant range of s1", _num(z["range_mm"]) + " mm")
        tr("Height H<sub>z</sub>", _num(z["H_z"]) + " mm", bool(z["ok_height"]), f"{s.fsb.h_min:g}–{s.fsb.h_max:g}")
        out.append("</table>")
        out.append(f"<p>H<sub>z</sub> = D − range·cos θ = {cal.tray_depth_mm:.1f} − {z['range_mm']:.1f} × "
                   f"{res.cosz[row, col]:.4f} = <b>{z['H_z']:.1f} mm</b></p>")
    else:
        out.append("</table><p><i>Not fitted (no significant pre-tray energy).</i></p>")
    d = rec.distance[frame, row, col, 0]
    ok = bool(rec.valid[frame, row, col, 0])
    out.append(f"<p><b>Standard ranging:</b> {d:.0f} mm (status {int(rec.status[frame, row, col, 0])}, "
               f"{'valid' if ok else 'invalid'}), signal {rec.signal[frame, row, col, 0]:.0f} kcps/spad. "
               f"Implied height {cal.tray_depth_mm - d:.1f} mm — mixed pixels never show the true rim.</p>")
    return "".join(out)


def info_html(res: PipelineResult) -> str:
    """File, sensor configuration, labels, references and calibration."""
    rec, refs, cal = res.rec, res.refs, res.calib
    t = rec.t
    gaps = int((np.diff(rec.sequence) != 1).sum()) if len(rec.sequence) > 1 else 0
    rate = res.frame_rate
    meta = rec.meta
    rows = [("File", escape(rec.name)), ("SHA-256", rec.sha256[:16] + "…"),
            ("Frames", f"{rec.n_frames} ({t[-1] - t[0]:.2f} s at {rate:.1f} Hz)" if rec.n_frames else "0"),
            ("Sequence gaps", str(gaps)), ("Valid std-ranging", f"{rec.valid[..., 0].mean():.1%}"),
            ("Silicon temperature", f"{np.nanmin(rec.temp_c):.0f}–{np.nanmax(rec.temp_c):.0f} °C"),
            ("Zones × bins", " × ".join(str(x) for x in rec.hist.shape[1:]))]
    if meta:
        rows += [("Manifest", f"{meta.get('vessel', '?')}, {meta.get('motion', '?')}"),
                 ("Label height", f"{meta.get('label_height_mm', float('nan'))} mm")]
    else:
        rows.append(("Manifest", "not in manifest (no label)"))
    html = ["<h3>Recording</h3>", _table(rows)]
    for sec in ("ranging", "cnh"):
        items = [(escape(str(k)), escape(str(v))) for k, v in rec.config.get(sec, {}).items()
                 if not isinstance(v, (dict, list))]
        html += [f"<h4>CONFIG {sec}</h4>", _table(items)]
    html += ["<h3>Empty-scene references</h3>", _table([
        ("Used", ", ".join(refs.names)), ("Excluded (= opened file)", ", ".join(refs.excluded) or "none"),
        ("Calibration", escape(refs.calib_source))])]
    for n in refs.notes:
        html.append(f"<p style='color:{NEUTRAL}'>ℹ {escape(n)}</p>")
    for w in refs.warnings:
        html.append(f"<p style='color:{BAD}'><b>⚠ Configuration mismatch:</b> {escape(w)}</p>")
    html += ["<h3>Calibration</h3>", _table([
        ("Tray depth D", f"{cal.tray_depth_mm:.1f} mm"), ("Bin width", f"{cal.mm_per_bin:.3f} mm"),
        ("k0 (onset = k0 + range / bin)", f"{cal.k0:.3f} bins"), ("IRF box width", f"{cal.irf.width:.2f} bins"),
        ("Noise model var", f"{cal.noise.a:.3f}·m + {cal.noise.b:.2e}·m² + {cal.noise.c:.3f}"),
        ("Far zones (look past tray)", str(int(cal.far_mask.sum()))), ("FoV", f"{cal.fov_deg:g}°")])]
    diff = res.settings.differs_from_report()
    if diff:
        html.append(f"<p style='color:{BAD}'><b>⚠ Settings differ from the report:</b> {', '.join(diff)}</p>")
    else:
        html.append(f"<p style='color:{OK}'>Settings = report defaults.</p>")
    html.append("<p><small>Zone indices are native ST [row, col]; physical orientation is not established."
                "</small></p>")
    return "".join(html)


def summary_html(res: PipelineResult) -> str:
    """Recording-level results (errors only when the manifest knows the label)."""
    s = res.summary
    rows = [("Frames", str(s["n_frames"])), ("χ² occupied", f"{s['occupied_frac']:.0%}"),
            ("FSB surface found", f"{s['fsb_found_frac']:.0%}"), ("Present (gated)", f"{s['present_frac']:.0%}"),
            ("Output reported (upper q)", f"{s['output_frac']:.0%}")]
    html = ["<h3>Recording summary</h3>", _table(rows), "<h4>Estimates</h4>",
            "<table border=1 cellspacing=0 cellpadding=3><tr><th>Output</th><th>n</th><th>Median</th>"
            "<th>Bias</th><th>MAE</th><th>P95 |err|</th></tr>"]
    for key, name in [("upper_q", "FSB upper_q (recommended)"), ("settled", "FSB settled"),
                      ("per_frame", "FSB per frame")]:
        html.append(f"<tr><td>{name}</td><td>{s[f'{key}_n']}</td><td>{_num(s[f'{key}_median'])}</td>"
                    f"<td>{_num(s.get(f'{key}_bias'), '{:+.1f}')}</td><td>{_num(s.get(f'{key}_mae'))}</td>"
                    f"<td>{_num(s.get(f'{key}_p95'))}</td></tr>")
    html.append("</table>")
    lab = s["label_mm"]
    if np.isfinite(lab) and lab > 0:
        html.append(f"<p>Errors against the manifest label {lab:g} mm.</p>")
    elif np.isfinite(lab) and lab == 0:
        html.append(f"<p>Empty-tray recording: false-positive rate of the output = "
                    f"<b>{s['false_positive_frac']:.1%}</b>.</p>")
    else:
        html.append("<p>No label known for this file: bias/MAE not available.</p>")
    return "".join(html)


def _table(rows: list[tuple[str, str]]) -> str:
    return "<table cellspacing=2>" + "".join(f"<tr><td>{k}</td><td><b>{v}</b></td></tr>" for k, v in rows) + \
        "</table>"


def fate_legend_html(colors: dict[int, tuple]) -> str:
    """Legend line for zone-fate colours."""
    parts = []
    for code, name in FATE_NAMES.items():
        r, g, b = colors[code][:3]
        parts.append(f"<span style='background-color:rgb({r},{g},{b});'>&nbsp;&nbsp;&nbsp;</span>&nbsp;{name}")
    return "&nbsp;&nbsp; ".join(parts)


def live_info_html(host: str, endpoints: tuple[str, str], state: str, stats, config_meta: dict | None,
                   refs, ref_info: dict, study_diffs: list[str], ref_diffs: list[str], settings,
                   suspended: str | None) -> str:
    """Connection, live CONFIG, tray reference and calibration of the live viewer."""
    html = ["<h3>Connection</h3>", _table([
        ("Host", escape(host)), ("PUB / REP", escape(" · ".join(endpoints))), ("State", escape(state)),
        ("Frames received", str(stats.frames)), ("Rate", f"{stats.rate_hz:.1f} Hz"),
        ("Sequence gaps", f"{stats.gap_events} ({stats.frames_missing} frames lost)"),
        ("Publisher restarts", str(stats.restarts)), ("Protocol errors", str(stats.protocol_errors)),
        ("Local queue overflows", str(stats.queue_overflows)),
        ("stream_count jumps", f"{stats.stream_jumps} <small>(normal for this publisher)</small>")])]
    if suspended:
        html.append(f"<p style='color:{BAD}'><b>Estimation suspended:</b> {escape(suspended)}</p>")
    if config_meta:
        root = [(k, escape(str(config_meta.get(k)))) for k in ("config_id", "session_start_realtime_ns",
                                                                 "uld_revision", "publisher", "i2c_device")]
        html += ["<h3>Live CONFIG</h3>", _table(root)]
        for sec in ("device", "ranging", "cnh"):
            items = [(escape(str(k)), escape(str(v))) for k, v in config_meta.get(sec, {}).items()
                     if not isinstance(v, (dict, list))]
            html += [f"<h4>{sec}</h4>", _table(items)]
    if study_diffs:
        html.append(f"<p style='color:{BAD}'><b>⚠ Differs from the study recordings</b> (the reported accuracy "
                    "applies only to the study configuration):<br>" + "<br>".join(escape(d) for d in study_diffs)
                    + "</p>")
    elif config_meta:
        html.append(f"<p style='color:{OK}'>Sensor configuration matches the study recordings.</p>")
    html.append("<h3>Tray reference</h3>")
    if refs is None:
        html.append(f"<p style='color:{BAD}'>None — capture the tray (Tray tab) to start estimating.</p>")
    else:
        rep = ref_info.get("report") or {}
        rows = [("Source", escape(refs.calib_source)), ("File", escape(str(ref_info.get("path", "—")))),
                ("Frames", str(refs.recs[0].n_frames))]
        if rep:
            rows.append(("Validation", "passed" if rep.get("passed") else
                         ("<span style='color:%s'>FAILED (accepted anyway)</span>" % BAD)))
        html.append(_table(rows))
        for d in ref_diffs:
            html.append(f"<p style='color:{BAD}'><b>⚠ Live CONFIG differs from the tray reference:</b> "
                        f"{escape(d)}</p>")
        cal = refs.calib
        html += ["<h4>Calibration (from the tray capture)</h4>", _table([
            ("Tray depth D", f"{cal.tray_depth_mm:.1f} mm"), ("Bin width", f"{cal.mm_per_bin:.3f} mm"),
            ("k0", f"{cal.k0:.3f} bins"), ("IRF box width", f"{cal.irf.width:.2f} bins"),
            ("Noise model var", f"{cal.noise.a:.3f}·m + {cal.noise.b:.2e}·m² + {cal.noise.c:.3f}"),
            ("Onset fit RMS", f"{cal.diagnostics.get('onset_rms_resid_radial_bins', float('nan')):.3f} bins"),
            ("Far zones", str(int(cal.far_mask.sum())))])]
    diff = [d for d in settings.differs_from_report() if d != "fit_mode=frame"]
    html.append("<p><small>FSB fits: each frame on its own (live). On the study recordings this reads "
                "0.5–1 mm differently on paper than the report's whole-recording fits; glass is unchanged.</small></p>")
    if diff:
        html.append(f"<p style='color:{BAD}'><b>⚠ Settings differ from the report:</b> {', '.join(diff)}</p>")
    html.append("<p><small>Zone indices are native ST [row, col]; physical orientation is not established."
                "</small></p>")
    return "".join(html)
