"""Headless console mode: live vessel presence and rim height printed per frame (no GUI).

Run with ``python scripts/21_live_viewer.py --headless [--host orangepi] ...``.
"""

from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .client import ClientEvent
from .engine import LiveSession, TrayResult
from .protocol import DEFAULT_HOST, DEFAULT_PUB_PORT, DEFAULT_REP_PORT
from .tray import DEFAULT_TRAY_FRAMES, TRAY_DIR, find_latest_tray, load_tray, save_tray_h5


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--host", default=DEFAULT_HOST, help="sensor SBC host name or IP (default: %(default)s)")
    p.add_argument("--pub-port", type=int, default=DEFAULT_PUB_PORT)
    p.add_argument("--rep-port", type=int, default=DEFAULT_REP_PORT)
    p.add_argument("--tray-frames", type=int, default=DEFAULT_TRAY_FRAMES, help="frames per tray capture")
    p.add_argument("--tray", type=Path, help="use this tray capture / empty-tray .h5 as the reference")
    p.add_argument("--tray-dir", type=Path, default=TRAY_DIR, help="where tray captures are saved/auto-loaded")
    p.add_argument("--history", type=float, default=60.0, help="seconds of history kept (default: %(default)s)")
    p.add_argument("--workers", type=int, default=None, help="FSB fit worker processes (default: auto)")


def outcome(row: pd.Series) -> str:
    if bool(row["uq_present"]):
        return f"{row['H_out']:6.1f} mm"
    if not bool(row["occupied"]):
        return "no vessel"
    return "height uncertain"


def format_row(row: pd.Series) -> str:
    fsb = f"{row['H_fit']:6.1f}/{int(row['support']):2d}" if np.isfinite(row["H_fit"]) else "     —/ 0"
    lat = row.get("latency_ms", np.nan)
    return (f"{int(row['sequence']):8d} {row['t']:8.2f}s  χ²zones {int(row['n_changed_zones']):2d} "
            f"{'OCC' if row['occupied'] else '   '}  FSB {fsb}  →  {outcome(row):<16s}"
            f" {lat:6.0f} ms")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Live cup height (headless): VL53L8CH over ZMQ V2 → FSB estimator")
    add_common_args(p)
    p.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--capture-tray", action="store_true", help="capture a new tray reference even if one exists")
    p.add_argument("--yes", action="store_true", help="start the tray capture without waiting for Enter")
    p.add_argument("--accept-invalid-tray", action="store_true", help="use a tray capture that failed validation")
    p.add_argument("--no-save-tray", action="store_true", help="do not save the tray capture to --tray-dir")
    p.add_argument("--csv", type=Path, help="append per-frame output rows to this CSV")
    p.add_argument("--max-frames", type=int, default=0, help="stop after this many output frames (0 = run)")
    p.add_argument("--quiet", action="store_true", help="print only output changes plus a heartbeat")
    p.add_argument("--connect-timeout", type=float, default=20.0)
    a = p.parse_args(argv)

    from ..viewer.pipeline import FramePool

    done = threading.Event()
    tray_box: list[TrayResult] = []
    n_out = [0]
    last = {"state": None, "H": np.nan, "beat": time.time()}
    writer = None
    fh = None
    if a.csv:
        new = not a.csv.exists()
        fh = a.csv.open("a", newline="")
        writer = csv.writer(fh)
        if new:
            writer.writerow(["sequence", "t_s", "n_changed_zones", "occupied", "H_fit", "support", "output",
                             "H_out_mm", "latency_ms"])

    def on_event(ev: ClientEvent) -> None:
        if ev.kind != "state" or ev.data.get("state") in ("streaming", "stalled", "error"):
            print(f"[{ev.kind}] {ev.message}", file=sys.stderr, flush=True)

    def on_output(rows: pd.DataFrame) -> None:
        for _, r in rows.iterrows():
            n_out[0] += 1
            state = outcome(r) if not bool(r["uq_present"]) else "height"
            changed = state != last["state"] or (state == "height" and abs(r["H_out"] - last["H"]) > 2)
            if not a.quiet or changed or time.time() - last["beat"] > 5:
                print(format_row(r), flush=True)
                last["beat"] = time.time()
            last["state"], last["H"] = state, (r["H_out"] if state == "height" else last["H"])
            if writer is not None:
                writer.writerow([int(r["sequence"]), f"{r['t']:.4f}", int(r["n_changed_zones"]), int(r["occupied"]),
                                 f"{r['H_fit']:.2f}", int(r["support"]), outcome(r).strip(),
                                 f"{r['H_out']:.2f}", f"{r.get('latency_ms', np.nan):.1f}"])
            if a.max_frames and n_out[0] >= a.max_frames:
                done.set()

    def on_progress(n: int, total: int) -> None:
        print(f"\r  tray capture {n}/{total}", end="", file=sys.stderr, flush=True)

    ses = LiveSession(a.host, a.pub_port, a.rep_port, history_s=a.history, pool=FramePool(a.workers),
                      on_event=on_event, on_output=on_output, on_tray=tray_box.append, on_tray_progress=on_progress)
    ses.engine.pool.warm_up()
    ses.start()
    try:
        t0 = time.time()
        while ses.client.config is None:
            if time.time() - t0 > a.connect_timeout:
                print(f"no CONFIG from {a.host} within {a.connect_timeout:g} s ({ses.client.state})", file=sys.stderr)
                return 3
            time.sleep(0.1)
        cfg = ses.client.config.meta
        for d in ses.study_differences():
            print(f"[warn] sensor configuration differs from the study: {d}", file=sys.stderr)

        tray_path = a.tray
        if tray_path is None and not a.capture_tray:
            info = find_latest_tray(cfg, a.tray_dir)
            tray_path = info.path if info else None
        if tray_path is not None:
            _, refs = load_tray(tray_path)
            print(f"[tray] using {tray_path}", file=sys.stderr)
            ses.set_reference(refs, {"path": str(tray_path)})
        else:
            if not a.yes:
                print("Clear the tray (no vessel, no hands), then press Enter to capture "
                      f"{a.tray_frames} frames…", file=sys.stderr, flush=True)
                sys.stdin.readline()
            ses.start_tray_capture(a.tray_frames)
            while not tray_box:
                time.sleep(0.1)
            print(file=sys.stderr)
            tr = tray_box[0]
            if tr.error or tr.report is None:
                print(f"[tray] capture failed: {tr.error}", file=sys.stderr)
                return 2
            for c in tr.report.checks:
                mark = "ok " if c.ok else ("FAIL" if c.severity == "fail" else "warn")
                print(f"  [{mark}] {c.name}: {c.value}  ({c.detail})", file=sys.stderr)
            if not tr.report.passed and not a.accept_invalid_tray:
                print("[tray] validation failed; clear the tray and retry, or use --accept-invalid-tray",
                      file=sys.stderr)
                return 2
            if not a.no_save_tray:
                path = save_tray_h5(tr.frames, tr.report, accepted_anyway=not tr.report.passed,
                                    directory=a.tray_dir, session_info={"host": a.host})
                print(f"[tray] saved {path}", file=sys.stderr)
            ses.set_reference(tr.refs, {"path": "live capture"})
        print("   sequence        t   presence       FSB H/support    output             latency", flush=True)
        while not done.wait(0.2):
            pass
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        ses.stop()
        ses.engine.pool.shutdown()
        if fh is not None:
            fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
