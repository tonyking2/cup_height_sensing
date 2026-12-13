"""Live FSB viewer: real-time vessel presence and rim height from the VL53L8CH sensor SBC over ZeroMQ V2.

Usage (environment with PyQt6 + pyqtgraph + pyzmq, e.g. /home/tony/venv/pyqt6):

    python scripts/21_live_viewer.py [--host orangepi] [--pub-port 5555] [--rep-port 5556] [--tray-frames 32]
    python scripts/21_live_viewer.py --headless [--yes] [--csv out.csv] [--max-frames N] [--quiet]
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import cupheight  # noqa: F401
except ImportError:  # not installed in this environment: use the source tree
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cupheight.viewer.live_app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
