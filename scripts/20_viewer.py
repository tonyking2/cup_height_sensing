"""Launch the FSB Explorer GUI (Study 2 recommended estimator, step by step).

Usage (environment with PyQt6 + pyqtgraph, e.g. /home/tony/venv/pyqt6):

    python scripts/20_viewer.py [recordings/glass_static_00.h5]
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import cupheight  # noqa: F401
except ImportError:  # not installed in this environment: use the source tree
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cupheight.viewer.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
