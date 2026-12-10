"""Plot helpers (matplotlib, Agg backend)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def zone_map(ax, a: np.ndarray, title: str, fmt: str = "{:.0f}", cmap: str = "viridis", vmin=None, vmax=None):
    """Draw an (R,C) zone map with per-cell annotations."""
    im = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax)
    for (r, c), v in np.ndenumerate(a):
        if np.isfinite(v):
            ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=6, color="w")
    ax.set_title(title, fontsize=8)
    ax.set_xticks(range(a.shape[1]))
    ax.set_yticks(range(a.shape[0]))
    ax.tick_params(labelsize=6)
    plt.colorbar(im, ax=ax, fraction=0.046)
    return im


def savefig(fig, path) -> None:
    """Save and close a figure."""
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
