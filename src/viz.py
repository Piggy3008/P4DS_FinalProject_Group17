"""Shared Matplotlib style so every figure in the project looks the same.

Usage in a notebook::

    from src.viz import set_style, EV_COLORS, finish
    set_style()
    fig, ax = plt.subplots()
    ...
    finish(ax, title="...", xlabel="Model year", ylabel="Share of EVs (%)")
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"

TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"

# Categorical slots in a fixed order (validated for colour-vision deficiency
# on adjacent pairs). Colours follow the entity, never its rank.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

EV_COLORS = {"BEV": SERIES[0], "PHEV": SERIES[1]}
MAKER_COLORS = {"Tesla": SERIES[0], "Legacy": SERIES[1], "New entrant": SERIES[2]}
UTILITY_COLORS = {"IOU": SERIES[0], "PUD": SERIES[1], "Municipal": SERIES[2],
                  "Cooperative": SERIES[3], "Other public": "#9c9c9c"}
METRO_COLORS = {"Metro": SERIES[0], "Nonmetro": SERIES[1]}

# Sequential: one hue, light -> dark (for magnitude, e.g. heatmaps).
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "ev_blues", ["#eaf2fc", "#9cc3f2", "#257de0", "#0b3f80"])


def set_style() -> None:
    """Apply the project style (thin marks, light grid, readable labels)."""
    plt.rcParams.update({
        "figure.figsize": (9, 4.8),
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": TEXT,
        "axes.edgecolor": TEXT_MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.prop_cycle": plt.cycler(color=SERIES),
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "legend.frameon": False,
        "text.color": TEXT,
    })


def finish(ax, title: str, xlabel: str, ylabel: str,
           subtitle: str | None = None, legend: bool | None = None) -> None:
    """Set title, axis labels (with units) and an optional subtitle/legend."""
    # Leave room above the axes for the subtitle (set_position on the title is
    # overridden by Matplotlib's automatic title placement, so use pad instead).
    ax.set_title(title, pad=20 if subtitle else 6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if subtitle:
        ax.text(0, 1.01, subtitle, transform=ax.transAxes, fontsize=9,
                color=TEXT_MUTED, va="bottom")
    handles, _ = ax.get_legend_handles_labels()
    if legend or (legend is None and len(handles) > 1):
        ax.legend()


def save(fig, name: str) -> Path:
    """Save a figure to figures/<name>.png (used for the slides)."""
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    return path


__all__ = ["set_style", "finish", "save", "SERIES", "EV_COLORS",
           "MAKER_COLORS", "UTILITY_COLORS", "METRO_COLORS", "SEQUENTIAL"]
