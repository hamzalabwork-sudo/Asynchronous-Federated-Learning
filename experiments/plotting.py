"""Shared matplotlib styling for the experiment scripts.

Colors follow the validated categorical palette (fixed slot order, CVD-safe):
blue, aqua, yellow, green, violet, red, magenta, orange. Method -> color is
assigned once here and reused across all figures so a given method always
reads as the same color.
"""
from __future__ import annotations

import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

CATEGORICAL = {
    "blue": "#2a78d6",
    "aqua": "#1baf7a",
    "yellow": "#eda100",
    "green": "#008300",
    "violet": "#4a3aa7",
    "red": "#e34948",
    "magenta": "#e87ba4",
    "orange": "#eb6834",
}

METHOD_COLOR = {
    "SDA-FL": CATEGORICAL["blue"],
    "SDA-FL (beta=1)": CATEGORICAL["red"],
    "FedAsync": CATEGORICAL["orange"],
    "FedAvg": CATEGORICAL["violet"],
    "Krum": CATEGORICAL["aqua"],
    "Trimmed Mean": CATEGORICAL["yellow"],
}

DEVICE_COLOR = [CATEGORICAL["blue"], CATEGORICAL["orange"], CATEGORICAL["red"]]


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": INK_PRIMARY,
        "text.color": INK_PRIMARY,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "grid.color": GRIDLINE,
        "grid.linewidth": 0.8,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "sans-serif",
        "font.size": 10,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
    })


def method_color(name: str) -> str:
    return METHOD_COLOR.get(name, INK_SECONDARY)
