"""Shared figure style (reference palette, light mode) for report figures."""

from __future__ import annotations

import numpy as np

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]   # categorical, fixed order
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_2, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def confusion_figure(cm: np.ndarray, labels, display_names: dict, title: str, out,
                     ylabel: str = "True class"):
    """Row-normalised confusion matrix with in-cell values."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(6.4, 5.4), facecolor=SURFACE, constrained_layout=True)
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
    names = [display_names[l].replace("Eclipsing binary", "EB") for l in labels]
    ax.set_xticks(range(len(labels)), names, rotation=35, ha="right", fontsize=8, color=INK)
    ax.set_yticks(range(len(labels)), names, fontsize=8, color=INK)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = cm[i, j]
            if v >= 0.005:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color=SURFACE if v > 0.55 else INK)
    ax.set_xlabel("Predicted", color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.set_title(title, color=INK, fontsize=10.5, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
