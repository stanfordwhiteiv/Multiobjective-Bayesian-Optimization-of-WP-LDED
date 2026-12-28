"""Matplotlib style shared by the manuscript figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Enlarged font sizes shared by Figures 4, 5 and 8
BIGFONT_TICK, BIGFONT_LABEL, BIGFONT_LEGEND, BIGFONT_PANEL = 16, 18, 15, 18


def apply_style():
    matplotlib.rcdefaults()          # figures must not inherit settings from each other
    plt.rcParams.update({
        "font.family": "serif", "font.size": 14, "axes.labelsize": 16, "axes.titlesize": 16,
        "axes.titleweight": "bold", "xtick.labelsize": 14, "ytick.labelsize": 14,
        "legend.fontsize": 13, "legend.framealpha": 0.9, "figure.dpi": 150,
        "savefig.dpi": 600, "savefig.bbox": "tight", "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def panel_label(ax, lbl, x=0.015, y=0.985, fs=16):
    """Bold (a)/(b)/(c) label in the top-left corner of an axes."""
    ax.text(x, y, lbl, transform=ax.transAxes, fontsize=fs, fontweight="bold", va="top", ha="left")


def save(fig, path, dpi=600):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")
