"""Figure 4: feasible beads per batch, BO campaign vs DoE baseline."""
import numpy as np
import matplotlib.pyplot as plt

from ..config import COLORS
from .style import BIGFONT_LABEL, BIGFONT_LEGEND, BIGFONT_PANEL, BIGFONT_TICK, apply_style, panel_label


def make(c):
    apply_style()
    batch_size, x_max = 30, 180
    x_ticks = list(range(0, x_max + 1, batch_size))
    xs = [(i + 1) * batch_size for i in range(6)]
    doe_feas = [int(b["feasible"].sum()) for b in c.doe_batches]
    bo_feas = [int(d["feasible"].sum()) for d in [c.bo_init] + c.iters]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    def set_xaxis(ax):
        ax.set_xlim(25, x_max + 5)
        ax.set_xticks(x_ticks[1:])
        ax.set_xticklabels([str(v) for v in x_ticks[1:]], fontsize=BIGFONT_TICK)
        ax.set_xlabel("Cumulative Experiments", fontsize=BIGFONT_LABEL)
        ax.tick_params(axis="y", labelsize=BIGFONT_TICK)

    ax = axes[0]
    ax.plot(xs, doe_feas, "o--", color=COLORS["DOE"], lw=2, ms=7, label="DoE", zorder=3)
    ax.plot(xs, bo_feas, "s-", color="#C44E52", lw=2.5, ms=8, label="BO (this work)", zorder=4)
    ax.set_ylabel("Feasible Prints in Batch (out of 30)", fontsize=BIGFONT_LABEL)
    set_xaxis(ax)
    ax.legend(fontsize=BIGFONT_LEGEND)
    panel_label(ax, "(a)", fs=BIGFONT_PANEL)

    ax2 = axes[1]
    ax2.plot(xs, np.cumsum(doe_feas), "o--", color=COLORS["DOE"], lw=2, ms=7, label="DoE")
    ax2.plot(xs, np.cumsum(bo_feas), "s-", color="#C44E52", lw=2.5, ms=8, label="BO (this work)")
    ax2.set_ylabel("Cumulative Feasible Experiments", fontsize=BIGFONT_LABEL)
    set_xaxis(ax2)
    ax2.legend(fontsize=BIGFONT_LEGEND)
    panel_label(ax2, "(b)", fs=BIGFONT_PANEL)
    fig.tight_layout()
    return fig
