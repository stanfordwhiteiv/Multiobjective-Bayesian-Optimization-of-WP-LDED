"""Figure 5: PCA of the 8-D process-parameter space, projected on PC2 and PC3."""
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ..config import (BO_FEAS_COLOR, DOE_FEAS_COLOR, FEASIBLE_COLOR, FEATURE_COLS, INFEASIBLE_COLOR,
                      ITER_MARKERS)
from .style import (BIGFONT_LABEL, BIGFONT_LEGEND, BIGFONT_PANEL, BIGFONT_TICK, apply_style, panel_label)


class ParameterSpacePCA:
    """PCA fitted on every bead of the study (DoE baseline, BO initial set, BO iterations)."""

    def __init__(self, c):
        allb = pd.concat([c.doe_180, c.bo_init] + c.iters, ignore_index=True)
        self.scaler = StandardScaler().fit(allb[FEATURE_COLS].values)
        self.pca = PCA(n_components=3).fit(self.scaler.transform(allb[FEATURE_COLS].values))
        self.ev = self.pca.explained_variance_ratio_

    def transform(self, df):
        return self.pca.transform(self.scaler.transform(df[FEATURE_COLS].values))

    def label(self, i):
        return f"PC{i + 1} ({self.ev[i] * 100:.1f}% var.)"


def make(c, dim1=1, dim2=2):
    """dim1/dim2 are zero-based PC indices (1, 2 = PC2 vs PC3 as in the manuscript)."""
    apply_style()
    m = ParameterSpacePCA(c)
    print(f"  PCA variance explained: {[round(float(v) * 100, 1) for v in m.ev]} %")
    coords_doe = m.transform(c.doe_180)
    coords_iters = [m.transform(d) for d in c.iters]

    fig, axes = plt.subplots(1, 2, figsize=(14, 8.2))
    ax = axes[0]
    fm_doe = c.doe_180["feasible"].values
    ax.scatter(coords_doe[~fm_doe, dim1], coords_doe[~fm_doe, dim2], facecolors="white",
               edgecolors="#BBBBBB", s=20, alpha=0.55, linewidths=0.7, marker="o", zorder=1)
    for coords, df in zip(coords_iters, c.iters):
        fm = df["feasible"].values
        ax.scatter(coords[~fm, dim1], coords[~fm, dim2], facecolors="white", edgecolors="#888888",
                   s=28, alpha=0.6, linewidths=0.7, marker="o", zorder=2)
    bo_feas_total = int(sum(df["feasible"].sum() for df in c.iters))
    ax.scatter(coords_doe[fm_doe, dim1], coords_doe[fm_doe, dim2], c=DOE_FEAS_COLOR, s=110, alpha=0.9,
               marker="s", edgecolors="k", linewidths=0.5, zorder=5)
    for coords, df in zip(coords_iters, c.iters):
        fm = df["feasible"].values
        ax.scatter(coords[fm, dim1], coords[fm, dim2], c=BO_FEAS_COLOR, s=140, alpha=0.9, marker="*",
                   edgecolors="k", linewidths=0.5, zorder=6)
    ax.set_xlabel(m.label(dim1), fontsize=BIGFONT_LABEL)
    ax.set_ylabel(m.label(dim2), fontsize=BIGFONT_LABEL)
    ax.tick_params(labelsize=BIGFONT_TICK)
    ax.set_box_aspect(1)
    panel_label(ax, "(a)", fs=BIGFONT_PANEL)

    ax2 = axes[1]
    bo_srcs = list(zip(c.iter_labels, c.iters, coords_iters, ITER_MARKERS))
    for lbl, df, coords, mk in bo_srcs:
        fm = df["feasible"].values
        ax2.scatter(coords[~fm, dim1], coords[~fm, dim2], facecolors="white", edgecolors=INFEASIBLE_COLOR,
                    s=36, alpha=0.75, linewidths=0.8, marker=mk, zorder=2)
        ax2.scatter(coords[fm, dim1], coords[fm, dim2], c=FEASIBLE_COLOR, s=105, alpha=0.92, marker=mk,
                    edgecolors="k", linewidths=0.5, zorder=4)
    ax2.set_xlabel(m.label(dim1), fontsize=BIGFONT_LABEL)
    ax2.set_ylabel(m.label(dim2), fontsize=BIGFONT_LABEL)
    ax2.tick_params(labelsize=BIGFONT_TICK)
    ax2.set_box_aspect(1)
    panel_label(ax2, "(b)", fs=BIGFONT_PANEL)

    leg_a = [
        Line2D([0], [0], marker="s", color=DOE_FEAS_COLOR, ms=9, ls="none", markeredgecolor="k",
               markeredgewidth=0.5, label=f"DoE feasible  (n={int(fm_doe.sum())})"),
        Line2D([0], [0], marker="*", color=BO_FEAS_COLOR, ms=11, ls="none", markeredgecolor="k",
               markeredgewidth=0.5, label=f"BO feasible   (n={bo_feas_total})"),
        Line2D([0], [0], marker="o", markerfacecolor="white", markeredgecolor="#888888", ms=8, ls="none",
               markeredgewidth=1.0, alpha=0.8, label="Infeasible (background)"),
    ]
    leg_b = [mpatches.Patch(color=FEASIBLE_COLOR, label="BO Feasible"),
             Line2D([0], [0], marker="o", markerfacecolor="white", markeredgecolor=INFEASIBLE_COLOR, ms=8,
                    ls="none", markeredgewidth=1.2, label="BO Infeasible")]
    leg_b += [Line2D([0], [0], marker=mk, color="gray", ms=7, ls="none", label=lbl) for lbl, _, _, mk in bo_srcs]

    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.05, top=0.95, wspace=0.20)
    fig.canvas.draw()                      # equal aspect shrinks the axes at draw time
    pos_a, pos_b = ax.get_position(), ax2.get_position()
    leg1 = fig.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(pos_a.x0 + pos_a.width / 2, pos_a.y0 - 0.14),
                      fontsize=BIGFONT_LEGEND, frameon=True, ncol=1, borderaxespad=0)
    fig.add_artist(leg1)
    blank = Line2D([0], [0], color="none", label=" ")
    # matplotlib fills legend grids column-major: this order gives the reading order
    # "BO Feasible | BO Infeasible / Iter 1 | Iter 2 / Iter 3 | Iter 4 / Iter 5"
    ordered = [leg_b[0], leg_b[2], leg_b[4], leg_b[6], leg_b[1], leg_b[3], leg_b[5], blank]
    fig.legend(handles=ordered, loc="upper center", bbox_to_anchor=(pos_b.x0 + pos_b.width / 2, pos_b.y0 - 0.14),
               fontsize=BIGFONT_LEGEND, frameon=True, ncol=2, borderaxespad=0)
    return fig
