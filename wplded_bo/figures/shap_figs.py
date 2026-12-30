"""SHAP figures (main-text Figures 6-8 and the supplemental SHAP figures).

SHAP values are exact Shapley values of the tuned GP surrogates (see wplded_bo/shap_gp.py), explained on the 180 beads
of the BO campaign. The LED variant replaces laser power and scan speed by their ratio LED = 60 P/v (J/mm) and
refits the GPs.
"""
import io

import matplotlib.pyplot as plt
import numpy as np
import shap

from ..config import FEATURE_LABELS
from .style import BIGFONT_LABEL, BIGFONT_PANEL, BIGFONT_TICK, apply_style, panel_label

LED_FEATURE_LABELS = ["LED (J/mm)", "Wire Feed (%)", "Powder Gas (L/min)", "Powder Feed (RPM)",
                      "Z-height (mm)", "Hot-wire current (A)", "Ar fraction (%)"]


def compute_shap(led=False):
    """Fit the tuned GPs on the 180 campaign beads and return (shap dict, X, feature labels)."""
    from ..gp import fit_tuned_gps
    from ..shap_gp import gp_shap
    D, gps = fit_tuned_gps(led=led)
    sv, X, err = gp_shap(D, gps)
    print(f"  GP SHAP ({'LED' if led else 'original'} features): exact Shapley values, additivity error {err:.1e}")
    return sv, X, (LED_FEATURE_LABELS if led else FEATURE_LABELS)


def _bars(ax, sv, labels, cmap, fmt, fs_val):
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)
    colors = plt.get_cmap(cmap)(np.linspace(0.4, 0.85, len(labels)))
    bars = ax.barh([labels[i] for i in order], mean_abs[order], color=colors, edgecolor="white", height=0.7)
    for bar, val in zip(bars, mean_abs[order]):
        ax.text(val + mean_abs.max() * 0.015, bar.get_y() + bar.get_height() / 2, fmt.format(val),
                va="center", ha="left", fontsize=fs_val)
    ax.set_xlabel("Mean |SHAP value|", fontsize=BIGFONT_LABEL)
    ax.set_xlim(0, mean_abs.max() * 1.25)


def fig06_whd(sv, labels=FEATURE_LABELS):
    """Bars for w, h, d stacked vertically (manuscript Figure 6)."""
    apply_style()
    fig, axes = plt.subplots(3, 1, figsize=(12, 15.5))
    specs = [("w", "Blues", "(a) Bead Width w"), ("h", "Oranges", "(b) Bead Height h"),
             ("d", "Greens", "(c) Penetration Depth (d)")]
    for ax, (col, cmap, lbl) in zip(axes, specs):
        _bars(ax, sv[col], labels, cmap, "{:.1f}", BIGFONT_TICK)
        ax.tick_params(axis="both", labelsize=BIGFONT_TICK)
        panel_label(ax, lbl, y=1.05, fs=BIGFONT_PANEL)
    fig.tight_layout()
    return fig


def fig07_dr_ar(sv, labels=FEATURE_LABELS):
    """Bars for DR and AR side by side (manuscript Figure 7)."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    specs = [("DR", "Reds", "(a) Dilution Ratio DR"), ("AR", "Purples", "(b) Aspect Ratio AR")]
    for ax, (col, cmap, lbl) in zip(axes, specs):
        _bars(ax, sv[col], labels, cmap, "{:.4f}", 12)
        ax.tick_params(axis="x", labelsize=BIGFONT_TICK)
        panel_label(ax, lbl, y=1.07, fs=BIGFONT_PANEL)
    fig.tight_layout()
    return fig


def _bump_shap_fonts(fig, tick_fs=BIGFONT_TICK, label_fs=BIGFONT_LABEL):
    """SHAP hard-codes its font sizes; override them on every axis (incl. the colour bar)."""
    from matplotlib.ticker import MaxNLocator
    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(label_fs)
        ax.yaxis.label.set_fontsize(label_fs)
        if ax.get_xlabel():
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_fontsize(tick_fs)


TITLES = {"w": "Bead Width w", "h": "Bead Height h", "d": "Penetration Depth d",
          "DR": "Dilution Ratio DR", "AR": "Aspect Ratio AR"}


def beeswarm(sv, X, labels, targets, layout="vertical", figsize=None, panel_fs=BIGFONT_PANEL, xlim=None):
    """Beeswarm panels for the given targets; layout 'vertical' (stacked) or 'horizontal'."""
    apply_style()
    np.random.seed(0)          # the beeswarm jitter is random; seed it so the figure is reproducible
    xlim = xlim or {}
    imgs = []
    for col in targets:
        plt.figure(figsize=(10, 7))
        shap.summary_plot(sv[col], X, feature_names=labels, show=False, max_display=len(labels), alpha=0.55,
                          plot_type="dot")
        fig_tmp = plt.gcf()
        ax0 = fig_tmp.axes[0]
        ax0.grid(False)
        for ln in list(ax0.lines):
            if ln.get_linestyle() in (":", "dotted", "--", "dashed") or ln.get_color() in ("#cccccc", "0.8", (0.8, 0.8, 0.8, 1.0)):
                ln.remove()
        if col in xlim:
            ax0.set_xlim(*xlim[col])
        _bump_shap_fonts(fig_tmp)
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=200, bbox_inches="tight")
        plt.close()
        buf.seek(0)
        imgs.append(plt.imread(buf))
    n = len(targets)
    if layout == "vertical":
        fig, axes = plt.subplots(n, 1, figsize=figsize or (11, 7.5 * n))
    else:
        fig, axes = plt.subplots(1, n, figsize=figsize or (11 * n, 8))
    for ax, img, col, letter in zip(np.atleast_1d(axes), imgs, targets, "abcdef"):
        ax.imshow(img)
        ax.axis("off")
        panel_label(ax, f"({letter}) {TITLES[col]}", x=0.01, y=0.99, fs=panel_fs)
    fig.tight_layout()
    return fig


def fig08_beeswarm(sv, X, labels=FEATURE_LABELS):
    """Beeswarm of DR and AR (manuscript Figure 8)."""
    return beeswarm(sv, X, labels, ("DR", "AR"), figsize=(11, 15))




# ---------------------------------------------------------------- LED variants (supplemental Figures S3-S5)
def fig_led_whd(sv, labels):
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    specs = [("w", "Blues", "(a) Bead Width w"), ("h", "Oranges", "(b) Bead Height h"),
             ("d", "Greens", "(c) Penetration Depth d")]
    for ax, (col, cmap, lbl) in zip(axes, specs):
        _bars(ax, sv[col], labels, cmap, "{:.1f}", 12)
        ax.tick_params(axis="both", labelsize=12)
        panel_label(ax, lbl, y=1.05, fs=BIGFONT_PANEL)
    fig.tight_layout()
    return fig


def fig_led_dr_ar(sv, labels):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    specs = [("DR", "Reds", "(a) Dilution Ratio DR"), ("AR", "Purples", "(b) Aspect Ratio AR")]
    for ax, (col, cmap, lbl) in zip(axes, specs):
        _bars(ax, sv[col], labels, cmap, "{:.4f}", 12)
        ax.tick_params(axis="both", labelsize=12)
        panel_label(ax, lbl, y=1.07, fs=BIGFONT_PANEL)
    fig.tight_layout()
    return fig


def fig_led_beeswarm(sv, X, labels):
    return beeswarm(sv, X, labels, ("DR", "AR"), layout="horizontal", figsize=(20, 8))


def fig_beeswarm_whd(sv, X, labels=FEATURE_LABELS):
    """Beeswarm of w, h and d (supplemental Figure S6)."""
    return beeswarm(sv, X, labels, ("w", "h", "d"), figsize=(11, 20))
