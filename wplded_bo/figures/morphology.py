"""Figures 9 and 10: optical micrographs of bead cross-sections.

Figure 9  : 5x5 grid of beads, laser power (rows) x powder feed rate (columns). Beads are
            chosen per cell by (1) model-predicted feasibility, (2) proximity to the target
            (DR -> 25 %, AR < 3) and (3) closeness of the six remaining parameters to the
            median of all feasible beads. Green borders mark beads that were measured feasible.
Figure 10 : the three beads closest to the target from each BO iteration (1-5).

Inputs: data/bo_iterations/*.csv, data/micrograph_index.csv and data/micrographs/ (see data/README.md).
AR and DR are always recomputed from the measured w, h, d (the raw `actual_AR`/`actual_DR` columns of
iterations 2 and 5 contain swapped values and are not used).
"""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
from PIL import Image

from ..config import AR_MAX, DATA_DIR

DR_LO, DR_HI = 20.0, 30.0           # DR in percent here
FIXED_PARAMS = ["Speed", "WireFeed(%)", "PowderGas(L/min)", "Zheight(mm)", "Amp(A)", "ArGas(%)"]


def set_style():
    mpl.rcdefaults()                 # do not inherit settings from other figures
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 13,
        "axes.titleweight": "bold", "axes.labelweight": "bold", "axes.linewidth": 0.8, "axes.grid": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "savefig.dpi": 300, "figure.dpi": 150,
    })


def prepare(data_dir=DATA_DIR) -> pd.DataFrame:
    """Merge the measured iterations with the micrograph index and rank the candidates."""
    index = pd.read_csv(data_dir / "micrograph_index.csv")
    frames = []
    for it in range(1, 6):
        df = pd.read_csv(data_dir / "bo_iterations" / f"iteration_{it:02d}_measured.csv")
        df["iteration"] = it
        df["ml_order"] = range(1, len(df) + 1)
        df = df.merge(index[index.iteration == it][["ml_order", "sample_num", "has_image", "file"]],
                      on="ml_order", how="left")
        mask = df["w"].notna() & df["h"].notna() & (df["h"] > 0)
        df.loc[mask, "actual_AR"] = df.loc[mask, "w"] / df.loc[mask, "h"]
        mask2 = mask & df["d"].notna() & ((df["d"] + df["h"]) > 0)
        df.loc[mask2, "actual_DR"] = df.loc[mask2, "d"] / (df.loc[mask2, "d"] + df.loc[mask2, "h"]) * 100
        frames.append(df)
    df_all = pd.concat(frames, ignore_index=True)
    df_all["act_feasible"] = ((df_all["actual_AR"] < AR_MAX) & (df_all["actual_DR"] >= DR_LO)
                              & (df_all["actual_DR"] <= DR_HI))
    df_img = df_all[df_all["has_image"].fillna(False).astype(bool)].copy()
    df_img["img_path"] = df_img["file"].apply(lambda f: str(data_dir / "micrographs" / f))

    ref_feas = df_all[df_all["act_feasible"]]
    ref = (ref_feas if len(ref_feas) else df_img)[FIXED_PARAMS].median().values
    scale = df_img[FIXED_PARAMS].std().replace(0, 1).values

    def fixed_dist(row):
        return float(np.linalg.norm((row[FIXED_PARAMS].values.astype(float) - ref) / scale))

    def obj_prox(row):
        ar, dr = row.get("actual_AR"), row.get("actual_DR")
        if pd.notna(ar) and pd.notna(dr):
            return abs(float(dr) - 25.0) / 5.0 + max(0.0, float(ar) - AR_MAX) / AR_MAX
        p_dr, p_ar = row.get("predicted_DR", np.nan), row.get("predicted_AR", np.nan)
        if pd.notna(p_dr) and pd.notna(p_ar):
            return abs(float(p_dr) * 100 - 25.0) / 5.0 + max(0.0, float(p_ar) - AR_MAX) / AR_MAX
        return 99.0

    df_img["fixed_dist"] = df_img.apply(fixed_dist, axis=1)
    df_img["obj_prox"] = df_img.apply(obj_prox, axis=1)
    df_img["feas_score"] = df_img["predicted_feasible"].apply(lambda x: 0.0 if x else 1.0)
    df_img = df_img.sort_values(["feas_score", "obj_prox", "fixed_dist"]).reset_index(drop=True)
    print(f"  image-matched beads: {len(df_img)}, measured feasible: {int(df_img.act_feasible.sum())}")
    return df_img


def selected_files(df_img, n_per_iter=3, n=5):
    """Micrograph files actually drawn in Figures 9 and 10 (used to build data/micrographs/)."""
    pe = np.linspace(df_img["Power"].min(), df_img["Power"].max(), n + 1)
    re_ = np.linspace(df_img["PowderFeed(RPM)"].min(), df_img["PowderFeed(RPM)"].max(), n + 1)
    d = df_img.copy()
    d["pb"] = pd.cut(d["Power"], pe, labels=False, include_lowest=True)
    d["rb"] = pd.cut(d["PowderFeed(RPM)"], re_, labels=False, include_lowest=True)
    grid = [g.iloc[0]["file"] for _, g in d.groupby(["pb", "rb"])]
    best = [r["file"] for it in sorted(d.iteration.unique())
            for _, r in d[d.iteration == it].sort_values(["act_feasible", "obj_prox"], ascending=[False, True]).head(n_per_iter).iterrows()]
    return sorted(set(grid) | set(best))


def make(df_img, out_dir, fig9="fig09_morphology_grid.png", fig10="fig10_best_beads_per_iteration.png"):
    set_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    make_morphology_grid(df_img, out_dir / fig9)
    make_iteration_comparison(df_img, out_dir / fig10, n_per_iter=3)


# ── Scale bar calibration ────────────────────────────────────────────────────
# All micrographs are 2048×1536 px Zeiss 5X images.  The pixel scale is
# calibrated per image from the measured bead width w (µm, from the iteration
# spreadsheet) divided by the toe-to-toe bead width at the substrate surface
# measured on the micrograph (px).  Cross-check: Iteration-1 images carry the
# microscope's own bar (200 µm = 167 px → 1.198 µm/px).
TOE_WIDTH_PX = {           # (iteration, sample #) → toe-to-toe width in px
    (4, 20): 1325,         # Fig. 9  bottom-right bead → 1.198 µm/px
    (5, 22): 1295,         # Fig. 10 bottom-right bead → 1.214 µm/px
}
SCALE_BAR_UM = 500

# Iteration-1 micrographs carry a burned-in Zeiss "200 µm / zeiss-5X" box at
# x≈1855–2035, y≈1440–1522 px.  Rather than painting over image data, those
# images are cropped to rows 0–CROP_H (only plain substrate lies below; checked
# for every Iteration-1 image shown).  Other iterations are left uncropped
# because some beads (e.g. Iter 5 #12A) have their substrate surface or fusion
# boundary below that line.  The crop is vertical only, so the horizontal
# scale bar remains valid for every panel.
CROP_H = 1436
ZEISS_BOX = (1860, 1445, 2030, 1518)       # x0, y0, x1, y1 inside the box


def has_zeiss_box(img) -> bool:
    a = np.asarray(img.convert("L").crop(ZEISS_BOX))
    if a.shape != (73, 170) or (a > 240).mean() < 0.6:
        return False
    # the box also contains the solid black bar: some row almost fully dark
    return bool(((a[:, 15:150] < 60).mean(axis=1) > 0.9).any())

FEAS_COLOR = "#1a9e3f"     # green border for actually-feasible beads (Fig. 9)
FEAS_LW    = 3.2


def load_micrograph(path):
    img = Image.open(path)
    if has_zeiss_box(img):
        img = img.crop((0, 0, img.size[0], CROP_H))
    return img
LABEL_FS_GRID = 10         # AR/DR overlay font size, Fig. 9  (was 6.5)
LABEL_FS_ITER = 10.5       # overlay font size,        Fig. 10 (was 7)


# All 150 micrographs are 2048 px wide Zeiss 5X images, so one calibration
# applies to every panel: the microscope's own bar on the Iteration-1 images
# reads 200 µm = 167 px.  The per-image values above (from measured w over
# toe-to-toe px) give 1.198 and 1.214 µm/px and agree with it.
UM_PER_PX = 200.0 / 167.0


def um_per_px(row) -> float:
    return UM_PER_PX


def add_scale_bar(ax, img, row, length_um=SCALE_BAR_UM, fontsize=10, label=True):
    """Horizontal scale bar in the bottom-right corner, drawn in image-pixel
    (data) coordinates so it stays correct however the image is stretched.
    With label=False only the bar and a slim backing strip are drawn."""
    from matplotlib.patches import Rectangle
    W, H = img.size
    scale = um_per_px(row)
    L = length_um / scale                      # bar length in px
    pad = 0.035 * W
    x1 = W - 0.5 - pad; x0 = x1 - L
    y_bar = H - 0.5 - 0.07 * H
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5)
    ax.plot([x0, x1], [y_bar, y_bar], color="white", lw=2.6,
            solid_capstyle="butt", zorder=6)
    for xe in (x0, x1):
        ax.plot([xe, xe], [y_bar - 0.025 * H, y_bar + 0.025 * H],
                color="white", lw=1.6, zorder=6)
    if not label:
        m = 0.02 * W
        ax.add_patch(Rectangle((x0 - m, y_bar - 0.045 * H), (x1 - x0) + 2 * m,
                               0.09 * H, fc="black", alpha=0.60, lw=0, zorder=5))
        return
    txt = ax.text((x0 + x1) / 2, y_bar - 0.035 * H, f"{length_um:g} µm",
                  color="white", fontsize=fontsize, fontweight="bold",
                  ha="center", va="bottom", zorder=7)
    # translucent backing box matching the AR/DR overlays, sized to fit
    # both the bar and the rendered label
    fig = ax.figure
    bb = txt.get_window_extent(renderer=fig.canvas.get_renderer())
    inv = ax.transData.inverted()
    (tx0, ty_top), (tx1, _) = inv.transform([(bb.x0, bb.y1), (bb.x1, bb.y0)])
    m = 0.02 * W
    bx0, bx1 = min(x0, tx0) - m, max(x1, tx1) + m
    by0, by1 = H - 0.5 - 0.025 * H, min(ty_top, y_bar) - 0.015 * H
    shift = max(0.0, bx1 - (W - 0.5) + 0.01 * W)   # keep the box inside the panel
    ax.add_patch(Rectangle((bx0 - shift, by1), bx1 - bx0, by0 - by1, fc="black",
                           alpha=0.60, lw=0, zorder=5))
    if shift:
        for ln in list(ax.lines)[-3:]:
            ln.set_xdata(np.asarray(ln.get_xdata()) - shift)
        xx, yy = txt.get_position(); txt.set_position((xx - shift, yy))
    print(f"  scale bar: iter {int(row['iteration'])} sample {int(row['sample_num'])}: "
          f"w = {row['w']:.1f} µm, {scale:.3f} µm/px, {length_um:g} µm = {L:.0f} px")


# ── w / h / d dimension key (top-left bead of each figure) ───────────────────
KEY_COLOR = "#FFD400"


def bead_landmarks(img):
    """Locate the substrate surface, bead top and toes from pixel intensity.
    Background is black, substrate bright, bead mid-grey."""
    g = np.asarray(img.convert("L"), dtype=float)
    H, W = g.shape
    edge = np.r_[0:int(0.05 * W), int(0.95 * W):W]          # columns clear of the bead
    prof = np.median(g[:, edge], axis=1)
    y_s = int(np.argmax(prof > 120))                          # first bright row = surface
    above = g[:y_s - 10] > 45                                 # non-black = bead
    rows = np.where(above.sum(1) > 0.02 * W)[0]
    y_top = int(rows.min()) if rows.size else y_s
    # bead toes: outermost non-black extent of a smoothed band just above the
    # surface (dark etched dendrites inside the bead break a plain threshold)
    band = g[y_s - 40:y_s - 20].mean(axis=0)
    band = np.convolve(band, np.ones(25) / 25, mode="same")
    xs = np.where(band > 35)[0]
    xl, xr = int(xs.min()), int(xs.max())
    return y_s, y_top, xl, xr


def add_geometry_key(ax, img, row, fontsize=10):
    """Thin dimension lines for w, h and d, drawn at their measured lengths
    (µm → px) from the detected substrate surface and bead centre."""
    import matplotlib.patheffects as pe
    y_s, y_top, xl, xr = bead_landmarks(img)
    s = um_per_px(row)
    w_px, h_px, d_px = row["w"] / s, row["h"] / s, row["d"] / s
    xc = 0.5 * (xl + xr)
    print(f"  geometry key: iter {int(row['iteration'])} sample {int(row['sample_num'])}: "
          f"toes {xr - xl}px vs w {w_px:.0f}px; top {y_s - y_top}px vs h {h_px:.0f}px")
    stroke = [pe.withStroke(linewidth=2.2, foreground="black")]
    arrow = dict(arrowstyle="<|-|>,head_width=0.18,head_length=0.35", color=KEY_COLOR,
                 lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=9)
    def dim(p0, p1):
        a = ax.annotate("", xy=p1, xytext=p0, arrowprops=arrow, zorder=9)
        a.arrow_patch.set_path_effects(stroke)
    yw = y_s                                                  # w drawn toe to toe on the surface
    dim((xc - w_px / 2, yw), (xc + w_px / 2, yw))
    dim((xc, y_s), (xc, y_s - h_px))
    dim((xc, y_s), (xc, y_s + d_px))
    lab = dict(color=KEY_COLOR, fontsize=fontsize, fontweight="bold", fontstyle="italic",
               zorder=10, path_effects=[pe.withStroke(linewidth=2.2, foreground="black")])
    off = 0.02 * img.size[0]
    ax.text(xc - w_px / 4, yw, "w", ha="center", va="bottom", **lab)
    ax.text(xc + off, y_s - h_px / 2, "h", ha="left", va="center", **lab)
    ax.text(xc + off, y_s + d_px / 2, "d", ha="left", va="center", **lab)
    add_region_labels(ax, img, xc, y_s, w_px, h_px, fontsize=fontsize)


def add_region_labels(ax, img, xc, y_s, w_px, h_px, fontsize=10):
    """'Bead' / 'Substrate' labels and a build-direction (BD) arrow, in white
    so they read as region names rather than as dimensions (yellow)."""
    import matplotlib.patheffects as pe
    W, H = img.size
    stroke = [pe.withStroke(linewidth=2.2, foreground="black")]
    lab = dict(color="white", fontsize=fontsize, fontweight="bold", zorder=10,
               path_effects=stroke)
    # 'Bead' in the upper-left of the deposit, clear of the h line and w label
    ax.text(xc - 0.22 * w_px, y_s - 0.55 * h_px, "Bead", ha="center", va="center", **lab)
    # 'Substrate' in the bottom-left corner (scale bar sits bottom-right)
    ax.text(0.03 * W, H - 0.04 * H, "Substrate", ha="left", va="bottom", **lab)
    # BD arrow in the empty background to the right of the bead
    xb = 0.94 * W
    y0, y1 = y_s - 0.06 * H, y_s - 0.30 * H
    a = ax.annotate("", xy=(xb, y1), xytext=(xb, y0), zorder=9,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45",
                                    color="white", lw=1.4, shrinkA=0, shrinkB=0,
                                    mutation_scale=9))
    a.arrow_patch.set_path_effects(stroke)
    ax.text(xb, y1 - 0.02 * H, "BD", ha="center", va="bottom", **lab)


# ── Arrow helper (figure-fraction coordinates) ────────────────────────────────
def fig_arrow(fig, x0, y0, x1, y1, label, label_kw=None, lw=1.8, ms=14):
    """Draw an arrow and centred label in figure-fraction coordinates."""
    arr = FancyArrowPatch(
        posA=(x0, y0), posB=(x1, y1),
        transform=fig.transFigure,
        arrowstyle=f"-|>,head_width=0.25,head_length=0.4",
        mutation_scale=ms,
        linewidth=lw,
        color="black",
        zorder=10,
    )
    fig.add_artist(arr)
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    kw = dict(ha="center", va="center", fontsize=12, fontweight="bold",
              transform=fig.transFigure, zorder=11)
    if label_kw:
        kw.update(label_kw)
    fig.text(mx, my, label, **kw)


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — 5×5 morphology grid
# ═════════════════════════════════════════════════════════════════════════════
def make_morphology_grid(df_img, out_path):
    N = 5
    power_edges = np.linspace(df_img["Power"].min(), df_img["Power"].max(), N + 1)
    rpm_edges   = np.linspace(df_img["PowderFeed(RPM)"].min(),
                              df_img["PowderFeed(RPM)"].max(), N + 1)

    power_centres = 0.5 * (power_edges[:-1] + power_edges[1:])
    rpm_centres   = 0.5 * (rpm_edges[:-1]   + rpm_edges[1:])
    power_labels  = [f"{v:.0f} W"   for v in power_centres]
    rpm_labels    = [f"{v:.2f} RPM" for v in rpm_centres]

    df_img["pow_bin"] = pd.cut(df_img["Power"],           bins=power_edges,
                               labels=False, include_lowest=True).astype("Int64")
    df_img["rpm_bin"] = pd.cut(df_img["PowderFeed(RPM)"], bins=rpm_edges,
                               labels=False, include_lowest=True).astype("Int64")

    cell  = 2.1
    fig_w = N * cell + 2.4   # extra left margin for arrow + label
    fig_h = N * cell + 2.2   # extra bottom margin for arrow + label + title

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("white")

    # Grid occupies a central region; margins hold the arrows
    L, R, T, B = 0.16, 0.98, 0.89, 0.17
    outer = gridspec.GridSpec(1, 1, figure=fig, left=L, right=R, top=T, bottom=B)
    inner = gridspec.GridSpecFromSubplotSpec(N, N, subplot_spec=outer[0],
                                             hspace=0.04, wspace=0.04)

    for row in range(N):
        for col in range(N):
            ax = fig.add_subplot(inner[N - 1 - row, col])  # row 0 = lowest Power

            sub = df_img[(df_img["pow_bin"] == row) & (df_img["rpm_bin"] == col)]

            if sub.empty:
                ax.set_facecolor("#f0f0f0")
                ax.text(0.5, 0.5, "—", ha="center", va="center",
                        transform=ax.transAxes, fontsize=16, color="#888888")
            else:
                best = sub.iloc[0]
                try:
                    img = load_micrograph(best["img_path"])
                    ax.imshow(img, aspect="auto")
                    # scale bar on every bead; text label only on the bottom-right
                    add_scale_bar(ax, img, best, fontsize=LABEL_FS_GRID,
                                  label=(row == 0 and col == N - 1))
                    if row == N - 1 and col == 0:          # top-left bead: w/h/d key
                        add_geometry_key(ax, img, best, fontsize=LABEL_FS_GRID)
                except Exception:
                    ax.set_facecolor("#ffe0e0")
                    ax.text(0.5, 0.5, "err", ha="center", va="center",
                            transform=ax.transAxes, fontsize=8)

                # AR / DR annotation (bottom-left)
                lines = []
                if pd.notna(best.get("actual_AR")):
                    lines.append(f"AR = {best['actual_AR']:.2f}")
                if pd.notna(best.get("actual_DR")):
                    lines.append(f"DR = {best['actual_DR']:.1f}%")
                if lines:
                    # top-left bead carries the w/h/d key, so its values box
                    # moves to the empty top-left corner to stay clear of it
                    tl = (row == N - 1 and col == 0)
                    ax.text(0.03, 0.97 if tl else 0.03, "\n".join(lines),
                            transform=ax.transAxes, fontsize=LABEL_FS_GRID,
                            fontweight="bold",
                            color="white", va="top" if tl else "bottom", ha="left", zorder=5,
                            bbox=dict(boxstyle="round,pad=0.25",
                                      fc="black", alpha=0.60, lw=0))

            ax.set_xticks([])
            ax.set_yticks([])
            feas = (not sub.empty) and bool(sub.iloc[0]["act_feasible"])
            for sp in ax.spines.values():
                if feas:
                    sp.set_linewidth(FEAS_LW)
                    sp.set_edgecolor(FEAS_COLOR)
                    sp.set_zorder(8)
                else:
                    sp.set_linewidth(0.6)
                    sp.set_edgecolor("#444444")

            # Column header (top row only)
            if row == N - 1:
                ax.set_title(rpm_labels[col], fontsize=10, pad=4, fontweight="bold")
            # Row label (leftmost column only)
            if col == 0:
                ax.set_ylabel(power_labels[row], fontsize=10,
                              fontweight="bold", labelpad=5)

    # ── Directional arrows ──────────────────────────────────────────────────
    # Increasing Laser Power: vertical arrow on the left, pointing up
    #   x position: ~midpoint of left margin
    #   y span: bottom of grid → top of grid
    ax_x = (L - 0.005) / 2          # horizontal centre of left margin
    fig_arrow(fig,
              ax_x, B + 0.01,
              ax_x, T - 0.01,
              "Increasing Laser Power",
              label_kw=dict(rotation=90, va="center",
                            bbox=dict(fc="white", lw=0, pad=1)))

    # Increasing Powder RPM: horizontal arrow at bottom, pointing right
    #   y position: ~midpoint of bottom margin
    ax_y = (B - 0.01) / 2           # vertical centre of bottom margin
    fig_arrow(fig,
              L + 0.01, ax_y,
              R - 0.01, ax_y,
              "Increasing Powder Feed Rate (RPM)",
              label_kw=dict(va="center",
                            bbox=dict(fc="white", lw=0, pad=1)))

    # Legend for the feasibility border
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc="none", ec=FEAS_COLOR, lw=FEAS_LW,
                              label="Feasible (AR < 3 and 20% ≤ DR ≤ 30%)")],
               loc="center right", bbox_to_anchor=(R, (B + (B - 0.01) / 2) / 2 + 0.005),
               frameon=False, fontsize=11, handlelength=1.6, handleheight=1.1)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Best beads per iteration
# ═════════════════════════════════════════════════════════════════════════════
def make_iteration_comparison(df_img, out_path, n_per_iter: int = 3):
    """
    For each iteration with images, show the n_per_iter beads closest to the
    objective: DR closest to 25 % and AR < 3 (ranked by obj_prox).
    """
    iters   = sorted(df_img["iteration"].unique())
    n_it    = len(iters)

    cell_w, cell_h = 3.0, 3.2
    fig_w = n_per_iter * cell_w + 2.2   # extra left for arrow
    fig_h = n_it * cell_h + 1.2

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("white")

    L, R, T, B = 0.16, 0.98, 0.93, 0.04
    outer = gridspec.GridSpec(n_it, n_per_iter, figure=fig,
                              hspace=0.10, wspace=0.04,
                              left=L, right=R, top=T, bottom=B)

    rank_labels = ["Best", "2nd Best", "3rd Best", "4th Best", "5th Best"]

    for r_idx, it in enumerate(iters):
        # Prioritize measured feasibility first so all top-3 Iteration 1 beads are feasible
        sub = (df_img[df_img["iteration"] == it]
               .sort_values(["act_feasible", "obj_prox"], ascending=[False, True])
               .head(n_per_iter))

        for c_idx in range(n_per_iter):
            ax = fig.add_subplot(outer[r_idx, c_idx])

            if c_idx < len(sub):
                row_data = sub.iloc[c_idx]
                try:
                    img = load_micrograph(row_data["img_path"])
                    ax.imshow(img, aspect="auto")
                    # scale bar on every bead; text label only on the bottom-right
                    add_scale_bar(ax, img, row_data, fontsize=LABEL_FS_ITER,
                                  label=(r_idx == n_it - 1 and c_idx == n_per_iter - 1))
                    if r_idx == 0 and c_idx == 0:                       # top-left bead: w/h/d key
                        add_geometry_key(ax, img, row_data, fontsize=LABEL_FS_ITER)
                except Exception:
                    ax.set_facecolor("#ffe0e0")
                    ax.text(0.5, 0.5, "load err", ha="center", va="center",
                            transform=ax.transAxes, fontsize=8)

                # Parameter overlay (bottom-left)
                ann_lines = [
                    f"{row_data['Power']:.0f} W",
                    f"{row_data['PowderFeed(RPM)']:.2f} RPM",
                ]
                if pd.notna(row_data.get("actual_AR")):
                    ann_lines.append(f"AR = {row_data['actual_AR']:.2f}")
                if pd.notna(row_data.get("actual_DR")):
                    ann_lines.append(f"DR = {row_data['actual_DR']:.1f}%")
                tl = (r_idx == 0 and c_idx == 0)    # values box clear of the w/h/d key
                ax.text(0.03, 0.97 if tl else 0.03, "\n".join(ann_lines),
                        transform=ax.transAxes, fontsize=LABEL_FS_ITER,
                        fontweight="bold",
                        color="white", va="top" if tl else "bottom", ha="left", zorder=5,
                        bbox=dict(boxstyle="round,pad=0.25",
                                  fc="black", alpha=0.60, lw=0))

                # Column title (top row only)
                if r_idx == 0:
                    ax.set_title(rank_labels[c_idx], fontsize=11,
                                 fontweight="bold", pad=5)
            else:
                ax.set_facecolor("#f5f5f5")
                ax.text(0.5, 0.5, "—", ha="center", va="center",
                        transform=ax.transAxes, fontsize=18, color="#aaaaaa")

            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.6)
                sp.set_edgecolor("#444444")

            # Row label (left column only)
            if c_idx == 0:
                ax.set_ylabel(f"Iteration {it}", fontsize=12,
                              fontweight="bold", labelpad=8)

    # ── Directional arrow: increasing iteration, pointing down ──────────────
    ax_x = (L - 0.005) / 2
    fig_arrow(fig,
              ax_x, T - 0.01,
              ax_x, B + 0.01,
              "Increasing Iteration",
              label_kw=dict(rotation=90, va="center",
                            bbox=dict(fc="white", lw=0, pad=1)))


    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}")


