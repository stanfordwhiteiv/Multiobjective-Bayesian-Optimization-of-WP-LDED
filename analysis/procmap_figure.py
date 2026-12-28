#!/usr/bin/env python3
"""Main-text processing-map figure: 2 x 2 panel of GP-predicted P(feasible) with constraint borders.

Panels (y vs x):  (a) laser power vs powder feed rate   (b) laser power vs scan speed
                  (c) powder feed rate vs scan speed    (d) laser power vs hot-wire current

Every panel shows
  * P(feasible) from Monte-Carlo propagation of the tuned w, h, d GP posteriors (filled, shared colour bar),
  * the DR = 0.20 and 0.30 borders and the optimisation target DR = 0.25 as heavy solid black labelled curves
    (GP posterior means; drawn only where AR < 3), and the AR = 3 limit as a heavy dashed black labelled curve,
  * P(feasible) = 0.25, 0.50 and 0.75 contours as thin dashed labelled curves (hidden where they coincide with a border),
  * one arrow for the direction of increasing DR and one for increasing AR.
Parameters not on the axes are fixed at the reference condition of gp_process_maps.fixed_reference (Z-height 5.85 mm).

It also writes  figures/process_maps/tables/procmap_probe_points.csv : the model prediction at the operating
points discussed in the manuscript (equal linear energy density pair; scan-speed compensation example).

    python analysis/procmap_figure.py          # ~1 min on a GPU
"""
import os
import sys
import json

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gp_process_maps as m  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import contourpy  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

PANELS = [("power_vs_powderfeed", "(a)"), ("power_vs_speed", "(b)"),
          ("powderfeed_vs_speed", "(c)"), ("power_vs_hotwire", "(d)")]
P_LEVELS = (0.25, 0.50, 0.75)
DR_MID = 0.25
INK, AR_COL, PCOL = "#111111", "#B3283A", "#0B2A5B"
HEAVY = dict(color=INK, lw=1.7)
HEAVY_AR = dict(color=INK, lw=1.7, ls=(0, (4.0, 1.6)))
THIN = dict(color=PCOL, lw=0.85, ls=(0, (3.2, 1.8)))
HALO = [pe.withStroke(linewidth=2.2, foreground=(1, 1, 1, 0.75))]
SHORT = {"Laser Power": "Laser power", "Scan Speed": "Scan speed", "Powder Feed Rate": "Powder feed rate",
         "Hot-wire Current": "Hot-wire current", "Z-height": "Z-height"}

# geometry (inches)
W, H = 7.55, 7.30
AW, AH = 2.62, 2.30
L0, GX = 0.66, 0.80
B0, GY = 1.38, 0.86
CBX = L0 + 2 * AW + GX + 0.16


def border_sections(u, AR, DR):
    """DR = 0.20 / 0.30 borders and DR = 0.25 target (kept where AR < 3) plus the full AR = 3 limit."""
    secs = [q for q in m.border_sections(u, AR, DR) if q[0] != "AR3"]
    # the AR = 3 limit is drawn along its full length, also outside the DR window
    secs += [("AR3", line, AR) for line in contourpy.contour_generator(u, u, AR).lines(m.AR_MAX)]
    fa = RegularGridInterpolator((u, u), AR)
    for line in contourpy.contour_generator(u, u, DR).lines(DR_MID):
        ok = fa(line[:, ::-1]) <= m.AR_MAX + 0.01
        for i, j in m.runs(ok):
            if j > i:
                secs.append(("DR25", line[i:j + 1], DR))
    return secs


LAB = {"AR3": "AR = 3", "DR20": "DR = 0.20", "DR30": "DR = 0.30", "DR25": "DR = 0.25"}


def panel(fig, ax, D, gps, ref, pair, tag, n=161, nb=241):
    ykey, xkey = pair.split("_vs_")
    xn, xlab, xun = m.VAR[xkey]
    yn, ylab, yun = m.VAR[ykey]
    xi, yi = D["names"].index(xn), D["names"].index(yn)
    u, xr, yr, Pp = m.slice_points(D, ref, xi, yi, n)
    mu, sd = m.post_on_slice(D, gps, Pp)
    pf = m.mc_pfeas(mu, sd, ns=8000).reshape(n, n)
    ub, _, _, Pb = m.slice_points(D, ref, xi, yi, nb)
    mub, _ = m.post_on_slice(D, gps, Pb)
    hb = np.maximum(mub["h"], 1.0)
    AR = (mub["w"] / hb).reshape(nb, nb)
    DR = (mub["d"] / (mub["d"] + hb)).reshape(nb, nb)
    secs = border_sections(ub, AR, DR)

    X_ = xr[0] + u * (xr[1] - xr[0])
    Y_ = yr[0] + u * (yr[1] - yr[0])
    cf = ax.contourf(X_, Y_, pf, levels=np.linspace(0, 1, 21), cmap="Blues", vmin=0, vmax=1, zorder=1)
    ax.set_xlim(*xr)
    ax.set_ylim(*yr)
    ax.set_xlabel(f"{SHORT[xlab]} ({xun})", fontsize=8.6)
    ax.set_ylabel(f"{SHORT[ylab]} ({yun})", fontsize=8.6)
    ax.tick_params(labelsize=7.4, width=0.7, length=2.8)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
    ax.set_title(f"{tag} {SHORT[ylab]} vs. {SHORT[xlab] if xlab.startswith("Z") else SHORT[xlab].lower()}", fontsize=9.2, fontweight="bold", loc="left", pad=5)

    px = lambda p: np.asarray(p) * [AW, AH]
    tx = lambda p: (xr[0] + p[0] * (xr[1] - xr[0]), yr[0] + p[1] * (yr[1] - yr[0]))
    txa = lambda q: np.c_[xr[0] + q[:, 0] * (xr[1] - xr[0]), yr[0] + q[:, 1] * (yr[1] - yr[0])]

    # ---- line pieces in inch space
    lines = []                                   # dict(kind, label, t, xy)
    for key, pts, _ in secs:
        if len(pts) > 3:
            t, xy = m.resample(pts, AW, AH, step=0.015)
            lines.append(dict(kind="border", key=key, label=LAB[key], t=t, xy=xy))
    bpts = np.vstack([px(l_["xy"]) for l_ in lines]) if lines else np.zeros((1, 2)) + 99
    tree_b = cKDTree(bpts)
    for lv in P_LEVELS:
        for pts in contourpy.contour_generator(u, u, pf).lines(lv):
            if len(pts) < 4:
                continue
            t, xy = m.resample(pts, AW, AH, step=0.015)
            near = m.clean_mask(tree_b.query(px(xy))[0] < 0.045, t, min_run=0.12, max_gap=0.12)
            for i, j in m.runs(~near):
                if j > i and (t[j] - t[i]) > 0.10:
                    lines.append(dict(kind="prob", key=f"P{lv}", label=f"{lv:.2f}", t=t[i:j + 1], xy=xy[i:j + 1]))

    # ---- label placement (inline, in a gap of the line, clear of other labels and of the frame)
    placed = []
    wlab = lambda s, fs: (0.0085 * fs * len(s) + 0.06) / 2

    def capsule(c, ang, half, k=9):
        a = np.radians(ang)
        d_ = np.array([np.cos(a), np.sin(a)])
        return c[None] + np.linspace(-half, half, k)[:, None] * d_[None]

    allpts = np.vstack([px(l_["xy"]) for l_ in lines]) if lines else np.zeros((1, 2)) + 99
    own_id = np.concatenate([np.full(len(l_["xy"]), k) for k, l_ in enumerate(lines)]) if lines else np.zeros(1)
    tree_all = cKDTree(allpts)
    done = set()
    order = sorted(range(len(lines)), key=lambda k: (lines[k]["kind"] != "border", -(lines[k]["t"][-1] - lines[k]["t"][0])))
    for k in order:
        ln = lines[k]
        fs = 6.9 if ln["kind"] == "border" else 6.0
        if ln["kind"] == "prob" and ln["key"] in done:
            continue
        if ln["kind"] == "border" and (ln["key"], "x") in done and ln["key"] != "AR3":
            # a second label for the same border only on a long, separate piece
            if ln["t"][-1] - ln["t"][0] < 2.0:
                continue
        half = wlab(ln["label"], fs)
        Ls = ln["t"][-1] - ln["t"][0]
        if Ls < 2 * half + 0.12:
            continue
        best = None
        for f_ in sorted(np.linspace(0.08, 0.92, 43), key=lambda v: abs(v - 0.5)):
            tt = ln["t"][0] + f_ * Ls
            if tt - half < ln["t"][0] + 0.04 or tt + half > ln["t"][-1] - 0.04:
                continue
            c = px([np.interp(tt, ln["t"], ln["xy"][:, 0]), np.interp(tt, ln["t"], ln["xy"][:, 1])])
            a_ = px([np.interp(tt - 0.08, ln["t"], ln["xy"][:, 0]), np.interp(tt - 0.08, ln["t"], ln["xy"][:, 1])])
            b_ = px([np.interp(tt + 0.08, ln["t"], ln["xy"][:, 0]), np.interp(tt + 0.08, ln["t"], ln["xy"][:, 1])])
            v = b_ - a_
            ang_raw = np.degrees(np.arctan2(v[1], v[0]))
            cap = capsule(c, ang_raw, half + 0.03)
            dl = min([np.min(np.hypot(*(cap[:, None, :] - o[None]).transpose(2, 0, 1))) for o in placed] + [9])
            # distance to *other* lines (a label must not sit on a neighbouring curve)
            dd, ii = tree_all.query(cap, k=12)
            other = np.where(own_id[ii] != k, dd, 9).min()
            edge = min(cap[:, 0].min(), AW - cap[:, 0].max(), cap[:, 1].min(), AH - cap[:, 1].max())
            score = min(dl - 0.22, other - 0.07, edge - 0.05)
            if best is None or score > best[0]:
                best = (score, tt, c, ang_raw)
            if score >= 0.05:
                break
        if best is None or best[0] < -0.03:
            continue
        _, tt, c, ang_raw = best
        ang = ang_raw + 180 if ang_raw > 90 else ang_raw - 180 if ang_raw < -90 else ang_raw
        ln.setdefault("gaps", []).append((tt - half - 0.025, tt + half + 0.025))
        ln.setdefault("texts", []).append((c, ang, fs))
        placed.append(capsule(c, ang, half + 0.03))
        done.add(ln["key"] if ln["kind"] == "prob" else (ln["key"], "x"))

    # ---- draw
    for ln in lines:
        st = THIN if ln["kind"] != "border" else HEAVY_AR if ln["key"] == "AR3" else HEAVY
        keep = np.ones(len(ln["t"]), bool)
        for g0, g1 in ln.get("gaps", []):
            keep &= ~((ln["t"] > g0) & (ln["t"] < g1))
        for i, j in m.runs(keep):
            if j > i:
                q = txa(ln["xy"][i:j + 1])
                ax.plot(q[:, 0], q[:, 1], zorder=6 if ln["kind"] == "border" else 5, solid_capstyle="butt",
                        dash_capstyle="butt", **st)
        for c, ang, fs in ln.get("texts", []):
            lab = ln["label"] if ln["kind"] == "border" else f"P = {ln['label']}"
            ax.text(*tx(c / [AW, AH]), lab if ln["kind"] == "border" else ln["label"],
                    color=INK if ln["kind"] == "border" else PCOL, fontsize=fs,
                    fontweight="bold" if ln["kind"] == "border" else "normal", fontstyle="normal" if ln["kind"] == "border" else "italic",
                    rotation=ang, rotation_mode="anchor", ha="center", va="center", zorder=9, path_effects=HALO)

    # ---- one DR arrow and one AR arrow, in open space
    dvA, duA = np.gradient(AR, ub, ub)
    dvD, duD = np.gradient(DR, ub, ub)
    gAR = (RegularGridInterpolator((ub, ub), duA), RegularGridInterpolator((ub, ub), dvA))
    gDR = (RegularGridInterpolator((ub, ub), duD), RegularGridInterpolator((ub, ub), dvD))
    gx, gy = np.meshgrid(np.linspace(0.10, 0.90, 21), np.linspace(0.12, 0.88, 17))
    cand = np.c_[gx.ravel(), gy.ravel()]
    lab_pts = np.vstack(placed) if placed else np.zeros((1, 2)) + 99
    chosen = []
    for kind in ("DR", "AR"):
        fu, fv = gDR if kind == "DR" else gAR
        q = cand[:, ::-1]
        g = np.c_[fu(q) / AW, fv(q) / AH]
        g = g / (np.hypot(g[:, 0], g[:, 1])[:, None] + 1e-30)
        tip = cand + g * 0.30 / [AW, AH]
        lab = cand + g * 0.42 / [AW, AH]
        s_line = np.minimum.reduce([tree_all.query(px(cand))[0], tree_all.query(px(tip))[0], tree_all.query(px(lab))[0]])
        s_lab = np.minimum(cKDTree(lab_pts).query(px(cand))[0], cKDTree(lab_pts).query(px(lab))[0])
        inside = (lab[:, 0] > 0.05) & (lab[:, 0] < 0.95) & (lab[:, 1] > 0.06) & (lab[:, 1] < 0.94) & \
                 (tip[:, 0] > 0.03) & (tip[:, 0] < 0.97) & (tip[:, 1] > 0.03) & (tip[:, 1] < 0.97)
        s_prev = np.full(len(cand), 9.0)
        for p_, _ in chosen:
            s_prev = np.minimum(s_prev, np.hypot(*(px(cand) - px(p_)).T))
        score = np.minimum.reduce([s_line - 0.16, s_lab - 0.22, s_prev - 0.55]) + 0.02 * np.minimum(s_line, 0.6)
        score[~inside] = -9
        k = int(np.argmax(score))
        if score[k] < 0:
            continue
        pt = cand[k]
        chosen.append((pt, kind))
        col = INK if kind == "DR" else AR_COL
        ax.annotate("", xy=tx(tip[k]), xytext=tx(pt), zorder=8,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.36", color=col, lw=1.2, shrinkA=0, shrinkB=0))
        ax.text(*tx(lab[k]), kind, color=col, fontsize=6.9, fontweight="bold", ha="center", va="center", zorder=9, path_effects=HALO)
    print(f"[2x2] {pair:22s} borders={sorted({k for k, _, _ in secs})} labels={sum(len(l_.get('texts', [])) for l_ in lines)} arrows={[k for _, k in chosen]}")
    return cf


def panel_beads(ax, D, gps, ref, feas, pair, tag, n=161):
    """Supplemental panel: P(feasible) background and every measured bead, faded with distance from the slice."""
    from matplotlib.colors import to_rgba
    ykey, xkey = pair.split("_vs_")
    xn, xlab, xun = m.VAR[xkey]
    yn, ylab, yun = m.VAR[ykey]
    xi, yi = D["names"].index(xn), D["names"].index(yn)
    u, xr, yr, Pp = m.slice_points(D, ref, xi, yi, n)
    mu, sd = m.post_on_slice(D, gps, Pp)
    pf = m.mc_pfeas(mu, sd, ns=8000).reshape(n, n)
    X_, Y_ = xr[0] + u * (xr[1] - xr[0]), yr[0] + u * (yr[1] - yr[0])
    cf = ax.contourf(X_, Y_, pf, levels=np.linspace(0, 1, 21), cmap="Blues", vmin=0, vmax=1, zorder=1)
    # fade: RMS standardised distance of the six off-axis parameters from the fixed reference (as in gp_process_maps)
    others = [j for j in range(len(D["names"])) if j not in (xi, yi)]
    sig = D["Xo"][feas].std(0)
    drms = np.sqrt(np.mean(((D["Xo"][:, others] - ref[others]) / sig[others]) ** 2, axis=1))
    wgt = np.exp(-0.5 * (drms / 0.7) ** 2)
    alpha = np.clip(wgt, 0.03, 1.0)
    size = 5 + 24 * wgt
    order = np.argsort(alpha)
    mi, mf = order[~feas[order]], order[feas[order]]
    ax.scatter(D["Xo"][mi, xi], D["Xo"][mi, yi], s=size[mi] * 0.85, marker="X", c=[to_rgba("#222222", a) for a in alpha[mi]],
               edgecolors=[to_rgba("white", a) for a in alpha[mi]], linewidths=0.3, zorder=3, clip_on=False)
    ax.scatter(D["Xo"][mf, xi], D["Xo"][mf, yi], s=size[mf], facecolors=[to_rgba(m.ORANGE, a) for a in alpha[mf]],
               edgecolors=[to_rgba("black", min(1, a + 0.05)) for a in alpha[mf]], linewidths=0.6, zorder=4, clip_on=False)
    ax.set_xlim(*xr)
    ax.set_ylim(*yr)
    ax.set_xlabel(f"{SHORT[xlab]} ({xun})", fontsize=8.6)
    ax.set_ylabel(f"{SHORT[ylab]} ({yun})", fontsize=8.6)
    ax.tick_params(labelsize=7.4, width=0.7, length=2.8)
    for sp_ in ax.spines.values():
        sp_.set_linewidth(0.8)
    ax.set_title(f"{tag} {SHORT[ylab]} vs. {SHORT[xlab] if xlab.startswith("Z") else SHORT[xlab].lower()}", fontsize=9.2, fontweight="bold", loc="left", pad=5)
    return cf


def supplemental_figure(D, gps, ref, panels, name, nrows):
    from matplotlib.colors import to_rgba
    feas = m.feasible(D["Y"]["w"], D["Y"]["h"], D["Y"]["d"])
    Hs = B0 + nrows * AH + (nrows - 1) * GY + 0.40
    fig = plt.figure(figsize=(W, Hs), dpi=300)
    cf = None
    for idx, (pair, tag) in enumerate(panels):
        r, c = divmod(idx, 2)
        ax = fig.add_axes([(L0 + c * (AW + GX)) / W, (B0 + (nrows - 1 - r) * (AH + GY)) / Hs, AW / W, AH / Hs])
        cf = panel_beads(ax, D, gps, ref, feas, pair, tag)
    cax = fig.add_axes([CBX / W, B0 / Hs, 0.15 / W, (nrows * AH + (nrows - 1) * GY) / Hs])
    cb = fig.colorbar(cf, cax=cax, ticks=np.arange(0, 1.01, 0.25))
    cb.set_label("Predicted P(feasible)", fontsize=9)
    cb.ax.tick_params(labelsize=7.5, width=0.7)
    cb.outline.set_linewidth(0.7)
    n_i, n_b = int(feas[D["it"] == 0].sum()), int(feas[D["it"] > 0].sum())
    handles = [Line2D([], [], marker="o", ls="", ms=6, mfc=m.ORANGE, mec="black", mew=0.7,
                      label=f"Feasible bead (n = {n_i + n_b}: {n_i} initial + {n_b} BO)"),
               Line2D([], [], marker="X", ls="", ms=6, mfc="#222222", mec="white", mew=0.3, label=f"Infeasible bead (n = {int((~feas).sum())})"),
               Line2D([], [], marker="o", ls="", ms=4.5, mfc=to_rgba("#888888", 0.25), mec=to_rgba("black", 0.2), mew=0.5,
                      label="Faded and smaller: farther from the fixed slice in the other six parameters")]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=((L0 + AW + GX / 2) / W, 0.008 * 7.3 / Hs), ncol=2, fontsize=7.4,
                     frameon=True, fancybox=False, edgecolor="#999999", framealpha=1, columnspacing=1.4, labelspacing=0.45)
    leg.get_frame().set_linewidth(0.6)
    names = {"Power": ("laser power", "{:.0f} W"), "Speed": ("scan speed", "{:.0f} mm/min"), "WireFeed(%)": ("wire feed", "{:.0f}%"),
             "PowderGas(L/min)": ("powder gas", "{:.1f} L/min"), "PowderFeed(RPM)": ("powder feed", "{:.2f} RPM"),
             "Zheight(mm)": ("Z-height", "{:.2f} mm"), "Amp(A)": ("hot-wire current", "{:.0f} A"), "ArGas(%)": ("Ar", "{:.0f}%")}
    items = [f"{names[n_][0]} {names[n_][1].format(ref[j])}" for j, n_ in enumerate(D["names"])]
    fig.text((L0 + AW + GX / 2) / W, 0.66 / Hs, "Parameters not on the axes are fixed at: " + ", ".join(items[:4]) + ",\n" + ", ".join(items[4:]),
             ha="center", va="center", fontsize=7.0, color="#333333", linespacing=1.4)
    base = os.path.join(m.OUT, name)
    fig.savefig(base + ".png", dpi=600)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print("[supp] wrote", base + ".png")


def probe_points(D, gps, ref):
    """Model predictions at the operating points referred to in the manuscript."""
    pts = [("equal LED 96 J/mm (a)", dict(Power=800, Speed=500)),
           ("equal LED 96 J/mm (b)", dict(Power=960, Speed=600)),
           ("reference", dict()),
           ("faster scan", dict(Speed=600)),
           ("faster scan, lower power", dict(Speed=600, Power=750)),
           ("faster scan, higher powder feed", {"Speed": 600, "PowderFeed(RPM)": 2.90})]
    rows = []
    for name, ch in pts:
        x = ref.copy()
        for k, v in ch.items():
            x[D["names"].index(k)] = v
        mu, sd = m.post_on_slice(D, gps, x[None])
        pf = m.mc_pfeas(mu, sd, ns=200000)[0]
        w, h, d = (float(mu[k][0]) for k in m.TARGETS)
        rows.append(dict(point=name, **{n_: x[j] for j, n_ in enumerate(D["names"])},
                         w_um=w, w_sd=float(sd["w"][0]), h_um=h, h_sd=float(sd["h"][0]), d_um=d, d_sd=float(sd["d"][0]),
                         AR_mean=w / h, DR_mean=d / (d + h), P_feasible=pf))
    df = pd.DataFrame(rows)
    df["LED_J_per_mm"] = df["Power"] / df["Speed"] * 60          # W / (mm/min) -> J/mm
    return df


def main():
    D = m.load_data()
    best = json.load(open(m.BEST_JSON))
    best = {k: {**v, **({"ls": tuple(v["ls"]), "os": tuple(v["os"])} if v.get("ls") else {})} for k, v in best.items()}
    gps = {k: m.make_gp(D["Xs"], D["Y"][k], best[k]) for k in m.TARGETS}
    ref, _ = m.fixed_reference(D)

    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif"})
    fig = plt.figure(figsize=(W, H), dpi=300)
    cf = None
    for idx, (pair, tag) in enumerate(PANELS):
        r, c = divmod(idx, 2)
        left = L0 + c * (AW + GX)
        bottom = B0 + (1 - r) * (AH + GY)
        ax = fig.add_axes([left / W, bottom / H, AW / W, AH / H])
        cf = panel(fig, ax, D, gps, ref, pair, tag)
    cax = fig.add_axes([CBX / W, B0 / H, 0.15 / W, (2 * AH + GY) / H])
    cb = fig.colorbar(cf, cax=cax, ticks=np.arange(0, 1.01, 0.25))
    cb.set_label("Predicted P(feasible)", fontsize=9)
    cb.ax.tick_params(labelsize=7.5, width=0.7)
    cb.outline.set_linewidth(0.7)
    for lv in P_LEVELS:
        cb.ax.axhline(lv, color=PCOL, lw=0.9, ls=(0, (3.2, 1.8)))

    class HandlerArrow(m.HandlerArrow):
        pass
    handles = [Line2D([], [], **HEAVY, label="DR = 0.20 and 0.30 borders and DR = 0.25 target"),
               Line2D([], [], **HEAVY_AR, label="AR = 3 limit"),
               Line2D([], [], **THIN, label=r"$P(\mathrm{feasible})$ = 0.25, 0.50, 0.75 contours"),
               FancyArrowPatch((0, 0), (1, 0), color=INK, label="Direction of increasing DR"),
               FancyArrowPatch((0, 0), (1, 0), color=AR_COL, label="Direction of increasing AR")]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=((L0 + AW + GX / 2) / W, 0.008), ncol=3, fontsize=7.0,
                     frameon=True, fancybox=False, edgecolor="#999999", framealpha=1, columnspacing=1.2, handlelength=2.9,
                     labelspacing=0.45, handler_map={FancyArrowPatch: HandlerArrow()})
    leg.get_frame().set_linewidth(0.6)
    names = {"Power": ("laser power", "{:.0f} W"), "Speed": ("scan speed", "{:.0f} mm/min"), "WireFeed(%)": ("wire feed", "{:.0f}%"),
             "PowderGas(L/min)": ("powder gas", "{:.1f} L/min"), "PowderFeed(RPM)": ("powder feed", "{:.2f} RPM"),
             "Zheight(mm)": ("Z-height", "{:.2f} mm"), "Amp(A)": ("hot-wire current", "{:.0f} A"), "ArGas(%)": ("Ar", "{:.0f}%")}
    items = [f"{names[n][0]} {names[n][1].format(ref[j])}" for j, n in enumerate(D["names"])]
    txt = "Parameters not on the axes are fixed at: " + ", ".join(items[:4]) + ",\n" + ", ".join(items[4:])
    fig.text((L0 + AW + GX / 2) / W, 0.66 / H, txt, ha="center", va="center", fontsize=7.0, color="#333333", linespacing=1.4)

    out = m.OUT
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, "fig_processing_maps_2x2")
    fig.savefig(base + ".png", dpi=600)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print("[2x2] wrote", base + ".png")

    supplemental_figure(D, gps, ref, PANELS, "figS_processing_maps_beads_2x2", nrows=2)
    supplemental_figure(D, gps, ref, [("power_vs_zheight", "(a)"), ("zheight_vs_powderfeed", "(b)")],
                        "figS_processing_maps_beads_zheight", nrows=1)

    df = probe_points(D, gps, ref)
    df.to_csv(os.path.join(m.TAB, "procmap_probe_points.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(df[["point", "Power", "Speed", "PowderFeed(RPM)", "LED_J_per_mm", "w_um", "h_um", "d_um", "AR_mean", "DR_mean", "P_feasible"]].round(3).to_string())


if __name__ == "__main__":
    main()
