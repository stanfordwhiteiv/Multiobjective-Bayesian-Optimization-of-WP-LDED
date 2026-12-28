#!/usr/bin/env python3
"""Build supplemental_information.docx with the formatting (styles, page set-up, header/footer) of the revised manuscript.

    python scripts/make_supplement_docx.py MANUSCRIPT.docx OUT.docx [supplemental_dir]
"""
import copy
import struct
import sys
from pathlib import Path

import docx
import pandas as pd
from docx.enum.text import WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Emu, Inches

src, dst = sys.argv[1:3]
SUP = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).resolve().parents[1] / "supplemental"
d = docx.Document(src)
body = d.element.body

# ---- keep title + author block, drop the rest of the body (keep section properties)
keep = list(body)[:7]
sect = body.find(qn("w:sectPr"))
authors = [copy.deepcopy(e) for e in keep]
for e in list(body):
    if e is not sect:
        body.remove(e)
for e in authors:
    sect.addprevious(e)
# drop comments and unused images inherited from the manuscript
for rid, rel in list(d.part.rels.items()):
    if any(k in rel.reltype for k in ("comments", "people")) or rel.reltype.endswith("/image"):
        if rel.reltype.endswith("/image") and f'"{rid}"' in d.element.xml:
            continue
        del d.part.rels[rid]

title = d.paragraphs[0]
title.runs[0].text = "Supplemental Information"
for r in title.runs[1:]:
    r.text = ""
sub = d.add_paragraph("Multi-Objective Bayesian Optimization for Geometric Quality Control in Wire-Powder Laser Directed Energy Deposition", style="Normal")
sub.runs[0].italic = True
authors_p = d.paragraphs[1]
sub._p.getparent().remove(sub._p)
authors_p._p.addnext(sub._p)


def png_size(path):
    with open(path, "rb") as f:
        b = f.read(32)
    return struct.unpack(">II", b[16:24])


def heading(text, level=1):
    return d.add_paragraph(text, style=f"Heading {level}")


def figure(path, caption, max_w=6.5, max_h=7.4):
    w, h = png_size(path)
    width = Inches(max_w)
    if max_w * h / w > max_h:
        width = Inches(max_h * w / h)
    p = d.add_paragraph(style="Captioned Figure")
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=width)
    d.add_paragraph(caption, style="Image Caption")


def table(caption, header, rows, widths, note=None, bold_first_col=False):
    cp = d.add_paragraph(caption, style="Table Caption")
    cp.paragraph_format.keep_with_next = True
    t = d.add_table(rows=1 + len(rows), cols=len(header))
    t.style = d.tables[0].style if d.tables else None
    tbl = t._tbl
    pr = tbl.tblPr
    for ch in list(pr):
        pr.remove(ch)
    for tag, attrs in (("w:tblStyle", {"w:val": "Table"}), ("w:tblW", {"w:w": "0", "w:type": "auto"}), ("w:jc", {"w:val": "center"}),
                       ("w:tblLook", {"w:val": "04A0", "w:firstRow": "1", "w:lastRow": "0", "w:firstColumn": "1", "w:lastColumn": "0",
                                      "w:noHBand": "0", "w:noVBand": "1"})):
        e = pr.makeelement(qn(tag), {qn(k): v for k, v in attrs.items()})
        pr.append(e)
    for gc, w in zip(tbl.tblGrid, widths):
        gc.set(qn("w:w"), str(w))
    n = len(rows)
    for ri, row in enumerate([header] + rows):
        tr = t.rows[ri]._tr
        trpr = tr.get_or_add_trPr()
        trpr.append(trpr.makeelement(qn("w:cantSplit"), {}))
        if ri == 0:
            trpr.append(trpr.makeelement(qn("w:tblHeader"), {}))
        trpr.append(trpr.makeelement(qn("w:jc"), {qn("w:val"): "center"}))
        for ci, text in enumerate(row):
            cell = t.rows[ri].cells[ci]
            tcpr = cell._tc.get_or_add_tcPr()
            for ch in list(tcpr):
                tcpr.remove(ch)
            tcpr.append(tcpr.makeelement(qn("w:tcW"), {qn("w:w"): str(widths[ci]), qn("w:type"): "dxa"}))
            b = tcpr.makeelement(qn("w:tcBorders"), {})
            if ri == 0:
                b.append(b.makeelement(qn("w:top"), {qn("w:val"): "single", qn("w:sz"): "8", qn("w:space"): "0", qn("w:color"): "000000"}))
                b.append(b.makeelement(qn("w:bottom"), {qn("w:val"): "single", qn("w:sz"): "4", qn("w:space"): "0", qn("w:color"): "000000"}))
            elif ri == n:
                b.append(b.makeelement(qn("w:bottom"), {qn("w:val"): "single", qn("w:sz"): "8", qn("w:space"): "0", qn("w:color"): "000000"}))
            elif ci == 0 and text and row_group_start.get(ri):
                b.append(b.makeelement(qn("w:top"), {qn("w:val"): "single", qn("w:sz"): "2", qn("w:space"): "0", qn("w:color"): "999999"}))
            if len(b):
                tcpr.append(b)
            tcpr.append(tcpr.makeelement(qn("w:vAlign"), {qn("w:val"): "center"}))
            p = cell.paragraphs[0]
            p.style = d.styles["Compact"]
            pf = p.paragraph_format
            pf.space_before = pf.space_after = Emu(60 * 635)
            pf.first_line_indent = 0
            p.alignment = 0
            run = p.add_run(text)
            run.font.size = None
            if ri == 0 or (bold_first_col and ci == 0):
                run.bold = True
    if note:
        d.add_paragraph(note, style="Body Text")


row_group_start = {}

# ---------------------------------------------------------------- content
fig_dir, tab_dir = SUP / "figures", SUP / "tables"

heading("S1\tParameter-Space Projections")
figure(fig_dir / "figS1_pc1_pc2.png",
       "Figure S1: PCA of the eight-dimensional process parameter space projected onto PC1 (24.1% variance) and PC2 (17.0% variance). "
       "(a) Feasible specimens identified by DoE (n=24, blue squares) and BO (n=50, orange stars) overlaid on all experiments (gray). "
       "(b) BO feasible and infeasible specimens by optimization iteration (Iter 1 to 5).", max_w=5.3)
figure(fig_dir / "figS2_pc1_pc3.png",
       "Figure S2: PCA of the eight-dimensional process parameter space projected onto PC1 (24.1% variance) and PC3 (14.4% variance). "
       "Panels as in Figure S1.")

heading("S2\tSHAP Analysis with Linear Energy Density")
figure(fig_dir / "figS3_shap_led_whd.png",
       "Figure S3: Mean absolute SHAP feature importance for (a) bead width w, (b) bead height h, and (c) penetration depth d when laser power and "
       "scan speed are replaced by the linear energy density LED = 60P/v (J/mm).")
figure(fig_dir / "figS4_shap_led_dr_ar.png",
       "Figure S4: Mean absolute SHAP feature importance for (a) DR and (b) AR with LED in place of laser power and scan speed.")
figure(fig_dir / "figS5_shap_led_beeswarm.png",
       "Figure S5: SHAP beeswarm plots for (a) DR and (b) AR with LED in place of laser power and scan speed. Color encodes the normalized "
       "feature value (blue = low, red = high).")

heading("S3\tSHAP Beeswarm Plots for Bead Dimensions")
figure(fig_dir / "figS6_shap_beeswarm_whd.png",
       "Figure S6: SHAP beeswarm plots for (a) bead width w, (b) bead height h, and (c) penetration depth d. Each point is one measured bead; "
       "color encodes the normalized feature value (blue = low, red = high). Features are ranked by mean |\u03d5|.")

heading("S4\tGaussian Process Settings")
s1 = pd.read_csv(tab_dir / "tableS1_gp_settings.csv")
rows = [[r["Output"], r["Kernel"], f"{r['Smoothness ν']:g}", r["Length-scale prior"], r["Output-scale prior"],
         f"{r['Fitted output scale']:.2f}", f"{r['Fitted noise variance']:.3f}"] for _, r in s1.iterrows()]
table("Table S1: Gaussian process settings selected for each geometric output on the full 180-bead dataset. The kernel is a Matérn kernel with "
      "automatic relevance determination and a scale factor. Settings were selected by repeated 10-fold cross-validation (RMSE). Fitted values "
      "refer to standardized inputs and outputs. The BO procedure re-initialized the surrogates at every iteration.",
      ["Output", "Kernel", "ν", "Length-scale prior", "Output-scale prior", "Fitted output scale", "Fitted noise variance"], rows,
      [1700, 900, 500, 1900, 2000, 1100, 1200])
s1b = pd.read_csv(tab_dir / "tableS1b_fitted_lengthscales.csv")
cols = ["Power", "Speed", "WireFeed(%)", "PowderGas(L/min)", "PowderFeed(RPM)", "Zheight(mm)", "Amp(A)", "ArGas(%)"]
hdr = ["Output", "Power", "Speed", "Wire feed", "Powder gas", "Powder feed", "Z-height", "Hot-wire current", "Ar gas"]
names = {"w": "Bead width w", "h": "Bead height h", "d": "Penetration depth d"}
rows = [[names[r["target"]]] + [f"{r[c]:.2f}" for c in cols] for _, r in s1b.iterrows()]
table("Table S2: Fitted length-scales of the Gaussian process surrogates for each input (standardized units; larger values indicate a weaker "
      "dependence on that input) for the settings in Table S1.", hdr, rows, [1750] + [950] * 8)

h5 = heading("S5\tSurrogate Predictive Accuracy")
h5.paragraph_format.page_break_before = True
s3 = pd.read_csv(tab_dir / "tableS2_bo_metrics.csv")
info = pd.read_csv(tab_dir / "tableS2_info.csv").iloc[0]
fmt = {"w (µm)": 1, "h (µm)": 1, "d (µm)": 1, "AR = w/h": 2, "DR = d/(d+h)": 3}
label = {"Spearman": "Spearman ρ", "Kendall": "Kendall τ", "RMSE": "RMSE", "MAE": "MAE", "NLPD": "NLPD", "Cov95": "95% interval coverage",
         "AUC": "ROC AUC", "AP": "Average precision", "Brier": "Brier score", "Precision@30": "Precision@30"}
rows, last = [], None
for _, r in s3.iterrows():
    q, m = r["Quantity"], r["Metric"]
    dec = 3 if m in ("Spearman", "Kendall", "Cov95", "AUC", "AP", "Brier", "Precision@30") else (2 if m == "NLPD" else fmt[q])
    if q != last:
        row_group_start[len(rows) + 1] = True
    rows.append([q if q != last else "", label[m], f"{r['Estimate']:.{dec}f}", f"[{r['CI_low']:.{dec}f}, {r['CI_high']:.{dec}f}]"])
    last = q
table(f"Table S3: Cross-validated predictive accuracy of the tuned surrogates on the {int(info.n_beads)} measured beads, with 95% bootstrap confidence "
      f"intervals. Out-of-fold predictions come from {int(info.repeats)} repeats of {int(info.folds)}-fold cross-validation. Each metric was computed on the same "
      f"bootstrap resample of beads for every repeat and averaged over repeats; intervals are the 2.5th and 97.5th percentiles of {int(info.bootstrap)} resamples. "
      f"AR and DR were computed from the predicted means of w, h, and d. P(feasible) was estimated by Monte Carlo sampling of the predictive marginals "
      f"({int(round(info.base_rate * info.n_beads))} of {int(info.n_beads)} beads are feasible, {info.base_rate * 100:.1f}%). Precision@30 is the fraction of feasible beads among the "
      f"30 beads with the highest P(feasible), matching the BO batch size. NLPD is the negative log predictive density (µm units for w, h, d).",
      ["Quantity", "Metric", "Estimate", "95% CI"], rows, [2300, 2800, 1700, 2500])
d.save(dst)
print("saved", dst)
