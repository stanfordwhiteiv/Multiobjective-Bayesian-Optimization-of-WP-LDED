#!/usr/bin/env python3
"""Create the revised manuscript from the original docx: tuned-GP description (3.2), GP-based SHAP (3.7, 4.3, 4.4, Table 6,
Figures 6-8) and cross-references to the supplemental information. The original file is not modified.

    python scripts/update_manuscript.py ORIGINAL.docx REVISED.docx FIG6.png FIG7.png FIG8.png
"""
import copy
import struct
import sys

import docx
from docx.oxml.ns import qn

M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
src, dst, f6, f7, f8 = sys.argv[1:6]
d = docx.Document(src)
P = d.paragraphs


def _in_math(el, root):
    a = el.getparent()
    while a is not None and a is not root:
        if a.tag == M + "oMath":
            return True
        a = a.getparent()
    return False


def _ts(p, math=False):
    return [e for e in p._p.iter(M + "t" if math else qn("w:t")) if math or not _in_math(e, p._p)]


def sub(p, old, new, math=False):
    """Replace text that may span several runs, keeping run/comment structure."""
    ts = _ts(p, math)
    full = "".join(t.text or "" for t in ts)
    full = full.replace("\xa0", " ")
    i = full.find(old)
    assert i >= 0 and full.find(old, i + 1) < 0, f"not unique/found: {old[:60]!r}"
    j, pos, first = i + len(old), 0, True
    for t in ts:
        s = t.text or ""
        a, b = pos, pos + len(s)
        pos = b
        if b <= i or a >= j:
            continue
        lo, hi = max(i, a) - a, min(j, b) - a
        t.text = s[:lo] + (new if first else "") + s[hi:]
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        first = False


def append(p, text):
    t = _ts(p)[-1]
    t.text = (t.text or "").rstrip() + " " + text.strip()
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")


def find(prefix):
    hits = [p for p in P if "".join(t.text or "" for t in _ts(p)).replace("\xa0", " ").startswith(prefix)]
    assert len(hits) == 1, (prefix, len(hits))
    return hits[0]


# ------------------------------------------------------------------ abstract / introduction
sub(find("Wire-powder laser directed energy deposition (WP-LDED) enables"),
    "powder feed rate, hot-wire current, and scan speed acting primarily through bead height",
    "powder feed rate, scan speed, and hot-wire current acting primarily through bead height")
p = find("This paper presents a constrained Bayesian optimization framework")
sub(p, "powder feed rate, hot-wire current, and scan speed, with Z-height as a secondary control",
    "powder feed rate, scan speed, and hot-wire current, with Z-height as a secondary width control")

# ------------------------------------------------------------------ 3.2
p = find("such that the posterior at any unobserved point is Gaussian")
for o in list(p._p.findall(M + "oMath")):
    p._p.remove(o)
sub(p, "The Matérn 2.5 kernel was selected for each surrogate based on 5-fold cross-validated  over the accumulated dataset, as it assumes twice-differentiable sample functions, a reasonable smoothness prior for bead geometry responses to continuous process parameters. Kernel hyperparameters were optimized by maximizing the log marginal likelihood using the L-BFGS-B optimizer [56].",
    "Each surrogate uses a Matérn kernel with automatic relevance determination (one length-scale per input), a learned output scale, and a learned Gaussian observation-noise term. The smoothness parameter ν and the Gamma priors on the length-scales and output scale were selected separately for each output by repeated 10-fold cross-validation on the 180 measured beads, using the root-mean-square error as the criterion. This selection gave ν = 0.5 for bead width and ν = 1.5 for bead height and penetration depth, so the surrogates assume less smooth responses than a twice-differentiable (Matérn 2.5) prior; the selected settings are listed in Supplemental Table S1. For a given configuration, the length-scales, output scale, and noise variance were optimized by maximizing the log marginal likelihood using the L-BFGS-B optimizer [56], and the fitted length-scales are given in Supplemental Table S2. Each BO iteration re-initialized the surrogates and repeated this configuration search on the data accumulated up to that point, so the settings used to propose an individual batch can differ from those in Table S1, which correspond to the full dataset. The cross-validated predictive accuracy of the surrogates, reported with bootstrap confidence intervals for the metrics relevant to the optimization (rank correlation, error, calibration, and feasibility classification), is given in Supplemental Table S3.")
sub(p, "so that learned length-scales are comparable across dimensions.",
    "so that learned length-scales are comparable across dimensions, and each output was standardized internally by the surrogate.")

# ------------------------------------------------------------------ 3.7
sub(find("To quantify the relative contribution"),
    "values were computed over the full accumulated dataset.",
    "values were computed exactly for the posterior-mean predictions of the tuned GP surrogates (Section 3.2) fitted to the 180 measured beads, using the interventional (marginal) formulation in which the same 180 beads serve as the background distribution and as the explained set.")
append(find("where  is the expected model output"),
       "Because the surrogates have eight inputs, all 2^8 = 256 feature coalitions were enumerated, so the values are exact rather than sampled, and the efficiency axiom was satisfied to numerical precision. AR and DR were evaluated from the posterior means of w, h, and d. Beeswarm plots for w, h, and d are given in Supplemental Figure S6.")
sub(find("where  is the expected model output"), "2^8", "2⁸")

# ------------------------------------------------------------------ 4.3
append(find("Figure 6 presents the mean absolute SHAP values"),
       "The corresponding beeswarm plots for the three surrogates, which show the direction of each effect, are provided in Supplemental Figure S6.")
sub(find("Figure 6: Mean absolute SHAP"),
    "Laser power dominates width, followed by argon gas content and scan speed; powder feed rate (RPM), hot-wire current, and scan speed dominate height; laser power dominates penetration depth.",
    "Laser power dominates width, followed by Z-height; powder feed rate (RPM), scan speed, and hot-wire current dominate height; laser power dominates penetration depth, followed by Z-height. Values are exact Shapley values of the GP posterior means over the 180 measured beads.")

p = find("For bead width (Figure 6a)")
sub(p, "130.2", "98.2", math=True)
sub(p, "followed at roughly one-third of that magnitude by argon gas content (43.0) and scan speed (40.5). Hot-wire current (23.3) and Z-height (23.0) show smaller secondary contributions, while powder feed rate (8.4), wire feed rate (8.3), and powder carrier gas flow rate (6.6) have weaker marginal effects.",
    "followed at less than half of that magnitude by Z-height (43.0). Scan speed (23.8), argon gas content (22.7), powder carrier gas flow rate (17.9), and wire feed rate (17.2) show smaller secondary contributions, while powder feed rate (14.0) and hot-wire current (12.8) have the weakest marginal effects.")
sub(p, "Laser power provides the second dominant contribution because", "Laser power provides the largest contribution because")
sub(p, "The intermediate role of scan speed is also consistent", "The smaller role of scan speed is also consistent")

p = find("For bead height (Figure 6b)")
sub(p, "68.9", "76.5", math=True)
sub(p, "followed by hot-wire current (59.9) and scan speed (59.2). Laser power (27.6), Z-height (14.4), wire feed rate (13.2), argon gas content (6.5), and powder carrier gas flow rate (4.4) contribute less strongly.",
    "followed by scan speed (66.9) and hot-wire current (50.1). Powder carrier gas flow rate (28.9), Z-height (24.6), laser power (21.3), argon gas content (19.4), and wire feed rate (17.1) contribute less strongly.")
sub(p, "captured more strongly by powder feed rate, hot-wire current, and scan speed.",
    "captured more strongly by powder feed rate, scan speed, and hot-wire current.")

p = find("For penetration depth (Figure 6c)")
sub(p, "117.0", "100.7", math=True)
sub(p, "Z-height (34.5) and powder feed rate (27.4) are the two most important secondary contributors, followed by argon gas content (22.7), hot-wire current (20.0), scan speed (15.1), wire feed rate (12.4), and powder carrier gas flow rate (1.3).",
    "Z-height (49.1) and powder feed rate (38.1) are the two most important secondary contributors, followed by argon gas content (35.5), hot-wire current (23.5), wire feed rate (21.1), scan speed (16.9), and powder carrier gas flow rate (5.5).")

p = find("Together, the three SHAP rankings")
sub(p, "with argon gas content and scan speed as secondary contributors.", "with Z-height as the main secondary contributor.")
sub(p, "through powder feed rate, hot-wire current, and scan speed.", "through powder feed rate, scan speed, and hot-wire current.")
sub(p, "with powder feed rate and Z-height acting as secondary controls through laser-powder attenuation, feedstock convergence, and power density.",
    "with Z-height and powder feed rate acting as secondary controls through power density, laser-powder attenuation, and feedstock convergence.")

# ------------------------------------------------------------------ 4.4
sub(find("Figure 7: Mean absolute SHAP"),
    "Laser power is the primary driver of DR; powder feed rate, hot-wire current, and scan speed are the leading controls for AR, with Z-height secondary.",
    "Laser power is the primary driver of DR, followed by powder feed rate; powder feed rate, scan speed, and hot-wire current are the leading controls for AR.")
p = find("For dilution ratio (Figure 7a)")
sub(p, "0.0729", "0.0618", math=True)
sub(p, "followed at roughly half the importance by powder feed rate (RPM, 0.0331). All other parameters contribute at substantially lesser value.",
    "followed at roughly two-thirds of that magnitude by powder feed rate (RPM, 0.0397), with Z-height (0.0285) and argon gas content (0.0242) next. All other parameters contribute at substantially lesser value.")

p = find("For AR value (Figure 7b)")
sub(p, "0.1860", "0.2101", math=True)
sub(p, ") and Z-height (0.0875) act asymmetrically: powder feed rate (0.1860) is the single strongest control for AR, followed by hot-wire current (0.1323) and scan speed (0.1252), while Z-height (0.0875) plays a smaller secondary role.",
    ") is the single strongest control for AR, followed by scan speed (0.1651) and hot-wire current (0.1251), with powder carrier gas flow rate (0.1013) next, while Z-height (0.0773) plays a smaller secondary role.")
sub(p, "make them the most powerful independent handles for shape control.",
    "make them complementary handles for shape control, although Z-height ranks below scan speed and hot-wire current in the present dataset.")
sub(p, "Conversely, large Z-height drives AR upward, consistent with the enlarged laser spot increasing bead width and therefore the numerator.",
    "Large Z-height likewise drives AR downward, in line with the negative effect of Z-height on bead width in the width surrogate (Supplemental Figure S6a).")
sub(find("Hot-wire current and scan speed form a second tier"), "Hot-wire current and scan speed form a second tier", "Scan speed and hot-wire current form a second tier")
sub(find("The weaker role of laser power in AR"),
    "The very small contribution of powder carrier gas flow rate again indicates that, within the tested range, its independent effect on AR was limited relative to powder feed rate and Z-height.",
    "Powder carrier gas flow rate, which contributes little to w, d, and DR, ranks fourth for AR (0.1013), where higher flow rates lower AR (Figure 8b), consistent with its larger effect on bead height in Figure 6b.")
sub(find("Table 6: Dominant"), "(Figure 8 for DR and AR)", "(Figure 8 for DR and AR, Supplemental Figure S6 for w, h, and d)")
sub(find("A complementary SHAP analysis replacing laser power"),
    "The LED parameterization preserves the dominant role of energy-related inputs across all three geometric surrogates and for DR, while maintaining the same mechanistic hierarchy for AR, confirming that",
    "In the LED parameterization, LED is the largest contributor to w, d, and DR and the third-largest for h, behind powder feed rate and hot-wire current. For AR it ranks fourth, behind powder feed rate, hot-wire current, and Z-height, so the AR hierarchy is led by the same feedstock-related inputs as in the main analysis. This confirms that")

# ------------------------------------------------------------------ 4.6 / conclusions
sub(find("In iteration 1, the GP surrogates are trained exclusively"), "AR control remains tied to powder feed rate and Z-height.",
    "AR control remains tied to powder feed rate, scan speed, and hot-wire current.")
sub(find("SHAP analysis of the trained surrogate models provided"),
    "whereas powder feed rate, hot-wire current, and scan speed drive AR", "whereas powder feed rate, scan speed, and hot-wire current drive AR")
sub(find("Three features distinguish this framework"), "SHAP is applied to the same surrogates used for the search.",
    "SHAP is applied to GP surrogates of the same form as those used for the search.")

# ------------------------------------------------------------------ Table 6
T = d.tables[11]
rows = {"Bead width, w": ["Laser power (98.2) ↑", "Z-height (43.0) ↓"],
        "Bead height, h": ["Powder feed rate (76.5) ↑", "Scan speed (66.9) ↓", "Hot-wire current (50.1) ↑"],
        "Penetration depth, d": ["Laser power (100.7) ↑", "Z-height (49.1) ↑", "Powder feed rate (38.1) ↓"],
        "Dilution ratio, DR": ["Laser power (0.0618) ↑", "Powder feed rate (0.0397) ↓"],
        "Aspect ratio, AR": ["Powder feed rate (0.2101) ↓", "Scan speed (0.1651) ↑", "Hot-wire current (0.1251) ↓"]}
for r in T.rows[1:]:
    items = rows[r.cells[0].text.strip()]
    cp = r.cells[1].paragraphs[0]._p
    runs = cp.findall(qn("w:r"))
    proto = copy.deepcopy(runs[0])
    for x in runs:
        cp.remove(x)
    for k, it in enumerate(items):
        rr = copy.deepcopy(proto)
        for c in list(rr):
            if c.tag != qn("w:rPr"):
                rr.remove(c)
        if k:
            rr.append(rr.makeelement(qn("w:br"), {}))
        t = rr.makeelement(qn("w:t"), {})
        t.text = it
        rr.append(t)
        cp.append(rr)
    if r.cells[0].text.strip() == "Aspect ratio, AR":
        for t in r.cells[2].paragraphs[0]._p.iter(qn("w:t")):
            t.text = "Bead height through material addition and transfer stability, and bead width through Z-height"
            break

# ------------------------------------------------------------------ figures 6-8
def png_size(path):
    with open(path, "rb") as f:
        b = f.read(32)
    return struct.unpack(">II", b[16:24])


for i, path in ((108, f6), (116, f7), (120, f8)):
    pass
for tag, path in (("Figure 6: Mean", f6), ("Figure 7: Mean", f7), ("Figure 8: SHAP", f8)):
    cap = find(tag)
    fig_p = cap._p.getprevious()
    dr = next(fig_p.iter(qn("w:drawing")))
    rid = dr.find(".//" + A + "blip").get(qn("r:embed"))
    part = d.part.related_parts[rid]
    part._blob = open(path, "rb").read()
    wpx, hpx = png_size(path)
    maxw, maxh = 5943600, 6677025
    cx = maxw
    cy = int(cx * hpx / wpx)
    if cy > maxh:
        cy, cx = maxh, int(maxh * wpx / hpx)
    ext = dr.find(".//" + qn("wp:extent"))
    ext.set("cx", str(cx)); ext.set("cy", str(cy))
    a = dr.find(".//" + A + "ext")
    a.set("cx", str(cx)); a.set("cy", str(cy))
d.save(dst)
print("saved", dst)
