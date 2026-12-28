#!/usr/bin/env python3
"""Supplemental figures S1-S6 (tables S1-S2: analysis/supplement_tables.py).

    python scripts/make_supplement.py [--dpi 300]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wplded_bo.config import REPO_ROOT                        # noqa: E402
from wplded_bo.data import load_campaign                      # noqa: E402
from wplded_bo.figures import fig05_pca, shap_figs as sf      # noqa: E402
from wplded_bo.figures.style import save                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "supplemental" / "figures")
    a = ap.parse_args()
    c = load_campaign()
    print("S1: PC1 vs PC2"); save(fig05_pca.make(c, 0, 1), a.out / "figS1_pc1_pc2.png", a.dpi)
    print("S2: PC1 vs PC3"); save(fig05_pca.make(c, 0, 2), a.out / "figS2_pc1_pc3.png", a.dpi)
    sv, X, L = sf.compute_shap(led=True)
    print("S3-S5: LED variants")
    save(sf.fig_led_whd(sv, L), a.out / "figS3_shap_led_whd.png", a.dpi)
    save(sf.fig_led_dr_ar(sv, L), a.out / "figS4_shap_led_dr_ar.png", a.dpi)
    save(sf.fig_led_beeswarm(sv, X, L), a.out / "figS5_shap_led_beeswarm.png", a.dpi)
    sv, X, L = sf.compute_shap()
    print("S6: beeswarm w, h, d"); save(sf.fig_beeswarm_whd(sv, X, L), a.out / "figS6_shap_beeswarm_whd.png", a.dpi)


if __name__ == "__main__":
    main()
