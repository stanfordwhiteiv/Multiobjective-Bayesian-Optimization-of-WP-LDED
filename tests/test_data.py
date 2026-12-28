"""Sanity checks on the released data. Run with:  python -m pytest tests   (or  python tests/test_data.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd                                       # noqa: E402
from wplded_bo.config import DATA_DIR                     # noqa: E402
from wplded_bo.data import load_campaign                  # noqa: E402


def test_counts_and_feasible_numbers_in_manuscript():
    c = load_campaign(verbose=False)
    assert len(c.doe_all) == 230 and len(c.doe_180) == 180
    assert len(c.bo_init) == 30 and [len(d) for d in c.iters] == [30] * 5
    assert [int(b.feasible.sum()) for b in c.doe_batches] == [3, 3, 4, 4, 6, 4]
    assert c.doe_batches[0][["w", "h", "d"]].round(3).values.tolist() == c.bo_init[["w", "h", "d"]].round(3).values.tolist()
    assert [int(d.feasible.sum()) for d in [c.bo_init] + c.iters] == [3, 4, 14, 10, 9, 13]
    assert int(c.doe_180.feasible.sum()) == 24
    assert int(c.bo_all.feasible.sum()) == 53


def test_ar_dr_columns_consistent_with_w_h_d():
    c = load_campaign(verbose=False)
    for df in [c.doe_180, c.bo_init] + c.iters:
        assert ((df.w / df.h - df.AR).abs() < 1e-6).all()
        assert ((df.d / (df.d + df.h) - df.DR).abs() < 1e-6).all()


def test_micrograph_index():
    idx = pd.read_csv(DATA_DIR / "micrograph_index.csv")
    assert len(idx) == 150 and idx.has_image.all()
    for f in idx[idx.included].file:
        assert (DATA_DIR / "micrographs" / f).exists(), f


if __name__ == "__main__":
    test_counts_and_feasible_numbers_in_manuscript(); test_ar_dr_columns_consistent_with_w_h_d(); test_micrograph_index()
    print("all data checks passed")
