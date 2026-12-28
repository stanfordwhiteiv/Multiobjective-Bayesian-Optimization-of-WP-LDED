"""Exact (interventional) Shapley values of the GP surrogates.

With eight input parameters there are only 2^8 = 256 feature coalitions, so Shapley values can be computed exactly
instead of being estimated: for explained point x and background point b, the coalition S takes the values of x for the
features in S and of b for all others; v_x(S) is the mean model output over all background points. The model outputs
explained are the GP posterior means of w, h and d, and the derived DR = d/(d+h) and AR = w/h evaluated from those means.
The explained set and the background are the 180 beads the GPs were trained on (the accumulated BO dataset).
"""
import itertools
from math import factorial

import numpy as np

from .config import FEATURE_COLS


def _coalition_values(D, gps, feats_idx, chunk_rows=40000):
    """v[s, i, target] for every coalition s (bitmask over the features), explained point i; targets = w,h,d,DR,AR."""
    m = __import__("wplded_bo.gp", fromlist=["gpm"]).gpm()
    X = D["Xo"]
    n, p = X.shape
    sc = D["sc"]
    out = np.zeros((2 ** p, n, 5))
    bidx = np.tile(np.arange(n), n)             # background index for each (i, j) pair
    iidx = np.repeat(np.arange(n), n)           # explained index
    for s in range(2 ** p):
        mask = np.array([(s >> k) & 1 for k in range(p)], bool)
        Z = np.where(mask[None, :], X[iidx], X[bidx])
        Zs = sc.transform(Z)
        pred = {k: m.predict(gps[k], Zs, noise=False, chunk=chunk_rows)[0] for k in "whd"}
        w, h, d = pred["w"], np.maximum(pred["h"], 1.0), pred["d"]
        vals = np.stack([pred["w"], pred["h"], pred["d"], d / (d + h), w / h], axis=1)
        out[s] = vals.reshape(n, n, 5).mean(axis=1)
    return out


def shapley_from_coalitions(v, p):
    phi = np.zeros((v.shape[1], p, v.shape[2]))
    for k in range(p):
        for s in range(2 ** p):
            if (s >> k) & 1:
                continue
            size = bin(s).count("1")
            wgt = factorial(size) * factorial(p - size - 1) / factorial(p)
            phi[:, k, :] += wgt * (v[s | (1 << k)] - v[s])
    return phi


def gp_shap(D, gps, feature_idx=None):
    """Returns ({'w','h','d','DR','AR': (n, p) SHAP array}, X, check) where check is the largest additivity error."""
    p = D["Xo"].shape[1] if feature_idx is None else len(feature_idx)
    v = _coalition_values(D, gps, feature_idx)
    phi = shapley_from_coalitions(v, p)
    full, empty = v[2 ** p - 1], v[0]
    err = np.abs(phi.sum(axis=1) + empty - full).max()
    names = ["w", "h", "d", "DR", "AR"]
    return {k: phi[:, :, j] for j, k in enumerate(names)}, D["Xo"], float(err)
