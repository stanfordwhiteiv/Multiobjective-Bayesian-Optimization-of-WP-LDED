"""Tuned GP surrogates (w, h, d) fitted on the 180 measured BO-campaign beads.

The GP machinery lives in analysis/gp_process_maps.py (BoTorch SingleTaskGP, ARD Matern kernels with Gamma priors,
standardised inputs and outcomes); this module only loads it and applies the tuned settings in
analysis/best_gp_configs.json. Requires torch + botorch.
"""
import importlib.util
import json
from functools import lru_cache

from .config import REPO_ROOT

ANALYSIS = REPO_ROOT / "analysis"


@lru_cache(maxsize=1)
def gpm():
    spec = importlib.util.spec_from_file_location("gp_process_maps", ANALYSIS / "gp_process_maps.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tuned_configs():
    m = gpm()
    best = json.load(open(ANALYSIS / "best_gp_configs.json"))
    return {k: {**v, **({"ls": tuple(v["ls"]), "os": tuple(v["os"])} if v.get("ls") else {})} for k, v in best.items()}


def fit_tuned_gps(led=False):
    """Returns (D, gps): D = training data dict (see gp_process_maps.load_data), gps = {'w','h','d': fitted GP}.
    With led=True the inputs are LED = P/v, wire feed, powder gas, powder feed, Z-height, hot-wire current and Ar fraction."""
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    m = gpm()
    D = m.load_data()
    if led:
        X = D["Xo"]
        Xl = np.column_stack([60.0 * X[:, 0] / X[:, 1], X[:, 2:]])   # LED = 60 P / v  (W, mm/min -> J/mm)
        sc = StandardScaler().fit(Xl)
        D = {**D, "Xo": Xl, "Xs": sc.transform(Xl), "sc": sc,
             "names": ["LED"] + D["names"][2:]}
    cfg = tuned_configs()
    return D, {k: m.make_gp(D["Xs"], D["Y"][k], cfg[k]) for k in m.TARGETS}
