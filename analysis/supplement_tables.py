#!/usr/bin/env python3
"""Supplemental Tables S1 and S2 (tuned GP settings; BO-relevant cross-validated accuracy with bootstrap CIs).

Out-of-fold predictions come from repeated 10-fold cross-validation (3 repeats) of the tuned GPs on the 180 measured beads.
Each metric is computed on the same bootstrap resample of beads for every repeat, averaged over repeats, and the 95 % CI is
the 2.5/97.5 percentiles over bootstrap draws. R2 is intentionally not reported.

    python analysis/supplement_tables.py           # writes supplemental/tables/*.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gp_process_maps as m   # noqa: E402

OUT = HERE.parent / "supplemental" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT, REPEATS, FOLDS, BATCH = 2000, 3, 10, 30


def main():
    D = m.load_data()
    cfg = json.load(open(HERE / "best_gp_configs.json"))
    Y = D["Y"]
    w, h, d = (Y[k] for k in m.TARGETS)
    n = len(w)
    # ---------------- Table S1: settings
    rows = []
    t4 = pd.read_csv(HERE.parent / "figures" / "process_maps" / "tables" / "table4_fitted_lengthscales.csv").set_index("target")
    for k in m.TARGETS:
        c = cfg[k]
        a, b = c["ls"]; oa, ob = c["os"]
        rows.append({"Output": {"w": "Bead width w", "h": "Bead height h", "d": "Penetration depth d"}[k],
                     "Kernel": "Matérn" if c["kernel"] == "matern" else "RBF", "Smoothness ν": c["nu"],
                     "Length-scale prior": f"Gamma({a:g}, {b:g}) (mean {a / b:.2f})",
                     "Output-scale prior": f"Gamma({oa:g}, {ob:g}) (mean {oa / ob:.1f})",
                     "Fitted output scale": t4.loc[k, "outputscale"], "Fitted noise variance": t4.loc[k, "noise"]})
    pd.DataFrame(rows).to_csv(OUT / "tableS1_gp_settings.csv", index=False)
    ls_cols = [c for c in t4.columns if c not in ("noise", "outputscale")]
    t4.loc[list(m.TARGETS), ls_cols].to_csv(OUT / "tableS1b_fitted_lengthscales.csv")

    # ---------------- Table S2: out-of-fold predictions
    P = {k: [] for k in m.TARGETS}
    for rep in range(REPEATS):
        for k in m.TARGETS:
            P[k].append(m.cv_predict(D["Xs"], Y[k], cfg[k], FOLDS, seed=rep))
    lab = m.feasible(w, h, d)
    pf = [m.mc_pfeas({k: P[k][r][0] for k in m.TARGETS}, {k: P[k][r][1] for k in m.TARGETS}, seed=r) for r in range(REPEATS)]
    mu = [{k: P[k][r][0] for k in m.TARGETS} for r in range(REPEATS)]
    sd = [{k: P[k][r][1] for k in m.TARGETS} for r in range(REPEATS)]

    def reg(y, p, s, idx):
        yy, pp = y[idx], p[idx]
        out = dict(Spearman=stats.spearmanr(yy, pp)[0], Kendall=stats.kendalltau(yy, pp)[0],
                   RMSE=np.sqrt(np.mean((yy - pp) ** 2)), MAE=np.mean(np.abs(yy - pp)))
        if s is not None:
            ss, r = s[idx], yy - pp
            out["NLPD"] = np.mean(0.5 * np.log(2 * np.pi * ss ** 2) + 0.5 * (r / ss) ** 2)
            out["Cov95"] = np.mean(np.abs(r) <= 1.96 * ss)
        return out

    def metrics(idx):
        res = {}
        for r in range(REPEATS):
            for k, y in (("w", w), ("h", h), ("d", d)):
                res.setdefault(k, []).append(reg(y, mu[r][k], sd[r][k], idx))
            arp, drp = mu[r]["w"] / mu[r]["h"], mu[r]["d"] / (mu[r]["d"] + mu[r]["h"])
            res.setdefault("AR", []).append(reg(w / h, arp, None, idx))
            res.setdefault("DR", []).append(reg(d / (d + h), drp, None, idx))
            l, p = lab[idx], pf[r][idx]
            top = np.argsort(-p)[:BATCH]
            res.setdefault("Feasibility", []).append(dict(
                AUC=roc_auc_score(l, p) if 0 < l.sum() < len(l) else np.nan, AP=average_precision_score(l, p),
                Brier=brier_score_loss(l, p), **{f"Precision@{BATCH}": l[top].mean()}))
        return {k: {q: np.nanmean([x[q] for x in v]) for q in v[0]} for k, v in res.items()}

    point = metrics(np.arange(n))
    rng = np.random.default_rng(0)
    boots = [metrics(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    rows = []
    names = {"w": "w (µm)", "h": "h (µm)", "d": "d (µm)", "AR": "AR = w/h", "DR": "DR = d/(d+h)", "Feasibility": "P(feasible)"}
    for k in ("w", "h", "d", "AR", "DR", "Feasibility"):
        for q, v in point[k].items():
            b = np.array([x[k][q] for x in boots])
            lo, hi = np.nanpercentile(b, [2.5, 97.5])
            rows.append(dict(Quantity=names[k], Metric=q, Estimate=v, CI_low=lo, CI_high=hi))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "tableS2_bo_metrics.csv", index=False)
    pd.DataFrame([dict(n_beads=n, n_feasible=int(lab.sum()), base_rate=lab.mean(), repeats=REPEATS, folds=FOLDS, bootstrap=N_BOOT)]
                 ).to_csv(OUT / "tableS2_info.csv", index=False)
    print(t.to_string())


if __name__ == "__main__":
    main()
