"""
Reproducible pipeline for the GP-based process maps (P(feasible)) of the BO campaign.

Stages (run with Python 3.12, which has botorch/gpytorch + CUDA torch):
  python procmap_pipeline.py --stage hpo    # tune GP hyper-parameters by repeated K-fold CV, write metric tables
  python procmap_pipeline.py --stage figs   # refit tuned GPs on all data and draw the process maps
  python procmap_pipeline.py --stage all

Outputs go to  figures/process_maps/  (tables in  .../tables/ , figures PNG+PDF).

Feasibility (manuscript definition):  AR = w/h < 3   and   0.20 <= DR = d/(d+h) <= 0.30.
"""
import os, sys, json, time, argparse, itertools, warnings
import numpy as np, pandas as pd, torch
from scipy import stats
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
from gpytorch.priors import GammaPrior

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "figures", "process_maps")
TAB = os.path.join(OUT, "tables")
BEST_JSON = os.path.join(HERE, "best_gp_configs.json")      # tuned GP settings (re-written by --stage hpo)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = torch.double
if DEV.type == "cuda":                                   # never let this script take more than ~20 GB of the 24 GB card
    torch.cuda.set_per_process_memory_fraction(0.85)

AR_MAX, DR_LO, DR_HI, DR_TARGET = 3.0, 0.20, 0.30, 0.25
TARGETS = ("w", "h", "d")

# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def load_data():
    """Training data: the 180 measured beads (30 initial + BO iterations 1-5), read from data/*.csv."""
    from sklearn.preprocessing import StandardScaler
    names = ["Power", "Speed", "WireFeed(%)", "PowderGas(L/min)", "PowderFeed(RPM)", "Zheight(mm)", "Amp(A)", "ArGas(%)"]
    frames = [pd.read_csv(os.path.join(DATA, "bo_initial_30.csv"))]
    frames += [pd.read_csv(os.path.join(DATA, "bo_iterations", f"iteration_{i:02d}_measured.csv")) for i in range(1, 6)]
    it = np.concatenate([np.full(len(f), i) for i, f in enumerate(frames)])
    df = pd.concat(frames, ignore_index=True)
    Xo = df[names].values.astype(float)
    sc = StandardScaler().fit(Xo)
    Y = {k: df[k].values.astype(float) for k in TARGETS}
    cfg = json.load(open(os.path.join(HERE, "campaign_gp_configs.json")))
    return dict(sc=sc, names=names, Xs=sc.transform(Xo), Xo=Xo, Y=Y, it=it, orig_cfg=cfg)

def feasible(w, h, d):
    ar, dr = w / h, d / (d + h)
    return (ar < AR_MAX) & (dr >= DR_LO) & (dr <= DR_HI)

# --------------------------------------------------------------------------------------
# GP construction
# --------------------------------------------------------------------------------------
def make_gp(Xs, y, cfg):
    """cfg: dict(kernel='matern'|'rbf'|'default', nu, ls=(a,b)|None, os=(a,b)|None)"""
    X = torch.as_tensor(Xs, dtype=DT, device=DEV)
    Y = torch.as_tensor(y, dtype=DT, device=DEV).reshape(-1, 1)
    m = SingleTaskGP(X, Y, outcome_transform=Standardize(m=1))
    if cfg["kernel"] != "default":
        ls = GammaPrior(*cfg["ls"]) if cfg.get("ls") else None
        if cfg["kernel"] == "matern":
            base = MaternKernel(nu=cfg["nu"], ard_num_dims=X.shape[-1], lengthscale_prior=ls)
        else:
            base = RBFKernel(ard_num_dims=X.shape[-1], lengthscale_prior=ls)
        osp = GammaPrior(*cfg["os"]) if cfg.get("os") else None
        m.covar_module = ScaleKernel(base, outputscale_prior=osp)
        m = m.to(X)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(m.likelihood, m))
    return m.eval()

def predict(model, Xs, noise=False, chunk=4096):
    """Marginal predictive mean/std in original units (batched q=1 so memory stays O(chunk))."""
    mu, sd = [], []
    with torch.no_grad():
        for i in range(0, len(Xs), chunk):
            X = torch.as_tensor(Xs[i:i + chunk], dtype=DT, device=DEV).unsqueeze(1)
            p = model.posterior(X, observation_noise=noise)
            mu.append(p.mean.reshape(-1).cpu()); sd.append(p.variance.clamp_min(1e-18).sqrt().reshape(-1).cpu())
    return torch.cat(mu).numpy(), torch.cat(sd).numpy()

def cfg_name(c):
    if c["kernel"] == "default": return "BoTorch default"
    k = f"Matern-{c['nu']}" if c["kernel"] == "matern" else "RBF"
    return f"{k} | LS~Gamma{tuple(c['ls'])} | OS~Gamma{tuple(c['os'])}"

def candidate_configs():
    cfgs = [dict(kernel="default")]
    for kernel, nu in (("matern", 0.5), ("matern", 1.5), ("matern", 2.5), ("rbf", None)):
        for ls in ((3.0, 6.0), (2.0, 4.0), (3.0, 2.0), (2.0, 0.5)):      # prior means 0.5, 0.5, 1.5, 4 (standardised inputs)
            for os_ in ((2.0, 0.15), (2.0, 1.0)):                        # prior means 13.3, 2
                cfgs.append(dict(kernel=kernel, nu=nu, ls=ls, os=os_))
    return cfgs

# --------------------------------------------------------------------------------------
# cross-validation
# --------------------------------------------------------------------------------------
def cv_predict(Xs, y, cfg, n_splits, seed):
    mu, sd = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(Xs):
        try:
            m = make_gp(Xs[tr], y[tr], cfg)
            mu[te], sd[te] = predict(m, Xs[te], noise=True)
        except Exception as e:
            print("   fit failed:", e)
    return mu, sd

def reg_metrics(y, mu, sd):
    ok = np.isfinite(mu)
    y, mu, sd = y[ok], mu[ok], sd[ok]
    r = y - mu
    return dict(
        R2=1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        RMSE=np.sqrt((r ** 2).mean()), MAE=np.abs(r).mean(),
        Spearman=stats.spearmanr(y, mu)[0], Kendall=stats.kendalltau(y, mu)[0], Pearson=stats.pearsonr(y, mu)[0],
        NLPD=np.mean(0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * (r / sd) ** 2),
        Cov95=np.mean(np.abs(r) <= 1.96 * sd), MSLL_z=np.mean((r / sd) ** 2))

def mc_pfeas(mu, sd, ns=4000, seed=0, chunk=2000):
    """P(feasible) from independent Gaussian marginals of w,h,d. mu/sd: dict of arrays (n,). Runs on GPU in chunks."""
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    n = len(mu["w"]); out = np.empty(n)
    for i in range(0, n, chunk):
        S = {k: torch.as_tensor(mu[k][i:i + chunk], dtype=DT, device=DEV)[None] +
                torch.as_tensor(sd[k][i:i + chunk], dtype=DT, device=DEV)[None] *
                torch.randn((ns, min(chunk, n - i)), dtype=DT, device=DEV, generator=g) for k in TARGETS}
        ar = S["w"] / S["h"]; dr = S["d"] / (S["d"] + S["h"])
        out[i:i + chunk] = ((ar < AR_MAX) & (dr >= DR_LO) & (dr <= DR_HI)).double().mean(0).cpu().numpy()
    return out

# --------------------------------------------------------------------------------------
# stage 1: hyper-parameter tuning + metrics
# --------------------------------------------------------------------------------------
def stage_hpo(D, topk=4, screen_splits=5, final_splits=10, final_repeats=3):
    os.makedirs(TAB, exist_ok=True)
    cfgs = candidate_configs(); Xs = D["Xs"]
    t0 = time.time()
    # ---- screening: 5-fold x 1 repeat on all candidates
    rows = []
    for tgt in TARGETS:
        for ci, c in enumerate(cfgs):
            mu, sd = cv_predict(Xs, D["Y"][tgt], c, screen_splits, seed=0)
            rows.append(dict(target=tgt, cfg_id=ci, config=cfg_name(c), **reg_metrics(D["Y"][tgt], mu, sd)))
        print(f"[hpo] screened {tgt}  ({time.time() - t0:.0f}s, GPU peak {torch.cuda.max_memory_allocated() / 2**30 if DEV.type == 'cuda' else 0:.2f} GiB)", flush=True)
    scr = pd.DataFrame(rows); scr.to_csv(os.path.join(TAB, "hpo_screening_5fold.csv"), index=False)

    # ---- refinement: 10-fold x 3 repeats on top-k (by RMSE) + the configuration used during the campaign
    orig = {t: D["orig_cfg"][t] for t in TARGETS}
    cand_orig = {t: dict(kernel=o["kernel_type"], nu=o.get("nu"), ls=tuple(o["lengthscale_prior"]), os=tuple(o["outputscale_prior"])) for t, o in orig.items()}
    refine, best = [], {}
    oof = {}
    for tgt in TARGETS:
        top = scr[scr.target == tgt].sort_values("RMSE").head(topk).cfg_id.tolist()
        cand = {("tuned-candidate", ci): cfgs[ci] for ci in top}
        o = orig[tgt]; cand[("campaign", -1)] = dict(kernel=o["kernel_type"], nu=o.get("nu"), ls=tuple(o["lengthscale_prior"]), os=tuple(o["outputscale_prior"]))
        for (tag, ci), c in cand.items():
            ms, preds = [], []
            for rep in range(final_repeats):
                mu, sd = cv_predict(Xs, D["Y"][tgt], c, final_splits, seed=100 + rep)
                ms.append(reg_metrics(D["Y"][tgt], mu, sd)); preds.append((mu, sd))
            avg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
            sdv = {k + "_sd": float(np.std([m[k] for m in ms])) for k in ("RMSE", "Spearman", "R2")}
            refine.append(dict(target=tgt, tag=tag, config=cfg_name(c), cfg=json.dumps(c), **avg, **sdv))
            oof[(tgt, tag, json.dumps(c, default=list, sort_keys=True))] = preds
        sub = [r for r in refine if r["target"] == tgt and r["tag"] == "tuned-candidate"]
        b = min(sub, key=lambda r: r["RMSE"]); best[tgt] = json.loads(b["cfg"])
        print(f"[hpo] {tgt}: best = {b['config']}   RMSE={b['RMSE']:.4g}  rho={b['Spearman']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    ref = pd.DataFrame(refine); ref.to_csv(os.path.join(TAB, "hpo_refinement_10fold_x3.csv"), index=False)
    json.dump(best, open(BEST_JSON, "w"), indent=2, default=lambda o: list(o))

    # ---- Table 1: tuned vs campaign GP accuracy (10-fold x 3 repeats)
    keep = ["target", "tag", "config", "R2", "RMSE", "MAE", "Spearman", "Kendall", "NLPD", "Cov95"]
    chosen = []
    for tgt in TARGETS:
        r = [x for x in refine if x["target"] == tgt and x["tag"] == "tuned-candidate" and json.loads(x["cfg"]) == best[tgt]][0]
        chosen.append({**r, "tag": "tuned"})
        chosen.append([x for x in refine if x["target"] == tgt and x["tag"] == "campaign"][0])
    t1 = pd.DataFrame(chosen)[keep]; t1.to_csv(os.path.join(TAB, "table1_gp_cv_accuracy.csv"), index=False)

    # ---- Table 2: derived quantities (AR, DR) and feasibility classification from out-of-fold predictions of the tuned GPs
    t2 = []
    for label, tag in (("tuned", "tuned-candidate"), ("campaign", "campaign")):
        for rep in range(final_repeats):
            P = {}
            for tgt in TARGETS:
                cc = best[tgt] if tag == "tuned-candidate" else cand_orig[tgt]
                key = (tgt, tag, json.dumps(cc, default=list, sort_keys=True))
                P[tgt] = oof[key][rep]
            mu = {k: P[k][0] for k in TARGETS}; sd = {k: P[k][1] for k in TARGETS}
            w, h, d = (D["Y"][k] for k in TARGETS)
            ar_t, dr_t = w / h, d / (d + h); ar_p, dr_p = mu["w"] / mu["h"], mu["d"] / (mu["d"] + mu["h"])
            pf = mc_pfeas(mu, sd, seed=rep); lab = feasible(w, h, d)
            row = dict(GP=label, repeat=rep,
                       AR_Spearman=stats.spearmanr(ar_t, ar_p)[0], AR_R2=1 - ((ar_t - ar_p) ** 2).sum() / ((ar_t - ar_t.mean()) ** 2).sum(), AR_RMSE=np.sqrt(np.mean((ar_t - ar_p) ** 2)),
                       DR_Spearman=stats.spearmanr(dr_t, dr_p)[0], DR_R2=1 - ((dr_t - dr_p) ** 2).sum() / ((dr_t - dr_t.mean()) ** 2).sum(), DR_RMSE=np.sqrt(np.mean((dr_t - dr_p) ** 2)),
                       Feas_AUC=roc_auc_score(lab, pf), Feas_Brier=brier_score_loss(lab, pf),
                       Feas_LogLoss=log_loss(lab, np.clip(pf, 1e-4, 1 - 1e-4)), Feas_Acc_at_0p5=np.mean((pf >= .5) == lab),
                       Feas_Spearman_Pf_vs_label=stats.spearmanr(pf, lab)[0])
            t2.append(row)
    t2 = pd.DataFrame(t2); t2.to_csv(os.path.join(TAB, "table2_derived_and_feasibility_cv_by_repeat.csv"), index=False)
    t2m = t2.drop(columns="repeat").groupby("GP").agg(["mean", "std"]); t2m.columns = ["_".join(c) for c in t2m.columns]
    t2m.to_csv(os.path.join(TAB, "table2_derived_and_feasibility_cv.csv"))

    # ---- Table 3: BO campaign statistics per batch
    w, h, d = (D["Y"][k] for k in TARGETS); f = feasible(w, h, d); dr = d / (d + h); ar = w / h
    t3, cf, cn = [], 0, 0
    for i in sorted(set(D["it"])):
        m = D["it"] == i; cf += f[m].sum(); cn += m.sum()
        seen = D["it"] <= i
        best_dev = np.abs(dr[seen & f] - DR_TARGET).min() if (seen & f).any() else np.nan
        t3.append(dict(batch=("DoE (initial)" if i == 0 else f"BO {i}"), n_new=int(m.sum()), n_feasible=int(f[m].sum()), hit_rate=f[m].mean(),
                       cum_n=int(cn), cum_feasible=int(cf), cum_hit_rate=cf / cn,
                       best_abs_DR_minus_0p25_so_far=best_dev, median_AR_batch=np.median(ar[m]), median_DR_batch=np.median(dr[m]),
                       frac_AR_ok=np.mean(ar[m] < AR_MAX), frac_DR_ok=np.mean((dr[m] >= DR_LO) & (dr[m] <= DR_HI))))
    pd.DataFrame(t3).to_csv(os.path.join(TAB, "table3_bo_campaign.csv"), index=False)

    # ---- Table 4: fitted ARD length-scales (standardised inputs) of the final tuned GPs
    t4 = []
    for tgt in TARGETS:
        m = make_gp(Xs, D["Y"][tgt], best[tgt])
        ls = m.covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel() if best[tgt]["kernel"] != "default" else m.covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel()
        t4.append(dict(target=tgt, **{n: float(v) for n, v in zip(D["names"], ls)},
                       noise=float(m.likelihood.noise.detach().cpu()), outputscale=float(m.covar_module.outputscale.detach().cpu())))
    pd.DataFrame(t4).to_csv(os.path.join(TAB, "table4_fitted_lengthscales.csv"), index=False)
    write_markdown()
    print(f"[hpo] done in {time.time() - t0:.0f}s")

def md(df, index=False):
    if index: df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows(): lines.append("| " + " | ".join(str(v).replace("|", ";") for v in r.values) + " |")
    return "\n".join(lines)

def write_markdown():
    t1 = pd.read_csv(os.path.join(TAB, "table1_gp_cv_accuracy.csv"))
    t2 = pd.read_csv(os.path.join(TAB, "table2_derived_and_feasibility_cv.csv"))
    t3 = pd.read_csv(os.path.join(TAB, "table3_bo_campaign.csv")); t4 = pd.read_csv(os.path.join(TAB, "table4_fitted_lengthscales.csv"))
    with open(os.path.join(TAB, "gp_metrics.md"), "w", encoding="utf-8") as fh:
        fh.write("# GP / BO metrics\n\nAll accuracy numbers are out-of-fold (10-fold CV, 3 repeats) on the 180 measured beads.\n\n")
        fh.write("## Table 1. Single-output GP accuracy (w, h, d)\n\n" + md(t1.round(4)) + "\n\n")
        fh.write("## Table 2. Derived quantities and feasibility classification (mean/sd over 3 CV repeats)\n\n" + md(t2.round(4).set_index(t2.columns[0]).T, index=True) + "\n\n")
        fh.write("## Table 3. BO campaign by batch\n\n" + md(t3.round(4)) + "\n\n")
        fh.write("## Table 4. Fitted ARD length-scales (standardised inputs; small = influential)\n\n" + md(t4.round(4)) + "\n")

# --------------------------------------------------------------------------------------
# stage 2: figures
# --------------------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.legend_handler import HandlerPatch
import contourpy
from scipy.interpolate import RegularGridInterpolator

VAR = {"power": ("Power", "Laser Power", "W"), "speed": ("Speed", "Scan Speed", "mm/min"), "hotwire": ("Amp(A)", "Hot-wire Current", "A"),
       "powderfeed": ("PowderFeed(RPM)", "Powder Feed Rate", "RPM"), "zheight": ("Zheight(mm)", "Z-height", "mm")}
FIXED_LABEL = {"Power": ("Laser power", "{:.0f} W"), "Speed": ("Scan speed", "{:.0f} mm/min"), "WireFeed(%)": ("Wire feed", "{:.1f} %"),
               "PowderGas(L/min)": ("Powder gas", "{:.1f} L/min"), "PowderFeed(RPM)": ("Powder feed", "{:.2f} RPM"),
               "Zheight(mm)": ("Z-height", "{:.2f} mm"), "Amp(A)": ("Hot-wire current", "{:.1f} A"), "ArGas(%)": ("Ar fraction", "{:.0f} %")}
PAIRS = ["power_vs_hotwire", "power_vs_speed", "power_vs_powderfeed", "power_vs_zheight",
         "speed_vs_hotwire", "powderfeed_vs_speed", "powderfeed_vs_hotwire", "zheight_vs_powderfeed"]   # y_vs_x, as before
BCOL = "#D9480F"      # one accent for all borders: complements the blue map and echoes the bead markers; constraints differ by line style
BORDER = {
    "AR3":  dict(color=BCOL, ls="-",              lab="AR = 3"),
    "DR30": dict(color=BCOL, ls=(0, (5.5, 2.4)),  lab="DR = 0.30"),
    "DR20": dict(color=BCOL, ls=(0, (1.0, 2.0)),  lab="DR = 0.20"),
}
NAVY, ORANGE = "#0B2A5B", "#FFA800"

def fixed_reference(D):
    f = feasible(D["Y"]["w"], D["Y"]["h"], D["Y"]["d"])
    # Round-number WP-LDED default chosen by searching round-valued settings (inside the campaign's feasible-bead
    # percentile range) for the best overlap of nearby feasible beads with the high-P(feasible) region across all 8 slices.
    # Z-height is held at the nominal machine standoff of 5.85 mm (32 of the 180 beads were printed at exactly this value).
    DEFAULT = {"Power": 850, "Speed": 475, "WireFeed(%)": 90, "PowderGas(L/min)": 2.5, "PowderFeed(RPM)": 2.5,
               "Zheight(mm)": 5.85, "Amp(A)": 25, "ArGas(%)": 98}
    return np.array([DEFAULT[n] for n in D["names"]], float), f

def slice_points(D, ref, xi, yi, n):
    xr = (D["Xo"][:, xi].min(), D["Xo"][:, xi].max()); yr = (D["Xo"][:, yi].min(), D["Xo"][:, yi].max())
    u = np.linspace(0, 1, n); UU, VV = np.meshgrid(u, u)
    P = np.tile(ref, (UU.size, 1)); P[:, xi] = xr[0] + UU.ravel() * (xr[1] - xr[0]); P[:, yi] = yr[0] + VV.ravel() * (yr[1] - yr[0])
    return u, xr, yr, P

def post_on_slice(D, gps, P):
    Xs = D["sc"].transform(P); mu, sd = {}, {}
    for k in TARGETS: mu[k], sd[k] = predict(gps[k], Xs, noise=False)
    return mu, sd

def runs(mask):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]: j += 1
            out.append((i, j)); i = j + 1
        else: i += 1
    return out

def border_sections(u, AR, DR):
    fa = RegularGridInterpolator((u, u), AR); fd = RegularGridInterpolator((u, u), DR); secs = []
    for key, F, lvl in (("AR3", AR, AR_MAX), ("DR30", DR, DR_HI), ("DR20", DR, DR_LO)):
        for line in contourpy.contour_generator(u, u, F).lines(lvl):
            vv = line[:, ::-1]; a, d = fa(vv), fd(vv)
            if key == "AR3":    ok = (d >= DR_LO - 2e-3) & (d <= DR_HI + 2e-3)
            elif key == "DR30": ok = (a <= AR_MAX + 0.01) & (d >= DR_LO - 2e-3)
            else:               ok = (a <= AR_MAX + 0.01)
            for i, j in runs(ok):
                if j > i: secs.append((key, line[i:j + 1], F))
    return secs

class HandlerArrow(HandlerPatch):
    def create_artists(self, legend, orig, xdescent, ydescent, width, height, fontsize, trans):
        a = FancyArrowPatch((xdescent + 1, ydescent + height / 2), (xdescent + width - 1, ydescent + height / 2),
                            arrowstyle="-|>", mutation_scale=9, lw=1.3, color=orig.get_edgecolor(), transform=trans)
        return [a]

THR = 0.06       # inches: a DR border closer than this to the P = 0.50 contour is drawn once and labelled with both
INK = "#111111"; AR_COL = "#B3283A"

def resample(pts, AW, AH, step=0.02):
    Pi = pts * [AW, AH]; seg = np.hypot(*np.diff(Pi, axis=0).T); cum = np.r_[0, np.cumsum(seg)]; Lt = cum[-1]
    t = np.r_[np.arange(0, Lt, step), Lt]
    return t, np.c_[np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])]

def clean_mask(mask, t, min_run=0.30, max_gap=0.20):
    m = mask.copy()
    for i, j in runs(~m):                                    # bridge short False gaps that sit between True runs
        if i > 0 and j < len(m) - 1 and (t[j] - t[i]) < max_gap: m[i:j + 1] = True
    for i, j in runs(m):                                     # drop short True runs
        if (t[j] - t[i]) < min_run: m[i:j + 1] = False
    return m

def draw_map(D, gps, ref, feas_mask, pair, outdir, n=161, nb=241, supp=False):
    from scipy.spatial import cKDTree
    from matplotlib.colors import to_rgba
    ykey, xkey = pair.split("_vs_")
    xn, xlab, xun = VAR[xkey]; yn, ylab, yun = VAR[ykey]
    xi, yi = D["names"].index(xn), D["names"].index(yn)
    # --- P(feasible) by Monte-Carlo over the GP marginals
    u, xr, yr, Pp = slice_points(D, ref, xi, yi, n)
    mu, sd = post_on_slice(D, gps, Pp); pf = mc_pfeas(mu, sd, ns=8000).reshape(n, n)
    if not supp:
        # --- deterministic AR / DR fields from the GP posterior means
        ub, _, _, Pb = slice_points(D, ref, xi, yi, nb)
        mub, _ = post_on_slice(D, gps, Pb); hb = np.maximum(mub["h"], 1.0)
        AR = (mub["w"] / hb).reshape(nb, nb); DR = (mub["d"] / (mub["d"] + hb)).reshape(nb, nb)
        secs = border_sections(ub, AR, DR)
    X_ = xr[0] + u * (xr[1] - xr[0]); Y_ = yr[0] + u * (yr[1] - yr[0])

    # --- layout (inches)
    W, H = 7.3, 6.08; L, B, AW, AH = 0.98, 1.10, 4.95, 3.85
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif"})
    fig = plt.figure(figsize=(W, H), dpi=300)
    ax = fig.add_axes([L / W, B / H, AW / W, AH / H]); cax = fig.add_axes([(L + AW + 0.17) / W, B / H, 0.19 / W, AH / H])
    cf = ax.contourf(X_, Y_, pf, levels=np.linspace(0, 1, 21), cmap="Blues", vmin=0, vmax=1, zorder=1)
    cb = fig.colorbar(cf, cax=cax, ticks=np.arange(0, 1.01, 0.25)); cb.set_label("P(feasible)", fontsize=11); cb.ax.tick_params(labelsize=9); cb.outline.set_linewidth(0.8)
    ax.set_xlim(*xr); ax.set_ylim(*yr)
    px = lambda p: np.asarray(p) * [AW, AH]                              # normalised -> inches (works on arrays)
    tx = lambda p: (xr[0] + p[0] * (xr[1] - xr[0]), yr[0] + p[1] * (yr[1] - yr[0]))
    txa = lambda q: np.c_[xr[0] + q[:, 0] * (xr[1] - xr[0]), yr[0] + q[:, 1] * (yr[1] - yr[0])]
    ax.set_xlabel(f"{xlab} ({xun})", fontsize=11.5); ax.set_ylabel(f"{ylab} ({yun})", fontsize=11.5)
    ax.tick_params(labelsize=9.5, width=0.8); [sp.set_linewidth(0.9) for sp in ax.spines.values()]
    title = ("Supplemental: " if supp else "") + f"{ylab} vs. {xlab}"
    fig.text((L + AW / 2) / W, (B + AH + 0.66) / H, title, ha="center", va="bottom", fontsize=13.5 if supp else 14, fontweight="bold")
    fixed = [j for j in range(len(D["names"])) if j not in (xi, yi)]
    items = [f"{FIXED_LABEL[D['names'][j]][0]} {FIXED_LABEL[D['names'][j]][1].format(ref[j])}" for j in fixed]
    sub = "Other parameters fixed at:\n" + ", ".join(items[:3]) + ",\n" + ", ".join(items[3:])
    fig.text((L + AW / 2) / W, (B + AH + 0.08) / H, sub, ha="center", va="bottom", fontsize=7.6, color="#333333", linespacing=1.35)
    os.makedirs(outdir, exist_ok=True)

    if supp:
        # --- every measured bead (feasible and infeasible), faded steeply with distance from the fixed slice
        sig = D["Xo"][feas_mask].std(0); others = [j for j in range(len(D["names"])) if j not in (xi, yi)]
        drms = np.sqrt(np.mean(((D["Xo"][:, others] - ref[others]) / sig[others]) ** 2, axis=1))
        wgt = np.exp(-0.5 * (drms / 0.7) ** 2); alpha = np.clip(wgt, 0.03, 1.0); size = 10 + 38 * wgt
        order = np.argsort(alpha); fe = feas_mask[order]; ii = order
        m_f, m_i = ii[fe], ii[~fe]
        ax.scatter(D["Xo"][m_i, xi], D["Xo"][m_i, yi], s=size[m_i] * 0.8, marker="X", c=[to_rgba("#222222", a_) for a_ in alpha[m_i]],
                   edgecolors=[to_rgba("white", min(1, a_)) for a_ in alpha[m_i]], linewidths=0.4, zorder=3)
        ax.scatter(D["Xo"][m_f, xi], D["Xo"][m_f, yi], s=size[m_f], facecolors=[to_rgba(ORANGE, a_) for a_ in alpha[m_f]],
                   edgecolors=[to_rgba("black", min(1, a_ + 0.05)) for a_ in alpha[m_f]], linewidths=0.8, zorder=4)
        n_init_f = int(feas_mask[D["it"] == 0].sum()); n_bo_f = int(feas_mask[D["it"] > 0].sum())
        handles = [Line2D([], [], marker="o", ls="", ms=7.5, mfc=ORANGE, mec="black", mew=0.9,
                          label=f"Feasible bead (n = {int(feas_mask.sum())}: {n_init_f} initial + {n_bo_f} BO)"),
                   Line2D([], [], marker="X", ls="", ms=7, mfc="#222222", mec="white", mew=0.4, label=f"Infeasible bead (n = {int((~feas_mask).sum())})"),
                   Line2D([], [], marker="o", ls="", ms=5, mfc=to_rgba("#888888", 0.25), mec=to_rgba("black", 0.2), mew=0.6,
                          label=r"Faded: far from the fixed slice ($d_{\mathrm{RMS,6}}$ large)")]
        leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=((L + AW / 2 + 0.15) / W, 0.012), ncol=2, fontsize=8.3, frameon=True, fancybox=False,
                         edgecolor="#999999", framealpha=1, columnspacing=1.6, handlelength=2.0, labelspacing=0.5)
        leg.get_frame().set_linewidth(0.7)
        base = os.path.join(outdir, f"supplemental_prob_only_{pair}")
        fig.savefig(base + ".png", dpi=300); fig.savefig(base + ".pdf"); plt.close(fig)
        print(f"[figs] supplemental {pair:24s} beads plotted={len(feas_mask)} (feasible {int(feas_mask.sum())})", flush=True)
        return

    bead_in = np.array([[99.0, 99.0]])                                  # no beads on the main maps (kept so the clearance code stays generic)

    # --- lines: P = 0.50 contour + constraint borders, resampled in inch space
    P50 = [resample(l, AW, AH) for l in contourpy.contour_generator(u, u, pf).lines(0.5) if len(l) > 3]
    Bl = [(key, resample(pts, AW, AH), F) for key, pts, F in secs if len(pts) > 3]
    tree_b = cKDTree(np.vstack([px(xy) for _, (t, xy), _ in Bl])) if Bl else None
    tree_p = cKDTree(np.vstack([px(xy) for t, xy in P50])) if P50 else None
    segs = []                                                            # drawable pieces: dict(kind,key,merged,t,xy,label)
    for key, (t, xy), F in Bl:
        mer = clean_mask(tree_p.query(px(xy))[0] < THR, t) if tree_p else np.zeros(len(t), bool)
        for flag in (True, False):
            for i, j in runs(mer == flag):
                if j > i: segs.append(dict(kind="border", key=key, merged=flag, t=t[i:j + 2], xy=xy[i:j + 2], label=BORDER[key]["lab"]))
    for t, xy in P50:
        near_b = clean_mask(tree_b.query(px(xy))[0] < THR, t) if tree_b else np.zeros(len(t), bool)
        for i, j in runs(~near_b):
            if j > i and (t[j] - t[i]) > 0.15: segs.append(dict(kind="P50", key="P50", merged=False, t=t[i:j + 2], xy=xy[i:j + 2], label="P = 0.50"))

    # --- label placement: inside a gap of the line, clear of other labels. A merged DR/P line gets two *separate* labels.
    placed = []                                                          # sample points (inches) of every placed label capsule
    def capsule(c, ang, half, k=9):
        a = np.radians(ang); d_ = np.array([np.cos(a), np.sin(a)]); return c[None] + np.linspace(-half, half, k)[:, None] * d_[None]
    def clearance(cap):
        dl = min([np.min(np.hypot(*(cap[:, None, :] - o[None]).transpose(2, 0, 1))) for o in placed] + [9])
        edge = min(cap[:, 0].min(), AW - cap[:, 0].max(), cap[:, 1].min(), AH - cap[:, 1].max())
        return dl, edge
    wlab = lambda lab: (0.062 * max(len(x_) for x_ in lab.split("\n")) + 0.10) / 2
    jobs = []
    for sg in segs:
        Ls = sg["t"][-1] - sg["t"][0]
        if sg["merged"]:
            if Ls >= 2 * (wlab(sg["label"]) + wlab("P = 0.50")) + 1.0: jobs.append((sg, sg["label"], 0.30)); jobs.append((sg, "P = 0.50", 0.70))
            else: jobs.append((sg, sg["label"] + "\nP = 0.50", 0.5))           # too short for two: one compact two-line tag
        else: jobs.append((sg, sg["label"], 0.5))
    prio = {"border": 0, "P50": 1}; quota = {}
    for sg, lab, pref in sorted(jobs, key=lambda j_: (prio[j_[0]["kind"]], -(j_[0]["t"][-1] - j_[0]["t"][0]))):
        qk = (sg["kind"], sg["key"], sg["merged"], lab); lim = 2 if (sg["kind"] == "border" and not sg["merged"]) else 1
        if quota.get(qk, 0) >= lim and not sg["merged"]: continue
        if sg["merged"] and any(t_[2] == lab for t_ in sg.get("texts", [])): continue
        half = wlab(lab); nl_ = lab.count("\n") + 1; Ls = sg["t"][-1] - sg["t"][0]
        if Ls < 2 * half + 0.30: continue
        best = None
        for f_ in sorted(np.linspace(0.10, 0.90, 33), key=lambda v: abs(v - pref)):
            tt = sg["t"][0] + f_ * Ls
            if tt - half < sg["t"][0] + 0.12 or tt + half > sg["t"][-1] - 0.12: continue
            c = px(np.array([np.interp(tt, sg["t"], sg["xy"][:, 0]), np.interp(tt, sg["t"], sg["xy"][:, 1])]))
            a_ = np.array([np.interp(tt - 0.1, sg["t"], sg["xy"][:, 0]), np.interp(tt - 0.1, sg["t"], sg["xy"][:, 1])]); b_ = np.array([np.interp(tt + 0.1, sg["t"], sg["xy"][:, 0]), np.interp(tt + 0.1, sg["t"], sg["xy"][:, 1])])
            v = px(b_) - px(a_); ang = np.degrees(np.arctan2(v[1], v[0])); ang = ang + 180 if ang > 90 else ang - 180 if ang < -90 else ang
            dl, edge = clearance(capsule(c, np.degrees(np.arctan2(v[1], v[0])), half))
            score = min(dl - 0.30, edge - 0.04 - 0.08 * (nl_ - 1))
            if best is None or score > best[0]: best = (score, tt, c, ang, half)
            if score >= 0: break
        if best is None or best[0] < -0.05: continue
        _, tt, c, ang, half = best
        sg.setdefault("gaps", []).append((tt - half - 0.05, tt + half + 0.05)); sg.setdefault("texts", []).append((c, ang, lab))
        placed.append(capsule(c, ang, half + 0.04)); quota[qk] = quota.get(qk, 0) + 1

    # --- short border pieces (e.g. a brief AR = 3 stretch) cannot hold an inline label: put it beside the line with a thin leader
    all_line = np.vstack([px(sg["xy"]) for sg in segs]) if segs else np.zeros((1, 2)) + 99
    leaders = []
    for sg in segs:
        if os.environ.get("PM_DEBUG") and sg["kind"] == "border": print("  short?", sg["key"], sg["merged"], round(sg["t"][-1] - sg["t"][0], 2), bool(sg.get("texts")))
        if sg["kind"] != "border" or sg["key"] != "AR3" or sg.get("texts") or (sg["t"][-1] - sg["t"][0]) < 0.2: continue
        P_ = px(sg["xy"]); mid = P_[len(P_) // 2]; hw = wlab(sg["label"]); best = None
        for r in (0.2, 0.26, 0.34, 0.44, 0.56):
            for th in np.radians(np.arange(0, 360, 15)):
                c = mid + r * np.array([np.cos(th), np.sin(th)]); cap = capsule(c, 0.0, hw + 0.02)
                dline = np.min(np.hypot(*(cap[:, None, :] - all_line[None]).transpose(2, 0, 1)))
                dl, edge = clearance(cap)
                sc = min(dline - 0.10, dl - 0.25, edge - 0.04) - 0.15 * r
                if best is None or sc > best[0]: best = (sc, c, th, r)
        if os.environ.get("PM_DEBUG"): print("  short best", best)
        if best is None or best[0] < -0.12: continue
        _, c, th, r = best
        sg.setdefault("texts", []).append((c, 0.0, sg["label"])); placed.append(capsule(c, 0.0, hw + 0.04))
        u_ = np.array([np.cos(th), np.sin(th)]); stop = c - u_ * min(hw / max(abs(u_[0]), 1e-6), 0.07 / max(abs(u_[1]), 1e-6)) * 0.9
        leaders.append((mid, stop))

    # --- draw lines (with gaps) and labels
    for a_, b_ in leaders:
        qa, qb = tx(a_ / [AW, AH]), tx(b_ / [AW, AH]); ax.plot([qa[0], qb[0]], [qa[1], qb[1]], color=INK, lw=0.8, zorder=6)
    STYLE = {"border": dict(color=INK, ls="-", lw=1.6, z=6), "P50": dict(color=NAVY, ls=(0, (4.5, 2.2)), lw=1.25, z=5)}
    for sg in segs:
        st = STYLE[sg["kind"]]; keep = np.ones(len(sg["t"]), bool)
        for g0, g1 in sg.get("gaps", []): keep &= ~((sg["t"] > g0) & (sg["t"] < g1))
        for i, j in runs(keep):
            if j > i:
                q = txa(sg["xy"][i:j + 1]); ax.plot(q[:, 0], q[:, 1], color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["z"], solid_capstyle="butt", dash_capstyle="butt")
        for c, ang, lab in sg.get("texts", []):
            ax.text(*tx(c / [AW, AH]), lab, color=INK, fontsize=7.6, fontweight="bold", rotation=ang, rotation_mode="anchor", ha="center", va="center", zorder=9, linespacing=1.15, multialignment="center")

    # --- sparse direction arrows (DR black, AR crimson), placed in open space away from lines and labels
    dvA, duA = np.gradient(AR, ub, ub); gAR = (RegularGridInterpolator((ub, ub), duA), RegularGridInterpolator((ub, ub), dvA))
    dvD, duD = np.gradient(DR, ub, ub); gDR = (RegularGridInterpolator((ub, ub), duD), RegularGridInterpolator((ub, ub), dvD))
    pf_i = RegularGridInterpolator((u, u), pf)
    line_pts = np.vstack([px(sg["xy"]) for sg in segs]) if segs else np.zeros((1, 2)) + 99
    label_pts = np.vstack(placed) if placed else np.zeros((1, 2)) + 99
    gx, gy = np.meshgrid(np.linspace(0.10, 0.90, 17), np.linspace(0.10, 0.90, 13)); cand = np.c_[gx.ravel(), gy.ravel()]
    def mind(P_, Q): return cKDTree(Q).query(P_)[0]
    def dirs(c, fu, fv):
        q = c[:, ::-1]; g = np.c_[fu(q) / AW, fv(q) / AH]; return g / (np.hypot(g[:, 0], g[:, 1])[:, None] + 1e-30)
    gD, gA = dirs(cand, *gDR), dirs(cand, *gAR)
    def clear_for(g):
        tip = cand + g * 0.34 / [AW, AH]; lab = cand + g * 0.50 / [AW, AH]
        inside = (lab[:, 0] > 0.05) & (lab[:, 0] < 0.95) & (lab[:, 1] > 0.05) & (lab[:, 1] < 0.95)
        return inside & (mind(px(tip), line_pts) > 0.22) & (mind(px(lab), label_pts) > 0.3) & (mind(px(lab), line_pts) > 0.18)
    base_ok = (mind(px(cand), line_pts) > 0.28) & (mind(px(cand), label_pts) > 0.40) & (pf_i(cand[:, ::-1]) < 0.72)
    okD, okA = base_ok & clear_for(gD), base_ok & clear_for(gA)
    ok = okD | okA
    cand = cand[ok]; chosen = []
    candD, candA = cand[okD[ok]], cand[okA[ok]]
    for kind in ("DR", "AR", "DR", "AR", "DR", "AR"):
        cand = candD if kind == "DR" else candA
        if len(cand) == 0: continue
        if chosen:
            dmin = mind(px(cand), px(np.array([c_[0] for c_ in chosen])))
            edge = np.minimum.reduce([cand[:, 0], 1 - cand[:, 0], cand[:, 1], 1 - cand[:, 1]]) * 2
            k = int(np.argmax(np.minimum(dmin, 1.3) + 0.5 * np.minimum(edge, 0.5)))
        else:
            k = int(np.argmin(np.hypot(*(cand - [0.5, 0.5]).T)))
        pt = cand[k]; chosen.append((pt, kind)); candD = candD[np.hypot(*(px(candD) - px(pt)).T) > 0.4]; candA = candA[np.hypot(*(px(candA) - px(pt)).T) > 0.4]
        fu, fv = (gDR if kind == "DR" else gAR); q = [[pt[1], pt[0]]]
        g = np.array([fu(q)[0] / AW, fv(q)[0] / AH]); g = g / (np.hypot(*g) + 1e-30)
        col = INK if kind == "DR" else AR_COL; tip = pt + g * 0.32 / [AW, AH]; lab = pt + g * 0.46 / [AW, AH]
        ax.annotate("", xy=tx(tip), xytext=tx(pt), zorder=8, arrowprops=dict(arrowstyle="-|>,head_width=0.2,head_length=0.42", color=col, lw=1.4, shrinkA=0, shrinkB=0))
        ax.text(*tx(np.clip(lab, [0.03, 0.04], [0.97, 0.96])), kind, color=col, fontsize=8, fontweight="bold", ha="center", va="center", zorder=9)
        if sum(1 for _, kk in chosen if kk == "DR") >= 3 and sum(1 for _, kk in chosen if kk == "AR") >= 2: break

    handles = [Line2D([], [], color=NAVY, ls=(0, (4.5, 2.2)), lw=1.25, label=r"$P(\mathrm{feasible})=0.50$ contour"),
               Line2D([], [], color=INK, ls="-", lw=1.6, label="Feasible-region border (AR < 3, 0.20 \u2264 DR \u2264 0.30)"),
               FancyArrowPatch((0, 0), (1, 0), color=INK, label="Direction of increasing DR"),
               FancyArrowPatch((0, 0), (1, 0), color=AR_COL, label="Direction of increasing AR")]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=((L + AW / 2 + 0.15) / W, 0.012), ncol=2, fontsize=8.3, frameon=True, fancybox=False,
                     edgecolor="#999999", framealpha=1, columnspacing=1.6, handlelength=2.4, labelspacing=0.5, handler_map={FancyArrowPatch: HandlerArrow()})
    leg.get_frame().set_linewidth(0.7)
    base = os.path.join(outdir, f"prob_only_{pair}")
    fig.savefig(base + ".png", dpi=300); fig.savefig(base + ".pdf"); plt.close(fig)
    nl = sum(len(g.get("texts", [])) for g in segs)
    print(f"[figs] {pair:24s} borders: {sorted({k for k, _, _ in secs})}  labels placed={nl}  arrows={len(chosen)}", flush=True)

def stage_figs(D, only=None):
    best = json.load(open(BEST_JSON))
    best = {k: {**v, **({"ls": tuple(v["ls"]), "os": tuple(v["os"])} if v.get("ls") else {})} for k, v in best.items()}
    gps = {k: make_gp(D["Xs"], D["Y"][k], best[k]) for k in TARGETS}
    ref, f = fixed_reference(D)
    for p in PAIRS:
        if only and not any(o in p for o in only): continue
        draw_map(D, gps, ref, f, p, OUT)
        draw_map(D, gps, ref, f, p, OUT, supp=True)
    if DEV.type == "cuda": print(f"[figs] GPU peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB of 24")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="all", choices=["hpo", "figs", "all"]); ap.add_argument("--only", nargs="*")
    ap.add_argument("--quick", action="store_true", help="tiny HPO for smoke-testing")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)
    print(f"[init] device={DEV}" + (f" ({torch.cuda.get_device_name(0)})" if DEV.type == "cuda" else ""))
    D = load_data()
    if a.stage in ("hpo", "all"):
        stage_hpo(D, **(dict(topk=1, screen_splits=3, final_splits=3, final_repeats=1) if a.quick else {}))
    if a.stage in ("figs", "all"): stage_figs(D, a.only)
