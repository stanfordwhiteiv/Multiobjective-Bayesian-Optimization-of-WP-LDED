"""Shared constants: feasibility criteria, feature names, colours, paths."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
FIGURE_DIR = REPO_ROOT / "figures"

# Feasibility: 0.20 <= DR <= 0.30 and AR < 3, with AR = w/h and DR = d/(d+h)
DR_LOW, DR_HIGH, AR_MAX = 0.20, 0.30, 3.0
DR_TARGET = 0.25
EPS = 1e-10

FEATURE_COLS = ["Power", "Speed", "WireFeed(%)", "PowderGas(L/min)",
                "PowderFeed(RPM)", "Zheight(mm)", "Amp(A)", "ArGas(%)"]
FEATURE_LABELS = ["Power (W)", "Scan speed (mm/min)", "Wire Feed (%)", "Powder Gas (L/min)",
                  "Powder Feed (RPM)", "Z-height (mm)", "Hot-wire current (A)", "Ar fraction (%)"]
TARGETS = ["w", "h", "d"]

# The DoE baseline is a random 180-sample subset of the 230-sample DoE, drawn
# with this seed (Python's random.shuffle), and split into six batches of 30.
DOE_SUBSET_SEED = 5
BATCH_SIZE = 30
N_BO_ITERATIONS = 5          # iterations with measured beads (iteration 6 is only proposed)

COLORS = {"DOE": "#4C72B0", "BO Init": "#55A868", "Iter 1": "#C44E52", "Iter 2": "#8172B2",
          "Iter 3": "#CCB974", "Iter 4": "#64B5CD", "Iter 5": "#E377C2", "Iter 6": "#7F7F7F"}
FEASIBLE_COLOR, INFEASIBLE_COLOR = "#2CA02C", "#D62728"
DOE_FEAS_COLOR, BO_FEAS_COLOR = "#4C72B0", "#E67E22"
ITER_MARKERS = ["^", "D", "v", "P", "X", "h", "8", "p"]
