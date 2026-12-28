# ======================================================================================
# Multi-objective Bayesian optimisation of WP-LDED process parameters (BoTorch)
#
# This is the script that produced every batch of 30 proposed experiments (qEI, mixed
# continuous/discrete search space, GP surrogates for bead width w, height h and depth d).
# It is notebook-style: edit the "User-editable parameters" block, then run
#
#       python multiobjective_bo.py          (from a directory prepared by stage_inputs.py)
#
# See bo/README.md.  Left essentially as it was run for the campaign; data file names
# are the ones used during the experiments (Filtered3.csv = initial 30 beads,
# experiments_iteration_NN_qEI.csv = proposals + measurements of iteration NN).
# ======================================================================================
# ============================================
# Cell 1: Imports & configuration
# ============================================
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import glob
import re

import torch
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.models.transforms import Standardize
from botorch.acquisition import (
    ExpectedImprovement, 
    UpperConfidenceBound, 
    ProbabilityOfImprovement,
    qExpectedImprovement,
    qUpperConfidenceBound
)
from botorch.optim import optimize_acqf, optimize_acqf_mixed
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel, LinearKernel
from gpytorch.priors import GammaPrior

from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.decomposition import PCA

import shap
from matplotlib.backends.backend_pdf import PdfPages

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.double
print(f"[Device] Using: {device}")

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ------------------------
# User-editable parameters
# ------------------------
DATA_PATH = "Filtered3.csv"
TARGET_W_COL = "w"
TARGET_H_COL = "h"
TARGET_D_COL = "d"
DROP_COLUMNS = ["Label", "Voltage(V)", "DR", "AR", "theta"]

TEST_SIZE = 0.10
RANDOM_STATE = 1


# MIXED-VARIABLE CONFIGURATION
DISCRETE_VAR_NAME = "ArGas(%)"  # Name of discrete variable
DISCRETE_VAR_VALUES = [92.0, 98.0, 100.0]  # Allowed discrete values

# Optimization targets and constraints
TARGET_DR = 0.25
EPS_CONSTRAINT = 0.01

# ==========================================================
# BAYESIAN OPTIMIZATION WORKFLOW CONTROL
# ==========================================================
# WORKFLOW:
# Run 1: Set FIRST_RUN=True, get experiment sheet
# Run 2+: Set FIRST_RUN=False, increment ITERATION_NUMBER
#         Previous iteration files will be automatically loaded
# ==========================================================

FIRST_RUN = False  # Set to False after first run
ITERATION_NUMBER = 6  # Increment this: 1, 2, 3, ...

# Bayesian Optimization settings
ACQUISITION_FUNCTION = 'qEI'  # Options: 'EI', 'UCB', 'PI', 'qEI', 'qUCB'
UCB_BETA = 0.5  # Exploration weight for UCB (higher = more exploration)
BATCH_SIZE = 30  # Number of experiments to propose per iteration
N_RESTARTS = 10  # For acquisition function optimization
RAW_SAMPLES = 512  # For acquisition function optimization

# Hyperparameter search settings
PERFORM_HPO = False   # False: use the tuned settings in `best_configs` (below); True: search configurations each iteration
N_CV_FOLDS = 3

# Silence warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*not contained to the unit cube.*")
warnings.filterwarnings("ignore", message=".*InputDataWarning.*")

# Original-unit bounds
ORIGINAL_BOUNDS = {
    "Power (W)": (500.0, 1200.0),
    "Speed (mm/min)": (400.0, 800.0),
    "WireFeed (%)": (75.0, 125.0),
    "PowderGas (L/min)": (2.0, 5.0),
    "PowderFeed (RPM)": (1.125, 3.0),
    "Z-height (mm)": (5.0, 7.0),
    "Amp (A)": (2.0, 50.0),
    "Voltage (V)": (5.0, 5.0),
    "ArGas (%)": (92.0, 100.0),
}

# ============================================
# Cell 2: Load and prepare data
# ============================================
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Could not find data at: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")].copy()

for col in DROP_COLUMNS:
    if col in df.columns:
        df.drop(columns=[col], inplace=True)

for target_col in [TARGET_W_COL, TARGET_H_COL, TARGET_D_COL]:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

# Separate targets and features
y_w_all = df[TARGET_W_COL].astype(float).to_numpy()
y_h_all = df[TARGET_H_COL].astype(float).to_numpy()
y_d_all = df[TARGET_D_COL].astype(float).to_numpy()
X_df_all = df.drop(columns=[TARGET_W_COL, TARGET_H_COL, TARGET_D_COL])

# Keep only numeric features
numeric_cols = X_df_all.select_dtypes(include=[np.number]).columns.tolist()
X_df_all = X_df_all[numeric_cols].copy()

# Handle missing values
mask_notna = (X_df_all.notna().all(axis=1) & 
              np.isfinite(y_w_all) & np.isfinite(y_h_all) & np.isfinite(y_d_all))
X_df_all = X_df_all.loc[mask_notna].copy()
y_w_all = y_w_all[mask_notna.values]
y_h_all = y_h_all[mask_notna.values]
y_d_all = y_d_all[mask_notna.values]

# Calculate AR and DR
y_ar_all = y_w_all / (y_h_all + 1e-10)
y_dr_all = y_d_all / (y_d_all + y_h_all + 1e-10)

print(f"[Data] Using {X_df_all.shape[0]} samples, {X_df_all.shape[1]} features")
print(f"[Data] Feature columns: {X_df_all.columns.tolist()}")
print(f"[Data] AR range: [{y_ar_all.min():.3f}, {y_ar_all.max():.3f}]")
print(f"[Data] DR range: [{y_dr_all.min():.3f}, {y_dr_all.max():.3f}]")

# ============================================
# Cell 3: Train/test split and scaling
# ============================================
X_train_df, X_test_df, y_w_train, y_w_test, y_h_train, y_h_test, y_d_train, y_d_test = train_test_split(
    X_df_all, y_w_all, y_h_all, y_d_all, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

X_scaler = StandardScaler()
X_train_scaled = X_scaler.fit_transform(X_train_df.values)
X_test_scaled = X_scaler.transform(X_test_df.values)

# Calculate AR and DR for splits
y_ar_train = y_w_train / (y_h_train + 1e-10)
y_ar_test = y_w_test / (y_h_test + 1e-10)
y_dr_train = y_d_train / (y_d_train + y_h_train + 1e-10)
y_dr_test = y_d_test / (y_d_test + y_h_test + 1e-10)

# Convert to PyTorch tensors
train_X = torch.tensor(X_train_scaled, dtype=dtype, device=device)
test_X = torch.tensor(X_test_scaled, dtype=dtype, device=device)
train_Y_w = torch.tensor(y_w_train.reshape(-1, 1), dtype=dtype, device=device)
train_Y_h = torch.tensor(y_h_train.reshape(-1, 1), dtype=dtype, device=device)
train_Y_d = torch.tensor(y_d_train.reshape(-1, 1), dtype=dtype, device=device)

print("[Split] Train size:", train_X.shape, " Test size:", test_X.shape)

# Create output directory
out_dir = os.path.dirname(DATA_PATH) if os.path.dirname(DATA_PATH) else "."
os.makedirs(out_dir, exist_ok=True)

# Create plots directory for this iteration
plots_dir = os.path.join(out_dir, f"plots_iteration_{ITERATION_NUMBER:02d}")
os.makedirs(plots_dir, exist_ok=True)
print(f"[Plots] Will save all plots to: {plots_dir}")

# ============================================
# Cell 4: GP Model Creation Functions
# ============================================
def create_gp_model(train_X, train_Y, kernel_type='matern', nu=2.5, 
                    lengthscale_prior=(3.0, 6.0), outputscale_prior=(2.0, 0.15)):
    """Create a SingleTaskGP with specified kernel"""
    model = SingleTaskGP(
        train_X=train_X,
        train_Y=train_Y,
        outcome_transform=Standardize(m=1)
    )
    
    # Set kernel based on type
    if kernel_type == 'matern':
        base_kernel = MaternKernel(
            nu=nu,
            ard_num_dims=train_X.shape[-1],
            lengthscale_prior=GammaPrior(*lengthscale_prior)
        )
    elif kernel_type == 'rbf':
        base_kernel = RBFKernel(
            ard_num_dims=train_X.shape[-1],
            lengthscale_prior=GammaPrior(*lengthscale_prior)
        )
    elif kernel_type == 'linear':
        base_kernel = LinearKernel(
            num_dimensions=train_X.shape[-1]
        )
    else:
        raise ValueError(f"Unknown kernel type: {kernel_type}")
    
    model.covar_module = ScaleKernel(
        base_kernel,
        outputscale_prior=GammaPrior(*outputscale_prior)
    )
    
    # Move model to device
    model = model.to(train_X)
    
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    
    return model

def evaluate_model(model, X, y_true):
    """Evaluate model and return metrics"""
    model.eval()
    with torch.no_grad():
        posterior = model.posterior(X)
        y_pred = posterior.mean.cpu().numpy().flatten()
    
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    return {'r2': r2, 'mae': mae, 'rmse': rmse, 'predictions': y_pred}

# GP surrogate settings. These are the settings selected by repeated 10-fold cross-validation on the
# 180 measured beads (analysis/gp_process_maps.py --stage hpo; see Supplemental Table S1). Kernel family and
# smoothness, the Gamma priors on the ARD length-scales and on the output scale are fixed here, while the
# length-scales, output scale and noise are still fitted by maximising the marginal likelihood at every iteration.
# Set PERFORM_HPO = True to repeat a (slower) configuration search at the start of every iteration instead.
best_configs = {
    'w': {'kernel_type': 'matern', 'nu': 0.5, 'lengthscale_prior': (3.0, 2.0),
          'outputscale_prior': (2.0, 0.15), 'name': 'Matern-0.5, LS~Gamma(3.0, 2.0), OS~Gamma(2.0, 0.15)'},
    'h': {'kernel_type': 'matern', 'nu': 1.5, 'lengthscale_prior': (2.0, 0.5),
          'outputscale_prior': (2.0, 0.15), 'name': 'Matern-1.5, LS~Gamma(2.0, 0.5), OS~Gamma(2.0, 0.15)'},
    'd': {'kernel_type': 'matern', 'nu': 1.5, 'lengthscale_prior': (2.0, 0.5),
          'outputscale_prior': (2.0, 0.15), 'name': 'Matern-1.5, LS~Gamma(2.0, 0.5), OS~Gamma(2.0, 0.15)'}
}

def predict_gp(model, X):
    """Predict with GP and return mean and std"""
    model.eval()
    with torch.no_grad():
        posterior = model.posterior(X)
        mean = posterior.mean.cpu().numpy().flatten()
        std = posterior.variance.sqrt().cpu().numpy().flatten()
    return mean, std

def predict_derived_with_uncertainty(gp_w, gp_h, gp_d, X, n_samples=1000):
    """
    Predict AR and DR with uncertainty via Monte Carlo sampling
    
    Args:
        gp_w, gp_h, gp_d: Trained GP models
        X: Input locations (tensor)
        n_samples: Number of MC samples for uncertainty estimation
    
    Returns:
        ar_mean, ar_std, dr_mean, dr_std: Means and standard deviations
    """
    gp_w.eval()
    gp_h.eval()
    gp_d.eval()
    
    with torch.no_grad():
        # Get posterior distributions
        posterior_w = gp_w.posterior(X)
        posterior_h = gp_h.posterior(X)
        posterior_d = gp_d.posterior(X)
        
        # Sample from posteriors
        w_samples = posterior_w.sample(sample_shape=torch.Size([n_samples])).cpu().numpy().squeeze()
        h_samples = posterior_h.sample(sample_shape=torch.Size([n_samples])).cpu().numpy().squeeze()
        d_samples = posterior_d.sample(sample_shape=torch.Size([n_samples])).cpu().numpy().squeeze()
        
        # Ensure correct shape: (n_samples, n_points)
        if len(w_samples.shape) == 1:
            w_samples = w_samples.reshape(-1, 1)
            h_samples = h_samples.reshape(-1, 1)
            d_samples = d_samples.reshape(-1, 1)
        
        # Compute AR and DR for each sample
        ar_samples = w_samples / (h_samples + 1e-10)
        dr_samples = d_samples / (d_samples + h_samples + 1e-10)
        
        # Compute statistics
        ar_mean = ar_samples.mean(axis=0)
        ar_std = ar_samples.std(axis=0)
        dr_mean = dr_samples.mean(axis=0)
        dr_std = dr_samples.std(axis=0)
    
    return ar_mean, ar_std, dr_mean, dr_std

def check_constraints(w, h, d):
    """
    Check if all constraints are satisfied.
    Feasibility definition:
    - DR (Dilution Ratio) must be in range [0.2, 0.3]
    - AR (Aspect Ratio) must be below 3.0
    """
    # Calculate AR and DR
    ar = w / (h + 1e-10)
    dr = d / (d + h + 1e-10)

    # Check constraints
    dr_in_range = (dr >= 0.2) & (dr <= 0.3)
    ar_below_3 = (ar < 3.0)

    return dr_in_range & ar_below_3

def constraint_violations(w, h, d):
    """
    Calculate total constraint violation.
    Penalizes deviation from feasible region:
    - DR must be in [0.2, 0.3]
    - AR must be below 3.0
    """
    # Calculate AR and DR
    ar = w / (h + 1e-10)
    dr = d / (d + h + 1e-10)

    # DR constraint: penalize if outside [0.2, 0.3]
    dr_lower_viol = np.maximum(0, 0.2 - dr)  # penalty if DR < 0.2
    dr_upper_viol = np.maximum(0, dr - 0.3)  # penalty if DR > 0.3

    # AR constraint: penalize if >= 3.0
    ar_viol = np.maximum(0, ar - 3.0)  # penalty if AR >= 3.0

    return dr_lower_viol + dr_upper_viol + ar_viol

def compute_objective(w, h, d, target_dr=TARGET_DR):
    """Compute objective: minimize DR error + constraint violations"""
    dr = d / (d + h + 1e-10)
    dr_error = (dr - target_dr) ** 2
    violations = constraint_violations(w, h, d)
    return dr_error + 1000.0 * violations

def get_acquisition_function(model, best_f, acq_type='EI', beta=2.0):
    """Create acquisition function based on type"""
    if acq_type == 'EI':
        return ExpectedImprovement(model=model, best_f=best_f)
    elif acq_type == 'UCB':
        return UpperConfidenceBound(model=model, beta=beta)
    elif acq_type == 'PI':
        return ProbabilityOfImprovement(model=model, best_f=best_f)
    elif acq_type == 'qEI':
        return qExpectedImprovement(model=model, best_f=best_f)
    elif acq_type == 'qUCB':
        return qUpperConfidenceBound(model=model, beta=beta)
    else:
        raise ValueError(f"Unknown acquisition function: {acq_type}")

# ============================================
# Cell 6: Setup bounds for optimization
# ============================================
def _canon(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())

feature_names = X_df_all.columns.tolist()
col_canon_map = {_canon(c): c for c in feature_names}
bound_canon_map = {_canon(k): (k, v) for k, v in ORIGINAL_BOUNDS.items()}

original_bounds_by_col = {}
missing_bounds = []
for canon_col, real_col in col_canon_map.items():
    if canon_col in bound_canon_map:
        _, bounds = bound_canon_map[canon_col]
        lo, hi = bounds
        original_bounds_by_col[real_col] = (float(lo), float(hi))
    else:
        missing_bounds.append(real_col)

if missing_bounds:
    print(f"[Info] Using observed min/max for: {missing_bounds}")
    obs_min = X_df_all.min(axis=0)
    obs_max = X_df_all.max(axis=0)
    for c in missing_bounds:
        original_bounds_by_col[c] = (float(obs_min[c]), float(obs_max[c]))

# Convert to scaled bounds
means = X_scaler.mean_
scales = X_scaler.scale_

scaled_bounds = []
for j, name in enumerate(feature_names):
    lo_orig, hi_orig = original_bounds_by_col[name]
    lo_scaled = (lo_orig - means[j]) / scales[j]
    hi_scaled = (hi_orig - means[j]) / scales[j]
    lo_s, hi_s = (min(lo_scaled, hi_scaled), max(lo_scaled, hi_scaled))
    scaled_bounds.append([lo_s, hi_s])

bounds_tensor = torch.tensor(scaled_bounds, dtype=dtype, device=device).T
print(f"[Bounds] Optimization bounds shape: {bounds_tensor.shape}")


# ============================================
# Cell 6.5: Identify discrete variable
# ============================================
def _canon(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())

# Find discrete variable index
discrete_var_canon = _canon(DISCRETE_VAR_NAME)
discrete_var_idx = None
discrete_var_actual_name = None

for i, fname in enumerate(feature_names):
    if _canon(fname) == discrete_var_canon:
        discrete_var_idx = i
        discrete_var_actual_name = fname
        break

if discrete_var_idx is None:
    raise ValueError(f"Discrete variable '{DISCRETE_VAR_NAME}' not found in features: {feature_names}")

# Convert discrete values to scaled space
discrete_values_scaled = []
mean_discrete = X_scaler.mean_[discrete_var_idx]
scale_discrete = X_scaler.scale_[discrete_var_idx]

for val in DISCRETE_VAR_VALUES:
    scaled_val = (val - mean_discrete) / scale_discrete
    discrete_values_scaled.append(scaled_val)

# Create fixed_features_list for optimize_acqf_mixed
fixed_features_list = []
for scaled_val in discrete_values_scaled:
    fixed_features_list.append({discrete_var_idx: scaled_val})

print(f"\n[Mixed-Var] Discrete variable: {discrete_var_actual_name} (index {discrete_var_idx})")
print(f"[Mixed-Var] Original values: {DISCRETE_VAR_VALUES}")
print(f"[Mixed-Var] Scaled values: {[f'{v:.4f}' for v in discrete_values_scaled]}")
print(f"[Mixed-Var] Number of discrete configurations: {len(fixed_features_list)}")



# ============================================
# Cell 7: Initialize BO state management
# ============================================
STATE_FILE = os.path.join(out_dir, "bo_state.pkl")

def get_checkpoint_file(iteration_num):
    """Return the path to the iteration-specific checkpoint file."""
    return os.path.join(out_dir, f"bo_state_iter{iteration_num:02d}.pkl")

# IMPORTANT: Check for state file conflicts
if FIRST_RUN and os.path.exists(STATE_FILE):
    print("\n" + "="*60)
    print("WARNING: EXISTING STATE FILE DETECTED")
    print("="*60)
    print(f"You have FIRST_RUN=True but a state file already exists:")
    print(f"  {STATE_FILE}")
    print("\nThis will cause incorrect behavior. Please either:")
    print("  1. Delete the old bo_state.pkl file to start fresh, OR")
    print("  2. Set FIRST_RUN=False to continue from existing state")
    print("="*60)
    raise RuntimeError("State file conflict - see message above")

# Initialize or load BO state
if FIRST_RUN or not os.path.exists(STATE_FILE):
    print("\n[BO] Initializing new BO campaign...")

    # Initialize with ALL data from Filtered3.csv (not just train split)
    # Convert all original data to tensors
    X_all_scaled = X_scaler.fit_transform(X_df_all.values)
    bo_train_X = torch.tensor(X_all_scaled, dtype=dtype, device=device)
    bo_train_Y_w = torch.tensor(y_w_all.reshape(-1, 1), dtype=dtype, device=device)
    bo_train_Y_h = torch.tensor(y_h_all.reshape(-1, 1), dtype=dtype, device=device)
    bo_train_Y_d = torch.tensor(y_d_all.reshape(-1, 1), dtype=dtype, device=device)

    # Store original data info for plotting
    original_data_X = X_all_scaled.copy()
    original_data_w = y_w_all.copy()
    original_data_h = y_h_all.copy()
    original_data_d = y_d_all.copy()
    original_data_count = len(X_df_all)

    # Re-fit scaler and create train/test split for validation only
    X_train_scaled = X_scaler.transform(X_train_df.values)
    X_test_scaled = X_scaler.transform(X_test_df.values)
    train_X = torch.tensor(X_train_scaled, dtype=dtype, device=device)
    test_X = torch.tensor(X_test_scaled, dtype=dtype, device=device)

    # Storage for BO history - Initialize with iteration 0 (original data)
    bo_history = {
        'iteration': [],
        'X': [],
        'w': [],
        'h': [],
        'd': [],
        'dr': [],
        'ar': [],
        'objective': [],
        'feasible': [],
        'acquisition_value': [],
        'best_objective_so_far': []
    }

    # Add all original data to bo_history as iteration 0
    original_ar = y_w_all / (y_h_all + 1e-10)
    original_dr = y_d_all / (y_d_all + y_h_all + 1e-10)
    original_obj = compute_objective(y_w_all, y_h_all, y_d_all)
    original_feasible = check_constraints(y_w_all, y_h_all, y_d_all)

    for i in range(original_data_count):
        bo_history['iteration'].append(0)
        bo_history['X'].append(X_all_scaled[i])
        bo_history['w'].append(y_w_all[i])
        bo_history['h'].append(y_h_all[i])
        bo_history['d'].append(y_d_all[i])
        bo_history['dr'].append(original_dr[i])
        bo_history['ar'].append(original_ar[i])
        bo_history['objective'].append(original_obj[i])
        bo_history['feasible'].append(original_feasible[i])
        bo_history['acquisition_value'].append(0.0)  # No acquisition for original data
        # Best objective so far (cumulative)
        current_best = min(original_obj[:i+1])
        bo_history['best_objective_so_far'].append(current_best)

    print(f"[BO] Starting with {len(bo_train_X)} initial training samples (all from Filtered3.csv)")
    print(f"[BO] Added {original_data_count} samples to history as iteration 0")
    print(f"[BO] Train/test split ({len(train_X)}/{len(test_X)}) used only for validation metrics")
    
else:
    # Prefer the checkpoint saved at the end of the previous iteration so that
    # re-running iteration N always starts from a clean state (data only from
    # iterations 0..N-1) even if a later run already wrote iter N's results into
    # bo_state.pkl.
    prev_checkpoint = get_checkpoint_file(ITERATION_NUMBER - 1)
    if os.path.exists(prev_checkpoint):
        load_file = prev_checkpoint
        print(f"\n[BO] Loading checkpoint for iteration {ITERATION_NUMBER - 1}: {os.path.basename(load_file)}")
    else:
        load_file = STATE_FILE
        print(f"\n[BO] Loading existing BO state from: {STATE_FILE}")

    with open(load_file, 'rb') as f:
        state = pickle.load(f)

    bo_history = state['history']
    bo_train_X = state['train_X']
    bo_train_Y_w = state['train_Y_w']
    bo_train_Y_h = state['train_Y_h']
    bo_train_Y_d = state['train_Y_d']
    original_data_X = state.get('original_data_X', X_scaler.transform(X_df_all.values))
    original_data_w = state.get('original_data_w', y_w_all)
    original_data_h = state.get('original_data_h', y_h_all)
    original_data_d = state.get('original_data_d', y_d_all)
    original_data_count = state.get('original_data_count', len(X_df_all))

    print(f"[BO] Loaded state with {len(bo_train_X)} training samples")
    print(f"[BO] Original dataset: {original_data_count} samples from Filtered3.csv")
    print(f"[BO] Previously completed {max(bo_history['iteration'], default=0)} iterations")

# ============================================
# Cell 8: Load new experimental data (FIXED - NO DUPLICATION)
# ============================================
if not FIRST_RUN:
    print(f"\n[BO] Checking for new experimental data from most recent iteration...")

    # Only load the MOST RECENT iteration (ITERATION_NUMBER - 1)
    # Previous iterations are already in the loaded state from Cell 7
    most_recent_iter = ITERATION_NUMBER - 1

    # Check if this iteration has already been loaded into bo_history
    max_loaded_iteration = max(bo_history['iteration']) if bo_history['iteration'] else 0

    if most_recent_iter <= max_loaded_iteration:
        print(f"[BO] Iteration {most_recent_iter} already loaded in state (max loaded: {max_loaded_iteration})")
        print(f"[BO] Skipping data loading to prevent duplicates")
        print(f"[BO] Current training samples: {len(bo_train_X)}")
    else:
        pattern = os.path.join(out_dir, f"experiments_iteration_{most_recent_iter:02d}_*.csv")
        matching_files = glob.glob(pattern)

        if matching_files:
            exp_file = matching_files[0]
            print(f"[BO] Found file: {os.path.basename(exp_file)}")

            # Load the file
            new_data = pd.read_csv(exp_file)

            # Check if this file has actual experimental results (not all NaN)
            measured_mask = (
                new_data[TARGET_W_COL].notna() &
                new_data[TARGET_H_COL].notna() &
                new_data[TARGET_D_COL].notna()
            )
            new_data_measured = new_data[measured_mask]

            if len(new_data_measured) > 0:
                print(f"[BO] Loading {len(new_data_measured)} new measurements from iteration {most_recent_iter}")

                # Extract new observations
                new_X_orig = new_data_measured[feature_names].values
                new_w = new_data_measured[TARGET_W_COL].values
                new_h = new_data_measured[TARGET_H_COL].values
                new_d = new_data_measured[TARGET_D_COL].values

                # Scale and convert to tensors
                new_X_scaled = X_scaler.transform(new_X_orig)
                new_X_tensor = torch.tensor(new_X_scaled, dtype=dtype, device=device)
                new_w_tensor = torch.tensor(new_w.reshape(-1, 1), dtype=dtype, device=device)
                new_h_tensor = torch.tensor(new_h.reshape(-1, 1), dtype=dtype, device=device)
                new_d_tensor = torch.tensor(new_d.reshape(-1, 1), dtype=dtype, device=device)

                # Append to training data (which already contains all previous iterations from state file)
                bo_train_X = torch.cat([bo_train_X, new_X_tensor], dim=0)
                bo_train_Y_w = torch.cat([bo_train_Y_w, new_w_tensor], dim=0)
                bo_train_Y_h = torch.cat([bo_train_Y_h, new_h_tensor], dim=0)
                bo_train_Y_d = torch.cat([bo_train_Y_d, new_d_tensor], dim=0)

                # Update history
                new_dr = new_d / (new_d + new_h + 1e-10)
                new_ar = new_w / (new_h + 1e-10)
                new_obj = compute_objective(new_w, new_h, new_d)
                new_feasible = check_constraints(new_w, new_h, new_d)

                for i in range(len(new_X_orig)):
                    bo_history['iteration'].append(most_recent_iter)
                    bo_history['X'].append(new_X_scaled[i])
                    bo_history['w'].append(new_w[i])
                    bo_history['h'].append(new_h[i])
                    bo_history['d'].append(new_d[i])
                    bo_history['dr'].append(new_dr[i])
                    bo_history['ar'].append(new_ar[i])
                    bo_history['objective'].append(new_obj[i])
                    bo_history['feasible'].append(new_feasible[i])
                    bo_history['acquisition_value'].append(0.0)  # Unknown for actual experiments

                    current_best = min([obj for k, obj in enumerate(bo_history['objective'])
                                       if bo_history['iteration'][k] <= most_recent_iter])
                    bo_history['best_objective_so_far'].append(current_best)

                print(f"[BO] Successfully added {len(new_X_orig)} new observations")
                print(f"[BO] Total training samples now: {len(bo_train_X)}")
            else:
                print(f"[BO] No measurements found in iteration {most_recent_iter} file")
                print(f"[BO] Please fill in experimental results before proceeding")
        else:
            print(f"[BO] Warning: No file found for iteration {most_recent_iter}")
            print(f"[BO] Expected file pattern: experiments_iteration_{most_recent_iter:02d}_*.csv")
            print(f"[BO] Proceeding with existing data...")

# ============================================
# Cell 8.5: Robust Hyperparameter Optimization (on accumulated BO data)
# ============================================
# NOTE: This MUST come after Cell 7 & 8 so that bo_train_X contains all accumulated data
if PERFORM_HPO:
    print("\n" + "="*60)
    print("ROBUST HYPERPARAMETER OPTIMIZATION")
    print("="*60)
    print(f"[HPO] Tuning on {len(bo_train_X)} accumulated samples")
    print(f"[HPO] This includes original data + all BO iterations so far")

    # Define comprehensive set of hyperparameter configurations
    hpo_configs = [
        # Matern kernels with different smoothness
        {'kernel_type': 'matern', 'nu': 0.5, 'lengthscale_prior': (3.0, 6.0),
         'outputscale_prior': (2.0, 0.15), 'name': 'Matern-0.5 (default priors)'},
        {'kernel_type': 'matern', 'nu': 1.5, 'lengthscale_prior': (3.0, 6.0),
         'outputscale_prior': (2.0, 0.15), 'name': 'Matern-1.5 (default priors)'},
        {'kernel_type': 'matern', 'nu': 2.5, 'lengthscale_prior': (3.0, 6.0),
         'outputscale_prior': (2.0, 0.15), 'name': 'Matern-2.5 (default priors)'},

        # RBF (infinitely smooth)
        {'kernel_type': 'rbf', 'lengthscale_prior': (3.0, 6.0),
         'outputscale_prior': (2.0, 0.15), 'name': 'RBF (default priors)'},

        # Alternative lengthscale priors (shorter lengthscales = more flexible)
        {'kernel_type': 'matern', 'nu': 2.5, 'lengthscale_prior': (2.0, 4.0),
         'outputscale_prior': (2.0, 0.15), 'name': 'Matern-2.5 (short lengthscale)'},
        {'kernel_type': 'rbf', 'lengthscale_prior': (2.0, 4.0),
         'outputscale_prior': (2.0, 0.15), 'name': 'RBF (short lengthscale)'},

        # Alternative lengthscale priors (longer lengthscales = smoother)
        {'kernel_type': 'matern', 'nu': 2.5, 'lengthscale_prior': (4.0, 8.0),
         'outputscale_prior': (2.0, 0.15), 'name': 'Matern-2.5 (long lengthscale)'},
        {'kernel_type': 'rbf', 'lengthscale_prior': (4.0, 8.0),
         'outputscale_prior': (2.0, 0.15), 'name': 'RBF (long lengthscale)'},

        # Alternative outputscale priors (higher = larger variance)
        {'kernel_type': 'matern', 'nu': 2.5, 'lengthscale_prior': (3.0, 6.0),
         'outputscale_prior': (3.0, 0.2), 'name': 'Matern-2.5 (high variance)'},
        {'kernel_type': 'rbf', 'lengthscale_prior': (3.0, 6.0),
         'outputscale_prior': (3.0, 0.2), 'name': 'RBF (high variance)'},

        # Alternative outputscale priors (lower = smaller variance)
        {'kernel_type': 'matern', 'nu': 2.5, 'lengthscale_prior': (3.0, 6.0),
         'outputscale_prior': (1.5, 0.1), 'name': 'Matern-2.5 (low variance)'},
        {'kernel_type': 'rbf', 'lengthscale_prior': (3.0, 6.0),
         'outputscale_prior': (1.5, 0.1), 'name': 'RBF (low variance)'},
    ]

    hpo_results = {target: [] for target in ['w', 'h', 'd']}
    kf = KFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Convert BO training data to numpy for CV splitting
    bo_train_X_np = bo_train_X.cpu().numpy()

    for target_name, train_Y in [('w', bo_train_Y_w), ('h', bo_train_Y_h), ('d', bo_train_Y_d)]:
        print(f"\n--- Optimizing hyperparameters for {target_name} ---")

        train_Y_np = train_Y.cpu().numpy().flatten()

        for config_idx, config in enumerate(hpo_configs):
            cv_scores = []
            cv_mae = []
            cv_rmse = []

            try:
                for fold_idx, (train_idx, val_idx) in enumerate(kf.split(bo_train_X_np)):
                    X_fold_train = bo_train_X[train_idx]
                    X_fold_val = bo_train_X[val_idx]
                    y_fold_train = train_Y[train_idx]
                    y_fold_val_np = train_Y_np[val_idx]

                    model = create_gp_model(
                        X_fold_train, y_fold_train,
                        kernel_type=config['kernel_type'],
                        nu=config.get('nu', 2.5),
                        lengthscale_prior=config.get('lengthscale_prior', (3.0, 6.0)),
                        outputscale_prior=config.get('outputscale_prior', (2.0, 0.15))
                    )

                    metrics = evaluate_model(model, X_fold_val, y_fold_val_np)
                    cv_scores.append(metrics['r2'])
                    cv_mae.append(metrics['mae'])
                    cv_rmse.append(metrics['rmse'])

                avg_r2 = np.mean(cv_scores)
                std_r2 = np.std(cv_scores)
                avg_mae = np.mean(cv_mae)
                avg_rmse = np.mean(cv_rmse)

                hpo_results[target_name].append({
                    'config': config['name'],
                    'config_dict': config,
                    'avg_r2': avg_r2,
                    'std_r2': std_r2,
                    'avg_mae': avg_mae,
                    'avg_rmse': avg_rmse
                })

                print(f"  [{config_idx+1:2d}/{len(hpo_configs)}] {config['name']:40s}: R²={avg_r2:.4f}±{std_r2:.4f} | MAE={avg_mae:.4f} | RMSE={avg_rmse:.4f}")

            except Exception as e:
                print(f"  [{config_idx+1:2d}/{len(hpo_configs)}] {config['name']:40s}: FAILED ({str(e)[:50]})")
                continue

    # Visualize results
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for idx, (target_name, ax) in enumerate(zip(['w', 'h', 'd'], axes)):
        results_df = pd.DataFrame(hpo_results[target_name])
        if len(results_df) > 0:
            # Sort by R²
            results_df = results_df.sort_values('avg_r2', ascending=True)

            # Plot top 10 configurations
            top_n = min(10, len(results_df))
            results_top = results_df.tail(top_n)

            bars = ax.barh(range(top_n), results_top['avg_r2'],
                          xerr=results_top['std_r2'], capsize=3)
            ax.set_yticks(range(top_n))
            ax.set_yticklabels([name[:35] for name in results_top['config']], fontsize=9)
            ax.set_xlabel('R² Score', fontsize=11)
            ax.set_title(f'HPO Results: {target_name} (Top {top_n})', fontsize=12, fontweight='bold')
            ax.axvline(x=results_df['avg_r2'].max(), color='red', linestyle='--', alpha=0.5, label='Best')
            ax.legend()
            ax.grid(True, alpha=0.3, axis='x')

            # Color the best bar
            best_idx = results_df['avg_r2'].idxmax()
            if best_idx in results_top.index:
                best_bar_idx = list(results_top.index).index(best_idx)
                bars[best_bar_idx].set_color('gold')

    plt.tight_layout()
    plot_path = os.path.join(plots_dir, "01_hpo_results.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plots] Saved: {os.path.basename(plot_path)}")

    # Select best configurations
    print("\n" + "="*60)
    print("SELECTED BEST CONFIGURATIONS")
    print("="*60)

    best_configs = {}
    for target_name in ['w', 'h', 'd']:
        results_df = pd.DataFrame(hpo_results[target_name])
        if len(results_df) > 0:
            best_idx = results_df['avg_r2'].idxmax()
            best_config = results_df.loc[best_idx, 'config_dict']
            best_r2 = results_df.loc[best_idx, 'avg_r2']
            best_mae = results_df.loc[best_idx, 'avg_mae']
            best_rmse = results_df.loc[best_idx, 'avg_rmse']

            best_configs[target_name] = best_config

            print(f"\n[{target_name}] Best: {best_config['name']}")
            print(f"     R² = {best_r2:.4f} | MAE = {best_mae:.4f} | RMSE = {best_rmse:.4f}")
            print(f"     Kernel: {best_config['kernel_type']}", end="")
            if 'nu' in best_config:
                print(f" (nu={best_config['nu']})", end="")
            print()
            print(f"     Lengthscale prior: {best_config.get('lengthscale_prior', 'N/A')}")
            print(f"     Outputscale prior: {best_config.get('outputscale_prior', 'N/A')}")
        else:
            print(f"\n[{target_name}] WARNING: No valid configurations, using default")
            best_configs[target_name] = {
                'kernel_type': 'matern', 'nu': 2.5,
                'lengthscale_prior': (3.0, 6.0), 'outputscale_prior': (2.0, 0.15),
                'name': 'Matern-2.5 (default)'
            }

    print("="*60)
else:
    print("\n[HPO] Configuration search disabled, using the tuned GP settings in best_configs")
    print("[HPO] Set PERFORM_HPO = True to enable robust tuning")

# ============================================
# Cell 9: Train models and optimize acquisition
# ============================================
print(f"\n{'='*60}")
print(f"BO Iteration {ITERATION_NUMBER}")
print(f"{'='*60}")

# Create train/test split from ALL accumulated BO data for model evaluation
# This gives us a meaningful test set that grows with the BO campaign
bo_X_np = bo_train_X.cpu().numpy()
bo_Y_w_np = bo_train_Y_w.cpu().numpy().flatten()
bo_Y_h_np = bo_train_Y_h.cpu().numpy().flatten()
bo_Y_d_np = bo_train_Y_d.cpu().numpy().flatten()

from sklearn.model_selection import train_test_split
X_train_split, X_test_split, y_w_train, y_w_test, y_h_train, y_h_test, y_d_train, y_d_test = train_test_split(
    bo_X_np, bo_Y_w_np, bo_Y_h_np, bo_Y_d_np,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

# Convert back to tensors for evaluation purposes
train_X = torch.tensor(X_train_split, dtype=dtype, device=device)
test_X = torch.tensor(X_test_split, dtype=dtype, device=device)
train_Y_w = torch.tensor(y_w_train.reshape(-1, 1), dtype=dtype, device=device)
train_Y_h = torch.tensor(y_h_train.reshape(-1, 1), dtype=dtype, device=device)
train_Y_d = torch.tensor(y_d_train.reshape(-1, 1), dtype=dtype, device=device)

print(f"[BO] Train/test split for evaluation: {len(train_X)}/{len(test_X)} samples")

# Train TWO sets of GP models to avoid data leakage:
# 1. BO models: trained on ALL data for acquisition optimization
# 2. Eval models: trained on TRAIN split only for honest performance metrics

print(f"\n[BO] Training BO GP models on ALL {len(bo_train_X)} samples (for acquisition)...")
gp_w = create_gp_model(
    bo_train_X, bo_train_Y_w,
    kernel_type=best_configs['w']['kernel_type'],
    nu=best_configs['w'].get('nu', 2.5),
    lengthscale_prior=best_configs['w'].get('lengthscale_prior', (3.0, 6.0)),
    outputscale_prior=best_configs['w'].get('outputscale_prior', (2.0, 0.15))
)
gp_h = create_gp_model(
    bo_train_X, bo_train_Y_h,
    kernel_type=best_configs['h']['kernel_type'],
    nu=best_configs['h'].get('nu', 2.5),
    lengthscale_prior=best_configs['h'].get('lengthscale_prior', (3.0, 6.0)),
    outputscale_prior=best_configs['h'].get('outputscale_prior', (2.0, 0.15))
)
gp_d = create_gp_model(
    bo_train_X, bo_train_Y_d,
    kernel_type=best_configs['d']['kernel_type'],
    nu=best_configs['d'].get('nu', 2.5),
    lengthscale_prior=best_configs['d'].get('lengthscale_prior', (3.0, 6.0)),
    outputscale_prior=best_configs['d'].get('outputscale_prior', (2.0, 0.15))
)

print(f"[Eval] Training evaluation GP models on {len(train_X)} TRAIN samples (for metrics)...")
gp_w_eval = create_gp_model(
    train_X, train_Y_w,
    kernel_type=best_configs['w']['kernel_type'],
    nu=best_configs['w'].get('nu', 2.5),
    lengthscale_prior=best_configs['w'].get('lengthscale_prior', (3.0, 6.0)),
    outputscale_prior=best_configs['w'].get('outputscale_prior', (2.0, 0.15))
)
gp_h_eval = create_gp_model(
    train_X, train_Y_h,
    kernel_type=best_configs['h']['kernel_type'],
    nu=best_configs['h'].get('nu', 2.5),
    lengthscale_prior=best_configs['h'].get('lengthscale_prior', (3.0, 6.0)),
    outputscale_prior=best_configs['h'].get('outputscale_prior', (2.0, 0.15))
)
gp_d_eval = create_gp_model(
    train_X, train_Y_d,
    kernel_type=best_configs['d']['kernel_type'],
    nu=best_configs['d'].get('nu', 2.5),
    lengthscale_prior=best_configs['d'].get('lengthscale_prior', (3.0, 6.0)),
    outputscale_prior=best_configs['d'].get('outputscale_prior', (2.0, 0.15))
)

# Compute current best objective
w_current = bo_train_Y_w.cpu().numpy().flatten()
h_current = bo_train_Y_h.cpu().numpy().flatten()
d_current = bo_train_Y_d.cpu().numpy().flatten()
objectives_current = compute_objective(w_current, h_current, d_current)
best_objective = objectives_current.min()

print(f"[BO] Current best objective: {best_objective:.6f}")

# Create objective GP for acquisition function
bo_train_objectives = compute_objective(
    bo_train_Y_w.cpu().numpy().flatten(),
    bo_train_Y_h.cpu().numpy().flatten(),
    bo_train_Y_d.cpu().numpy().flatten()
)

bo_train_Y_obj = torch.tensor(
    -bo_train_objectives.reshape(-1, 1),  # Negative because BO maximizes
    dtype=dtype, device=device
)

gp_obj = create_gp_model(bo_train_X, bo_train_Y_obj)

# Create acquisition function
best_f_tensor = torch.tensor(-best_objective, dtype=dtype, device=device)
acq_func = get_acquisition_function(
    gp_obj, best_f_tensor, 
    acq_type=ACQUISITION_FUNCTION,
    beta=UCB_BETA
)

# Optimize acquisition function
print(f"[BO] Optimizing {ACQUISITION_FUNCTION} acquisition function...")

# For batch acquisition functions (qEI, qUCB), optimize all points jointly
# For sequential acquisition functions (EI, UCB, PI), use greedy sequential approach
if ACQUISITION_FUNCTION in ['qEI', 'qUCB']:
    # Batch optimization - optimize all points jointly
    try:
        candidates, acq_values = optimize_acqf_mixed(
            acq_function=acq_func,
            bounds=bounds_tensor,
            q=BATCH_SIZE,
            num_restarts=N_RESTARTS,
            raw_samples=RAW_SAMPLES,
            fixed_features_list=fixed_features_list,
        )
        print(f"[BO] Successfully optimized batch of {BATCH_SIZE} points with mixed variables")
    except Exception as e:
        print(f"[BO] Batch acquisition optimization failed: {e}")
        print("[BO] Falling back to random sampling...")
        from torch.quasirandom import SobolEngine
        sobol_fallback = SobolEngine(dimension=train_X.shape[-1], scramble=True)
        random_samples = sobol_fallback.draw(BATCH_SIZE).to(dtype=dtype, device=device)
        candidates = bounds_tensor[0] + (bounds_tensor[1] - bounds_tensor[0]) * random_samples
        acq_values = torch.zeros(BATCH_SIZE)
else:
    # Sequential greedy optimization - build batch one point at a time
    try:
        all_candidates = []
        all_acq_values = []
        
        for i in range(BATCH_SIZE):
            # For first point, use current training data
            # For subsequent points, augment with previously selected points
            if i == 0:
                temp_X = bo_train_X
                temp_Y = bo_train_Y_obj
            else:
                # Add previously selected candidates to training data with dummy observations
                prev_candidates = torch.cat(all_candidates, dim=0)
                temp_X = torch.cat([bo_train_X, prev_candidates], dim=0)
                temp_Y = torch.cat([
                    bo_train_Y_obj,
                    torch.zeros((len(all_candidates), 1), dtype=dtype, device=device)
                ])
            
            # Create temporary GP and acquisition function
            gp_obj_temp = create_gp_model(temp_X, temp_Y)
            
            # Recompute best_f based on augmented data if needed
            if i == 0:
                best_f_temp = best_f_tensor
            else:
                temp_objectives = -temp_Y.cpu().numpy().flatten()
                best_f_temp = torch.tensor(-temp_objectives.min(), dtype=dtype, device=device)
            
            acq_func_temp = get_acquisition_function(
                gp_obj_temp, best_f_temp,
                acq_type=ACQUISITION_FUNCTION,
                beta=UCB_BETA
            )
            
            # Optimize to get next candidate (with discrete constraint)
            new_candidate, new_acq_value = optimize_acqf_mixed(
                acq_function=acq_func_temp,
                bounds=bounds_tensor,
                q=1,
                num_restarts=N_RESTARTS,
                raw_samples=RAW_SAMPLES,
                fixed_features_list=fixed_features_list,
            )
            
            all_candidates.append(new_candidate)
            all_acq_values.append(new_acq_value)
            
            print(f"[BO] Selected point {i+1}/{BATCH_SIZE} (sequential greedy)")
        
        candidates = torch.cat(all_candidates, dim=0)
        acq_values = torch.stack(all_acq_values)
        
    except Exception as e:
        print(f"[BO] Sequential acquisition optimization failed: {e}")
        print("[BO] Falling back to random sampling...")
        from torch.quasirandom import SobolEngine
        sobol_fallback = SobolEngine(dimension=train_X.shape[-1], scramble=True)
        random_samples = sobol_fallback.draw(BATCH_SIZE).to(dtype=dtype, device=device)
        candidates = bounds_tensor[0] + (bounds_tensor[1] - bounds_tensor[0]) * random_samples
        acq_values = torch.zeros(BATCH_SIZE)

# Predict outcomes for new candidates (for information only)
print(f"\n[BO] Generated {candidates.shape[0]} new candidate experiments")

with torch.no_grad():
    pred_w = gp_w.posterior(candidates).mean.cpu().numpy().flatten()
    pred_h = gp_h.posterior(candidates).mean.cpu().numpy().flatten()
    pred_d = gp_d.posterior(candidates).mean.cpu().numpy().flatten()
    pred_w_std = gp_w.posterior(candidates).variance.sqrt().cpu().numpy().flatten()
    pred_h_std = gp_h.posterior(candidates).variance.sqrt().cpu().numpy().flatten()
    pred_d_std = gp_d.posterior(candidates).variance.sqrt().cpu().numpy().flatten()

# Compute AR and DR with uncertainty propagation
print(f"[BO] Computing AR and DR uncertainties via Monte Carlo sampling...")
pred_ar, pred_ar_std, pred_dr, pred_dr_std = predict_derived_with_uncertainty(
    gp_w, gp_h, gp_d, candidates, n_samples=1000
)

pred_obj = compute_objective(pred_w, pred_h, pred_d)
# Use MC-sampled pred_dr and pred_ar so that predicted_feasible is consistent
# with the predicted_DR / predicted_AR values written to the experiment sheet.
# (E[X/Y] ≠ E[X]/E[Y], so recomputing from posterior means can disagree with
# the MC means and produce false-infeasible labels.)
pred_feasible = (pred_dr >= 0.2) & (pred_dr <= 0.3) & (pred_ar < 3.0)

# Handle acquisition values properly
# For batch methods (qEI, qUCB): single joint value for entire batch
# For sequential methods (EI, UCB, PI): individual values per point
if ACQUISITION_FUNCTION in ['qEI', 'qUCB']:
    print(f"[BO] Computing individual acquisition values for interpretability...")
    # The joint acquisition value
    joint_acq_value = acq_values.item() if acq_values.numel() == 1 else acq_values.cpu().detach().numpy()

    # Compute individual acquisition values for ranking/interpretation
    # Use non-batch version of the acquisition function
    individual_acq_values = []
    non_batch_acq_type = 'UCB' if ACQUISITION_FUNCTION == 'qUCB' else 'EI'
    acq_func_individual = get_acquisition_function(
        gp_obj, best_f_tensor,
        acq_type=non_batch_acq_type,
        beta=UCB_BETA
    )

    for i in range(len(candidates)):
        candidate_single = candidates[i:i+1]
        with torch.no_grad():
            acq_val = acq_func_individual(candidate_single.unsqueeze(1))
            individual_acq_values.append(acq_val.item())

    individual_acq_values = np.array(individual_acq_values)
    print(f"[BO] Joint acquisition value: {joint_acq_value:.6f}")
    print(f"[BO] Individual values range: [{individual_acq_values.min():.6f}, {individual_acq_values.max():.6f}]")
else:
    # Sequential methods already have individual values
    individual_acq_values = acq_values.cpu().detach().numpy().flatten()
    joint_acq_value = None
    print(f"[BO] Individual acquisition values range: [{individual_acq_values.min():.6f}, {individual_acq_values.max():.6f}]")


# Validate discrete variable values
X_candidates_original = X_scaler.inverse_transform(candidates.cpu().numpy())
discrete_vals = X_candidates_original[:, discrete_var_idx]
print(f"\n[Mixed-Var] Discrete variable values in candidates:")
for val in DISCRETE_VAR_VALUES:
    count = np.sum(np.abs(discrete_vals - val) < 0.01)
    print(f"  {val}: {count} candidates")

# Create experiment sheet

experiment_df = pd.DataFrame(X_candidates_original, columns=feature_names)
experiment_df['predicted_w'] = pred_w
experiment_df['predicted_w_std'] = pred_w_std
experiment_df['predicted_h'] = pred_h
experiment_df['predicted_h_std'] = pred_h_std
experiment_df['predicted_d'] = pred_d
experiment_df['predicted_d_std'] = pred_d_std
experiment_df['predicted_AR'] = pred_ar
experiment_df['predicted_AR_std'] = pred_ar_std
experiment_df['predicted_DR'] = pred_dr
experiment_df['predicted_DR_std'] = pred_dr_std
experiment_df['predicted_feasible'] = pred_feasible
experiment_df['predicted_objective'] = pred_obj
experiment_df['acquisition_value'] = individual_acq_values
if joint_acq_value is not None:
    experiment_df['joint_acquisition_value'] = joint_acq_value

# Add empty columns for experimental results
experiment_df[TARGET_W_COL] = np.nan
experiment_df[TARGET_H_COL] = np.nan
experiment_df[TARGET_D_COL] = np.nan
experiment_df['actual_DR'] = np.nan
experiment_df['actual_AR'] = np.nan
experiment_df['notes'] = ''

# Round numeric columns to 2 decimal places
numeric_cols = experiment_df.select_dtypes(include=[np.number]).columns
experiment_df[numeric_cols] = experiment_df[numeric_cols].round(4)

# Sort experiments: feasible first (by DR std), then infeasible (by DR std)
experiment_df = experiment_df.sort_values(
    by=['predicted_feasible', 'predicted_DR_std'],
    ascending=[False, True]  # False = feasible first (True > False), True = lowest DR std first
).reset_index(drop=True)

# Save experiment sheet
experiment_path = os.path.join(out_dir, f"experiments_iteration_{ITERATION_NUMBER:02d}_{ACQUISITION_FUNCTION}.csv")
experiment_df.to_csv(experiment_path, index=False)

print(f"\n[BO] Saved experiment sheet to: {experiment_path}")
print(f"[BO] Predicted DR range: [{pred_dr.min():.4f}, {pred_dr.max():.4f}]")
print(f"[BO] Predicted feasible: {pred_feasible.sum()}/{len(pred_feasible)}")

print("\n" + "="*60)
print("NEXT STEPS:")
print("="*60)
print(f"1. Run the {BATCH_SIZE} experiments specified in:")
print(f"   {experiment_path}")
print(f"2. Fill in the actual measured values for {TARGET_W_COL}, {TARGET_H_COL}, {TARGET_D_COL}")
print(f"3. Set FIRST_RUN = False (if not already)")
print(f"4. Set ITERATION_NUMBER = {ITERATION_NUMBER + 1}")
print(f"5. Re-run this notebook - previous iterations will be loaded automatically")
print("="*60)

# Visualize proposed experiments with BO progress context
num_plots = 4 if len(bo_history['iteration']) > 0 else 2
fig = plt.figure(figsize=(18, 10) if num_plots == 4 else (14, 5))

if num_plots == 4:
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
else:
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)

# Plot 1: Proposed experiments in DR-AR space
colors = ['green' if f else 'red' for f in pred_feasible]
ax1.scatter(pred_ar, pred_dr, c=colors, s=200, alpha=0.7, edgecolors='black', linewidth=2)
ax1.axhline(y=TARGET_DR, color='blue', linestyle='--', linewidth=2, alpha=0.7, label=f'Target DR={TARGET_DR}')
for i, (ar, dr) in enumerate(zip(pred_ar, pred_dr)):
    ax1.annotate(f'{i+1}', (ar, dr), ha='center', va='center', fontweight='bold', fontsize=10)
ax1.set_xlabel('Predicted AR (w/h)', fontsize=12)
ax1.set_ylabel('Predicted DR (d/(d+h))', fontsize=12)
ax1.set_title(f'Proposed Experiments - Iteration {ITERATION_NUMBER}', fontsize=13, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Acquisition function values
ax2.barh(range(len(experiment_df)), experiment_df['acquisition_value'], color='steelblue', alpha=0.7, edgecolor='black')
ax2.set_yticks(range(len(experiment_df)))
ax2.set_yticklabels([f'Exp {i+1}' for i in range(len(experiment_df))])
ax2.set_xlabel(f'{ACQUISITION_FUNCTION} Value', fontsize=12)
ax2.set_title('Acquisition Function Values', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='x')

# Plot 3 & 4: BO progress (if available)
if num_plots == 4:
    # Plot 3: DR-AR space exploration over all iterations
    # bo_history now includes iteration 0 (original data), so just use it directly
    bo_df_temp = pd.DataFrame({
        'iteration': bo_history['iteration'],
        'dr': bo_history['dr'],
        'ar': bo_history['ar'],
        'feasible': bo_history['feasible']
    })

    # Show all previous iterations
    iterations_unique = sorted(bo_df_temp['iteration'].unique())

    # Plot historical points with color gradient
    scatter = ax3.scatter(
        bo_df_temp['ar'], bo_df_temp['dr'],
        c=bo_df_temp['iteration'], cmap='viridis',
        s=80, alpha=0.6, edgecolors='black', linewidth=1
    )

    # Highlight feasible solutions
    feasible_mask = bo_df_temp['feasible'].values
    if feasible_mask.sum() > 0:
        ax3.scatter(
            bo_df_temp.loc[feasible_mask, 'ar'],
            bo_df_temp.loc[feasible_mask, 'dr'],
            marker='*', s=250, c='gold', edgecolors='red',
            linewidth=2, label='Feasible', zorder=5
        )

    # Add proposed experiments
    ax3.scatter(pred_ar, pred_dr, c='red', s=200, alpha=0.9, marker='^',
               edgecolors='black', linewidth=2, label=f'Proposed (Iter {ITERATION_NUMBER})', zorder=6)

    ax3.axhline(y=TARGET_DR, color='blue', linestyle='--', linewidth=2, alpha=0.7)
    ax3.set_xlabel('AR (w/h)', fontsize=12)
    ax3.set_ylabel('DR (d/(d+h))', fontsize=12)
    ax3.set_title('BO Exploration in DR-AR Space', fontsize=13, fontweight='bold')
    cbar = plt.colorbar(scatter, ax=ax3)
    cbar.set_label('BO Iteration', fontsize=10)
    ax3.legend(loc='best', fontsize=9)
    ax3.grid(True, alpha=0.3)

    # Plot 4: Best objective over iterations
    iterations_plot = sorted(bo_df_temp['iteration'].unique())
    best_per_iter = []
    feasible_per_iter = []

    for it in iterations_plot:
        mask_it = bo_df_temp['iteration'] <= it
        best_per_iter.append(bo_df_temp.loc[mask_it, 'iteration'].map(
            lambda x: bo_history['objective'][bo_history['iteration'].index(x)]
        ).min() if mask_it.sum() > 0 else np.inf)
        feasible_per_iter.append(bo_df_temp.loc[mask_it & (bo_df_temp['feasible'] == True)].shape[0])

    # Get actual best objectives correctly
    best_per_iter = []
    for it in iterations_plot:
        objectives_up_to_it = [bo_history['objective'][i] for i, iter_val in enumerate(bo_history['iteration']) if iter_val <= it]
        best_per_iter.append(min(objectives_up_to_it) if objectives_up_to_it else np.inf)

    ax4_twin = ax4.twinx()

    line1 = ax4.plot(iterations_plot, best_per_iter, 'b-', linewidth=2.5, marker='o', markersize=8,
                     label='Best Objective', zorder=3)
    ax4.set_xlabel('BO Iteration', fontsize=12)
    ax4.set_ylabel('Best Objective Value', fontsize=12, color='b')
    ax4.tick_params(axis='y', labelcolor='b')
    ax4.grid(True, alpha=0.3)

    # Bar plot for feasible counts
    bars = ax4_twin.bar(iterations_plot, feasible_per_iter, alpha=0.3, color='green',
                        edgecolor='darkgreen', linewidth=1.5, label='Cumulative Feasible', zorder=2)
    ax4_twin.set_ylabel('Cumulative Feasible Solutions', fontsize=12, color='green')
    ax4_twin.tick_params(axis='y', labelcolor='green')

    ax4.set_title('BO Convergence Progress', fontsize=13, fontweight='bold')

    # Combined legend
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=9)

plt.suptitle(f'Proposed Experiments & BO Progress - Iteration {ITERATION_NUMBER}',
            fontsize=15, fontweight='bold', y=0.995)
plt.tight_layout()
plot_path = os.path.join(plots_dir, "02_proposed_experiments_and_progress.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[Plots] Saved: {os.path.basename(plot_path)}")

# Display experiment parameters
print("\n=== Proposed Experiments ===")
display_cols = [col for col in feature_names if col in experiment_df.columns][:5]  # Show first 5 features
display_cols += ['predicted_DR', 'predicted_DR_std', 'predicted_AR', 'predicted_AR_std', 'predicted_feasible', 'acquisition_value']
print(experiment_df[display_cols].to_string())

# ============================================
# 3D PCA Visualization of Design Space
# ============================================
print("\n[Viz] Creating 3D PCA visualization of design space exploration...")

# Prepare data for PCA
# Combine: BO history (includes iteration 0 = original data) + new candidates
all_X_scaled = []
all_labels = []
all_iterations = []
all_values = []  # Actual objective values or predicted
all_evaluated = []  # True if evaluated, False if predicted
all_feasible = []

# Add all BO history points (includes iteration 0 which is the original Filtered3.csv data)
if len(bo_history['iteration']) > 0:
    for i, it in enumerate(bo_history['iteration']):
        all_X_scaled.append(np.array(bo_history['X'][i]).reshape(1, -1))
        all_labels.append(f'Iter {it}')
        all_iterations.append(it)
        all_values.append(bo_history['objective'][i])
        all_evaluated.append(True)
        all_feasible.append(bo_history['feasible'][i])

# Add new candidates (current iteration - not yet evaluated)
all_X_scaled.append(candidates.cpu().numpy())
candidates_size = len(candidates)
all_labels.extend([f'Proposed (Iter {ITERATION_NUMBER})'] * candidates_size)
all_iterations.extend([ITERATION_NUMBER] * candidates_size)
# Ensure pred_obj is 1D and flatten if needed
pred_obj = np.asarray(pred_obj).flatten()
# Ensure pred_obj matches candidates length
if len(pred_obj) != candidates_size:
    print(f"[WARNING] pred_obj length {len(pred_obj)} != candidates length {candidates_size}")
    pred_obj = pred_obj[:candidates_size] if len(pred_obj) > candidates_size else np.pad(pred_obj, (0, candidates_size - len(pred_obj)), mode='edge')
all_values.extend(pred_obj.tolist())
all_evaluated.extend([False] * candidates_size)
# Ensure pred_feasible is 1D and flatten if needed
pred_feasible = np.asarray(pred_feasible).flatten()
# Ensure pred_feasible matches candidates length
if len(pred_feasible) != candidates_size:
    print(f"[WARNING] pred_feasible length {len(pred_feasible)} != candidates length {candidates_size}")
    pred_feasible = pred_feasible[:candidates_size] if len(pred_feasible) > candidates_size else np.pad(pred_feasible, (0, candidates_size - len(pred_feasible)), mode='constant', constant_values=False)
all_feasible.extend(pred_feasible.tolist())

# Concatenate all data
all_X_scaled_combined = np.vstack(all_X_scaled)
all_iterations = np.array(all_iterations)
all_values = np.array(all_values)
all_evaluated = np.array(all_evaluated)
all_feasible = np.array(all_feasible)

# Debug: Check for dimension mismatches
print(f"[DEBUG] all_X_scaled_combined shape: {all_X_scaled_combined.shape}")
print(f"[DEBUG] all_iterations length: {len(all_iterations)}")
print(f"[DEBUG] all_values length: {len(all_values)}")
print(f"[DEBUG] all_evaluated length: {len(all_evaluated)}")
print(f"[DEBUG] all_feasible length: {len(all_feasible)}")

# Ensure all arrays have the same length as all_X_scaled_combined
expected_length = len(all_X_scaled_combined)
if len(all_values) != expected_length:
    print(f"[WARNING] all_values length mismatch! Expected {expected_length}, got {len(all_values)}")
    # Truncate or pad to match
    if len(all_values) > expected_length:
        all_values = all_values[:expected_length]
    else:
        # Pad with zeros or mean value
        all_values = np.pad(all_values, (0, expected_length - len(all_values)), mode='constant', constant_values=np.mean(all_values))

if len(all_evaluated) != expected_length:
    print(f"[WARNING] all_evaluated length mismatch! Expected {expected_length}, got {len(all_evaluated)}")
    if len(all_evaluated) > expected_length:
        all_evaluated = all_evaluated[:expected_length]
    else:
        all_evaluated = np.pad(all_evaluated, (0, expected_length - len(all_evaluated)), mode='constant', constant_values=False)

if len(all_feasible) != expected_length:
    print(f"[WARNING] all_feasible length mismatch! Expected {expected_length}, got {len(all_feasible)}")
    if len(all_feasible) > expected_length:
        all_feasible = all_feasible[:expected_length]
    else:
        all_feasible = np.pad(all_feasible, (0, expected_length - len(all_feasible)), mode='constant', constant_values=False)

print(f"[PCA] Total points: {len(all_X_scaled_combined)}")
print(f"[PCA] Evaluated: {all_evaluated.sum()}, Predicted: {(~all_evaluated).sum()}")

# Fit PCA
pca = PCA(n_components=3)
X_pca = pca.fit_transform(all_X_scaled_combined)

print(f"[PCA] Explained variance: {pca.explained_variance_ratio_}")
print(f"[PCA] Total variance explained: {pca.explained_variance_ratio_.sum():.2%}")

# Create 3D visualization
fig = plt.figure(figsize=(18, 6))

# Plot 1: Colored by iteration
ax1 = fig.add_subplot(131, projection='3d')

# Separate original (iter 0), BO history (iter 1+), and proposed
mask_original = all_iterations == 0
mask_bo = (all_iterations >= 1) & (all_iterations < ITERATION_NUMBER)
mask_proposed = all_iterations == ITERATION_NUMBER

# Plot original data (iteration 0)
if mask_original.sum() > 0:
    scatter1 = ax1.scatter(X_pca[mask_original, 0], X_pca[mask_original, 1], X_pca[mask_original, 2],
                          c='lightgray', s=30, alpha=0.4, marker='o', label='Iter 0 (Original)', edgecolors='black', linewidth=0.5)

# Plot BO history with color gradient (iterations 1+)
if mask_bo.sum() > 0:
    scatter2 = ax1.scatter(X_pca[mask_bo, 0], X_pca[mask_bo, 1], X_pca[mask_bo, 2],
                          c=all_iterations[mask_bo], cmap='viridis', s=100, alpha=0.7, marker='o',
                          edgecolors='black', linewidth=1.5, label='BO Evaluated')
    cbar1 = plt.colorbar(scatter2, ax=ax1, shrink=0.5, pad=0.1)
    cbar1.set_label('BO Iteration', fontsize=9)

# Plot proposed experiments
if mask_proposed.sum() > 0:
    scatter3 = ax1.scatter(X_pca[mask_proposed, 0], X_pca[mask_proposed, 1], X_pca[mask_proposed, 2],
                          c='red', s=150, alpha=0.9, marker='*', edgecolors='black', linewidth=2,
                          label=f'Proposed (Iter {ITERATION_NUMBER})')

ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=10)
ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=10)
ax1.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.1%})', fontsize=10)
ax1.set_title('Design Space by Iteration', fontsize=12, fontweight='bold')
ax1.legend(loc='upper left', fontsize=8)
ax1.view_init(elev=20, azim=45)

# Plot 2: Colored by objective value (evaluated vs predicted)
ax2 = fig.add_subplot(132, projection='3d')

# Plot evaluated points
mask_eval = all_evaluated
if mask_eval.sum() > 0:
    scatter4 = ax2.scatter(X_pca[mask_eval, 0], X_pca[mask_eval, 1], X_pca[mask_eval, 2],
                          c=all_values[mask_eval], cmap='RdYlGn_r', s=80, alpha=0.7, marker='o',
                          edgecolors='black', linewidth=1, vmin=all_values.min(), vmax=all_values.max(),
                          label='Evaluated')
    cbar2 = plt.colorbar(scatter4, ax=ax2, shrink=0.5, pad=0.1)
    cbar2.set_label('Objective Value', fontsize=9)

# Plot predicted points (proposed)
mask_pred = ~all_evaluated
if mask_pred.sum() > 0:
    scatter5 = ax2.scatter(X_pca[mask_pred, 0], X_pca[mask_pred, 1], X_pca[mask_pred, 2],
                          c=all_values[mask_pred], cmap='RdYlGn_r', s=150, alpha=0.9, marker='*',
                          edgecolors='blue', linewidth=2, vmin=all_values.min(), vmax=all_values.max(),
                          label='Predicted')

ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=10)
ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=10)
ax2.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.1%})', fontsize=10)
ax2.set_title('Design Space by Objective Value', fontsize=12, fontweight='bold')
ax2.legend(loc='upper left', fontsize=8)
ax2.view_init(elev=20, azim=45)

# Plot 3: Colored by feasibility
ax3 = fig.add_subplot(133, projection='3d')

# Plot infeasible
mask_infeas = ~all_feasible
if mask_infeas.sum() > 0:
    ax3.scatter(X_pca[mask_infeas, 0], X_pca[mask_infeas, 1], X_pca[mask_infeas, 2],
               c='red', s=50, alpha=0.3, marker='x', label='Infeasible')

# Plot feasible evaluated
mask_feas_eval = all_feasible & all_evaluated
if mask_feas_eval.sum() > 0:
    ax3.scatter(X_pca[mask_feas_eval, 0], X_pca[mask_feas_eval, 1], X_pca[mask_feas_eval, 2],
               c='green', s=80, alpha=0.7, marker='o', edgecolors='black', linewidth=1,
               label='Feasible (Evaluated)')

# Plot feasible predicted
mask_feas_pred = all_feasible & (~all_evaluated)
if mask_feas_pred.sum() > 0:
    ax3.scatter(X_pca[mask_feas_pred, 0], X_pca[mask_feas_pred, 1], X_pca[mask_feas_pred, 2],
               c='limegreen', s=150, alpha=0.9, marker='*', edgecolors='black', linewidth=2,
               label='Feasible (Predicted)')

ax3.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=10)
ax3.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=10)
ax3.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.1%})', fontsize=10)
ax3.set_title('Design Space by Feasibility', fontsize=12, fontweight='bold')
ax3.legend(loc='upper left', fontsize=8)
ax3.view_init(elev=20, azim=45)

plt.suptitle(f'3D PCA Visualization of Design Space - Iteration {ITERATION_NUMBER}',
            fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()
plot_path = os.path.join(plots_dir, "15_pca_3d_exploration.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[Plots] Saved: {os.path.basename(plot_path)}")

# Additional 2D projections for better visibility
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Define 2D projection pairs
projections = [
    (0, 1, 'PC1', 'PC2'),
    (0, 2, 'PC1', 'PC3'),
    (1, 2, 'PC2', 'PC3')
]

# Row 1: Colored by iteration
for idx, (pc_x, pc_y, label_x, label_y) in enumerate(projections):
    ax = axes[0, idx]

    # Original data
    if mask_original.sum() > 0:
        ax.scatter(X_pca[mask_original, pc_x], X_pca[mask_original, pc_y],
                  c='lightgray', s=20, alpha=0.4, marker='o', edgecolors='black', linewidth=0.5)

    # BO history
    if mask_bo.sum() > 0:
        scatter = ax.scatter(X_pca[mask_bo, pc_x], X_pca[mask_bo, pc_y],
                           c=all_iterations[mask_bo], cmap='viridis', s=60, alpha=0.7,
                           edgecolors='black', linewidth=1)
        if idx == 2:  # Only add colorbar to last plot
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('BO Iteration', fontsize=9)

    # Proposed
    if mask_proposed.sum() > 0:
        ax.scatter(X_pca[mask_proposed, pc_x], X_pca[mask_proposed, pc_y],
                  c='red', s=100, alpha=0.9, marker='*', edgecolors='black', linewidth=2)

    ax.set_xlabel(f'{label_x} ({pca.explained_variance_ratio_[pc_x]:.1%})', fontsize=10)
    ax.set_ylabel(f'{label_y} ({pca.explained_variance_ratio_[pc_y]:.1%})', fontsize=10)
    ax.set_title(f'{label_x} vs {label_y} - By Iteration', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)

# Row 2: Colored by objective value
for idx, (pc_x, pc_y, label_x, label_y) in enumerate(projections):
    ax = axes[1, idx]

    # Evaluated
    if mask_eval.sum() > 0:
        scatter = ax.scatter(X_pca[mask_eval, pc_x], X_pca[mask_eval, pc_y],
                           c=all_values[mask_eval], cmap='RdYlGn_r', s=50, alpha=0.7,
                           edgecolors='black', linewidth=0.5, vmin=all_values.min(), vmax=all_values.max())
        if idx == 2:  # Only add colorbar to last plot
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Objective Value', fontsize=9)

    # Predicted
    if mask_pred.sum() > 0:
        ax.scatter(X_pca[mask_pred, pc_x], X_pca[mask_pred, pc_y],
                  c=all_values[mask_pred], cmap='RdYlGn_r', s=100, alpha=0.9, marker='*',
                  edgecolors='blue', linewidth=2, vmin=all_values.min(), vmax=all_values.max())

    ax.set_xlabel(f'{label_x} ({pca.explained_variance_ratio_[pc_x]:.1%})', fontsize=10)
    ax.set_ylabel(f'{label_y} ({pca.explained_variance_ratio_[pc_y]:.1%})', fontsize=10)
    ax.set_title(f'{label_x} vs {label_y} - By Objective', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)

plt.suptitle(f'2D PCA Projections - Iteration {ITERATION_NUMBER}',
            fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plot_path = os.path.join(plots_dir, "16_pca_2d_projections.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[Plots] Saved: {os.path.basename(plot_path)}")

# ============================================
# Feasibility Analysis by Iteration
# ============================================
print("\n[Viz] Creating feasibility analysis across iterations...")

# Collect feasibility data by iteration
feasibility_data = []

# BO history (evaluated iterations - includes iteration 0 which is original data)
if len(bo_history['iteration']) > 0:
    iterations_bo = sorted(set(bo_history['iteration']))
    for iter_num in iterations_bo:
        iter_mask = [i for i, it in enumerate(bo_history['iteration']) if it == iter_num]
        iter_feasible = [bo_history['feasible'][i] for i in iter_mask]

        feasibility_data.append({
            'iteration': f'Iter {iter_num}',
            'iteration_num': iter_num,
            'total': len(iter_feasible),
            'feasible': sum(iter_feasible),
            'infeasible': len(iter_feasible) - sum(iter_feasible),
            'feasible_rate': sum(iter_feasible) / len(iter_feasible) * 100 if len(iter_feasible) > 0 else 0,
            'type': 'evaluated',
            'is_evaluated': True
        })

# Current iteration (predicted)
feasibility_data.append({
    'iteration': f'Iter {ITERATION_NUMBER}\n(Predicted)',
    'iteration_num': ITERATION_NUMBER,
    'total': len(pred_feasible),
    'feasible': pred_feasible.sum(),
    'infeasible': (~pred_feasible).sum(),
    'feasible_rate': pred_feasible.sum() / len(pred_feasible) * 100,
    'type': 'predicted',
    'is_evaluated': False
})

feasibility_df = pd.DataFrame(feasibility_data)

print(f"[Feasibility] Tracking {len(feasibility_df)} iterations (including predictions)")

# Create comprehensive feasibility visualization
fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.3)

# Plot 1: Stacked bar chart - Feasible vs Infeasible
ax1 = fig.add_subplot(gs[0, :])

x_pos = np.arange(len(feasibility_df))
bar_width = 0.7

# Create bars
bars_feasible = ax1.bar(x_pos, feasibility_df['feasible'], bar_width,
                        label='Feasible', color='green', alpha=0.7, edgecolor='black', linewidth=1.5)
bars_infeasible = ax1.bar(x_pos, feasibility_df['infeasible'], bar_width,
                          bottom=feasibility_df['feasible'],
                          label='Infeasible', color='red', alpha=0.7, edgecolor='black', linewidth=1.5)

# Distinguish evaluated vs predicted with hatching
for i, row in feasibility_df.iterrows():
    if not row['is_evaluated']:
        # Add hatching to predicted iteration
        bars_feasible[i].set_hatch('///')
        bars_infeasible[i].set_hatch('///')
        bars_feasible[i].set_edgecolor('blue')
        bars_infeasible[i].set_edgecolor('blue')
        bars_feasible[i].set_linewidth(3)
        bars_infeasible[i].set_linewidth(3)

# Add count labels on bars
for i, row in feasibility_df.iterrows():
    # Feasible count
    if row['feasible'] > 0:
        ax1.text(i, row['feasible']/2, f"{int(row['feasible'])}",
                ha='center', va='center', fontweight='bold', fontsize=10, color='white')
    # Infeasible count
    if row['infeasible'] > 0:
        ax1.text(i, row['feasible'] + row['infeasible']/2, f"{int(row['infeasible'])}",
                ha='center', va='center', fontweight='bold', fontsize=10, color='white')

ax1.set_xlabel('Iteration', fontsize=13, fontweight='bold')
ax1.set_ylabel('Number of Experiments', fontsize=13, fontweight='bold')
ax1.set_title('Feasibility Distribution by Iteration', fontsize=14, fontweight='bold')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(feasibility_df['iteration'], rotation=45, ha='right')
ax1.legend(loc='upper left', fontsize=11)
ax1.grid(True, alpha=0.3, axis='y')

# Add text annotation for predicted
ax1.text(0.98, 0.97, 'Hatched bars = Predicted',
        transform=ax1.transAxes, fontsize=10, va='top', ha='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# Plot 2: Feasibility rate over iterations
ax2 = fig.add_subplot(gs[1, 0])

# Separate evaluated and predicted
eval_mask = feasibility_df['is_evaluated']
eval_df = feasibility_df[eval_mask].copy()
pred_df = feasibility_df[~eval_mask].copy()

# Plot evaluated as line
if len(eval_df) > 0:
    ax2.plot(range(len(eval_df)), eval_df['feasible_rate'], 'o-',
            linewidth=3, markersize=10, color='blue', label='Evaluated', zorder=3)

    # Add values on points
    for i, row in enumerate(eval_df.itertuples()):
        ax2.text(i, row.feasible_rate + 2, f'{row.feasible_rate:.1f}%',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

# Plot predicted as separate point
if len(pred_df) > 0:
    pred_x = len(eval_df)
    ax2.plot([pred_x], pred_df['feasible_rate'].values, 's',
            markersize=15, color='orange', markeredgecolor='blue', markeredgewidth=3,
            label='Predicted', zorder=4)
    ax2.text(pred_x, pred_df['feasible_rate'].values[0] + 2,
            f'{pred_df["feasible_rate"].values[0]:.1f}%',
            ha='center', va='bottom', fontsize=9, fontweight='bold', color='blue')

ax2.axhline(y=50, color='gray', linestyle='--', linewidth=2, alpha=0.5, label='50% Threshold')
ax2.set_xlabel('Iteration Order', fontsize=12, fontweight='bold')
ax2.set_ylabel('Feasibility Rate (%)', fontsize=12, fontweight='bold')
ax2.set_title('Feasibility Rate Evolution', fontsize=13, fontweight='bold')
ax2.set_ylim(-5, 105)
ax2.set_xticks(range(len(feasibility_df)))
ax2.set_xticklabels(feasibility_df['iteration'], rotation=45, ha='right', fontsize=9)
ax2.legend(loc='best', fontsize=10)
ax2.grid(True, alpha=0.3)

# Plot 3: Cumulative feasible solutions found
ax3 = fig.add_subplot(gs[1, 1])

cumulative_feasible = []
cumulative_total = []
running_feasible = 0
running_total = 0

for _, row in eval_df.iterrows():
    running_feasible += row['feasible']
    running_total += row['total']
    cumulative_feasible.append(running_feasible)
    cumulative_total.append(running_total)

if len(cumulative_feasible) > 0:
    x_range = range(len(cumulative_feasible))

    # Bar for cumulative feasible
    bars = ax3.bar(x_range, cumulative_feasible, color='green', alpha=0.7,
                   edgecolor='black', linewidth=1.5, label='Cumulative Feasible')

    # Line for cumulative total
    ax3.plot(x_range, cumulative_total, 'ro-', linewidth=2.5, markersize=8,
            label='Cumulative Total', zorder=3)

    # Add value labels
    for i, (feas, tot) in enumerate(zip(cumulative_feasible, cumulative_total)):
        ax3.text(i, feas/2, f'{feas}', ha='center', va='center',
                fontweight='bold', fontsize=10, color='white')
        ax3.text(i, tot + max(cumulative_total)*0.02, f'{tot}',
                ha='center', va='bottom', fontsize=9, fontweight='bold', color='red')

ax3.set_xlabel('Iteration Order', fontsize=12, fontweight='bold')
ax3.set_ylabel('Cumulative Count', fontsize=12, fontweight='bold')
ax3.set_title('Cumulative Feasible Solutions Found', fontsize=13, fontweight='bold')
ax3.set_xticks(range(len(eval_df)))
ax3.set_xticklabels(eval_df['iteration'], rotation=45, ha='right', fontsize=9)
ax3.legend(loc='upper left', fontsize=10)
ax3.grid(True, alpha=0.3, axis='y')

# Plot 4: Comparison table
ax4 = fig.add_subplot(gs[2, :])
ax4.axis('tight')
ax4.axis('off')

# Create summary table
table_data = []
for _, row in feasibility_df.iterrows():
    status = '✓ Evaluated' if row['is_evaluated'] else '⚠ Predicted'
    table_data.append([
        row['iteration'],
        status,
        int(row['total']),
        int(row['feasible']),
        int(row['infeasible']),
        f"{row['feasible_rate']:.1f}%"
    ])

table = ax4.table(cellText=table_data,
                 colLabels=['Iteration', 'Status', 'Total', 'Feasible', 'Infeasible', 'Feasibility Rate'],
                 cellLoc='center',
                 loc='center',
                 colWidths=[0.15, 0.15, 0.12, 0.12, 0.12, 0.15])

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2.5)

# Color header
for i in range(6):
    table[(0, i)].set_facecolor('#4CAF50')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Color rows
for i in range(1, len(table_data) + 1):
    if 'Predicted' in table_data[i-1][1]:
        color = '#FFF3CD'  # Light yellow for predicted
    else:
        color = '#E8F5E9' if i % 2 == 0 else 'white'

    for j in range(6):
        table[(i, j)].set_facecolor(color)
        if j == 1:  # Status column
            if 'Predicted' in table_data[i-1][1]:
                table[(i, j)].set_text_props(color='orange', weight='bold')
            else:
                table[(i, j)].set_text_props(color='green', weight='bold')

ax4.set_title('Feasibility Summary Table', fontsize=14, fontweight='bold', pad=20)

plt.suptitle(f'Feasibility Analysis - Through Iteration {ITERATION_NUMBER}',
            fontsize=16, fontweight='bold', y=0.995)

plot_path = os.path.join(plots_dir, "17_feasibility_analysis.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[Plots] Saved: {os.path.basename(plot_path)}")

# Additional plot: Mixture/Pie charts by iteration
fig, axes = plt.subplots(1, len(feasibility_df), figsize=(4*len(feasibility_df), 5))
if len(feasibility_df) == 1:
    axes = [axes]

for idx, (ax, row) in enumerate(zip(axes, feasibility_df.itertuples())):
    sizes = [row.feasible, row.infeasible]
    colors = ['green', 'red']
    explode = (0.05, 0) if row.feasible > 0 else (0, 0.05)

    wedges, texts, autotexts = ax.pie(sizes, explode=explode, labels=['Feasible', 'Infeasible'],
                                       colors=colors, autopct='%1.1f%%', startangle=90,
                                       textprops={'fontsize': 11, 'weight': 'bold'},
                                       wedgeprops={'edgecolor': 'black', 'linewidth': 2})

    # Make percentage text white for visibility
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontsize(12)
        autotext.set_weight('bold')

    # Add border for predicted
    if not row.is_evaluated:
        for wedge in wedges:
            wedge.set_edgecolor('blue')
            wedge.set_linewidth(4)

    title_text = row.iteration
    if not row.is_evaluated:
        title_text += '\n(PREDICTED)'

    ax.set_title(title_text, fontsize=13, fontweight='bold',
                color='blue' if not row.is_evaluated else 'black')

    # Add count annotation
    ax.text(0, -1.4, f'n = {row.total}', ha='center', va='center',
           fontsize=11, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.suptitle(f'Feasibility Distribution by Iteration - Through Iteration {ITERATION_NUMBER}',
            fontsize=15, fontweight='bold', y=0.98)
plt.tight_layout()

plot_path = os.path.join(plots_dir, "18_feasibility_pie_charts.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[Plots] Saved: {os.path.basename(plot_path)}")

print(f"\n[Feasibility Summary]")
print(f"  Original dataset: {feasibility_df.iloc[0]['feasible_rate']:.1f}% feasible ({int(feasibility_df.iloc[0]['feasible'])}/{int(feasibility_df.iloc[0]['total'])})")
if len(eval_df) > 1:
    bo_eval_only = eval_df.iloc[1:]
    total_bo_feas = bo_eval_only['feasible'].sum()
    total_bo_samples = bo_eval_only['total'].sum()
    if total_bo_samples > 0:
        print(f"  BO iterations (evaluated): {total_bo_feas/total_bo_samples*100:.1f}% feasible ({int(total_bo_feas)}/{int(total_bo_samples)})")
if len(pred_df) > 0:
    print(f"  Current iteration (predicted): {pred_df.iloc[0]['feasible_rate']:.1f}% feasible ({int(pred_df.iloc[0]['feasible'])}/{int(pred_df.iloc[0]['total'])})")
print(f"  Total feasible solutions found so far: {int(eval_df['feasible'].sum())}")

# ============================================
# Performance-Style Composition Plot
# ============================================
print("\n[Viz] Creating performance-style composition plot...")

# Define outcome categories based on feasibility and objective quality
# We'll categorize experiments into performance tiers
composition_data = []

def categorize_experiments(w_vals, h_vals, d_vals, iter_name, is_evaluated):
    """Categorize experiments into performance tiers"""
    feasible = check_constraints(w_vals, h_vals, d_vals)
    objectives = compute_objective(w_vals, h_vals, d_vals)
    dr_vals = d_vals / (d_vals + h_vals + 1e-10)
    dr_error = np.abs(dr_vals - TARGET_DR)

    categories = []
    for i in range(len(w_vals)):
        if not feasible[i]:
            categories.append('Infeasible')
        else:
            # Categorize by DR error (distance from target)
            if dr_error[i] < 0.02:  # Very close to target
                categories.append('Excellent (DR±2%)')
            elif dr_error[i] < 0.05:  # Close to target
                categories.append('Good (DR±5%)')
            elif dr_error[i] < 0.10:  # Moderate
                categories.append('Fair (DR±10%)')
            else:  # Far from target
                categories.append('Poor (DR>10%)')

    return categories

# BO history (includes iteration 0 which is original data)
if len(bo_history['iteration']) > 0:
    iterations_bo = sorted(set(bo_history['iteration']))
    for iter_num in iterations_bo:
        iter_mask = [i for i, it in enumerate(bo_history['iteration']) if it == iter_num]
        iter_w = np.array([bo_history['w'][i] for i in iter_mask])
        iter_h = np.array([bo_history['h'][i] for i in iter_mask])
        iter_d = np.array([bo_history['d'][i] for i in iter_mask])

        iter_cats = categorize_experiments(iter_w, iter_h, iter_d, f'Iter {iter_num}', True)
        composition_data.append({
            'iteration': f'Iter {iter_num}',
            'iteration_num': iter_num,
            'categories': iter_cats,
            'is_evaluated': True
        })

# Current iteration (predicted)
pred_cats = categorize_experiments(pred_w, pred_h, pred_d, f'Iter {ITERATION_NUMBER}', False)
composition_data.append({
    'iteration': f'Iter {ITERATION_NUMBER}\n(Predicted)',
    'iteration_num': ITERATION_NUMBER,
    'categories': pred_cats,
    'is_evaluated': False
})

# Define category order and colors (matching Performance.png style)
category_order = [
    'Infeasible',
    'Poor (DR>10%)',
    'Fair (DR±10%)',
    'Good (DR±5%)',
    'Excellent (DR±2%)'
]

category_colors = {
    'Infeasible': '#440154',  # Dark purple (like Class 0)
    'Poor (DR>10%)': '#3b528b',  # Navy blue (like Class 1)
    'Fair (DR±10%)': '#21918c',  # Teal (like Class 2)
    'Good (DR±5%)': '#5ec962',  # Light green (like Class 3)
    'Excellent (DR±2%)': '#fde724'  # Yellow (like Class 4)
}

# Calculate proportions for each iteration
proportion_matrix = []
for data in composition_data:
    cats = data['categories']
    total = len(cats)
    proportions = []
    for cat in category_order:
        count = cats.count(cat)
        proportions.append(count / total if total > 0 else 0)
    proportion_matrix.append(proportions)

proportion_matrix = np.array(proportion_matrix).T  # Shape: (n_categories, n_iterations)

# Create the stacked bar chart
fig, ax = plt.subplots(figsize=(12, 8))

x_pos = np.arange(len(composition_data))
bar_width = 0.8

# Create stacked bars
bottom = np.zeros(len(composition_data))
bars_dict = {}

for idx, category in enumerate(category_order):
    values = proportion_matrix[idx]
    bars = ax.bar(x_pos, values, bar_width, bottom=bottom,
                  label=category, color=category_colors[category],
                  edgecolor='white', linewidth=2)
    bars_dict[category] = bars

    # Add percentage labels for segments >= 5%
    for i, val in enumerate(values):
        if val >= 0.05:  # Only show if >= 5%
            percentage = val * 100
            y_pos = bottom[i] + val / 2
            ax.text(i, y_pos, f'{percentage:.1f}%',
                   ha='center', va='center', fontweight='bold',
                   fontsize=10, color='white' if val > 0.15 else 'black')

    bottom += values

# Add hatching for predicted iteration
pred_idx = len(composition_data) - 1
for category, bars in bars_dict.items():
    bars[pred_idx].set_hatch('///')
    bars[pred_idx].set_edgecolor('blue')
    bars[pred_idx].set_linewidth(3)

# Formatting
ax.set_xlabel('Experimental Group', fontsize=14, fontweight='bold')
ax.set_ylabel('Proportion of Each Class', fontsize=14, fontweight='bold')
ax.set_title('Experiment Quality Composition Over Iteration', fontsize=16, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels([d['iteration'] for d in composition_data], fontsize=11)
ax.set_ylim(0, 1.0)
ax.set_yticks(np.arange(0, 1.1, 0.1))

# Legend
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=11,
         title='Quality Category', title_fontsize=12, frameon=True, fancybox=True)

# Add grid for easier reading
ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5)

# Add annotation for predicted
ax.text(0.02, 0.98, 'Hatched bar = Predicted', transform=ax.transAxes,
       fontsize=10, va='top', ha='left',
       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plot_path = os.path.join(plots_dir, "19_performance_composition.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[Plots] Saved: {os.path.basename(plot_path)}")

# Print composition summary
print("\n[Composition Summary]")
for i, data in enumerate(composition_data):
    print(f"\n  {data['iteration']}:")
    cats = data['categories']
    total = len(cats)
    for cat in category_order:
        count = cats.count(cat)
        if count > 0:
            pct = count / total * 100
            print(f"    {cat}: {count}/{total} ({pct:.1f}%)")

# ============================================
# Cell 10: Model Evaluation and Diagnostics
# ============================================
print("\n" + "="*60)
print("MODEL EVALUATION AND DIAGNOSTICS")
print("="*60)

# Get predictions on TRAIN split (using eval models - no leakage)
y_w_train_pred, y_w_train_std = predict_gp(gp_w_eval, train_X)
y_h_train_pred, y_h_train_std = predict_gp(gp_h_eval, train_X)
y_d_train_pred, y_d_train_std = predict_gp(gp_d_eval, train_X)

# Get predictions on TEST split (using eval models - honest holdout validation)
y_w_test_pred, y_w_test_std = predict_gp(gp_w_eval, test_X)
y_h_test_pred, y_h_test_std = predict_gp(gp_h_eval, test_X)
y_d_test_pred, y_d_test_std = predict_gp(gp_d_eval, test_X)

# True values for train/test splits
y_w_train = y_w_train
y_h_train = y_h_train
y_d_train = y_d_train

# Calculate derived AR and DR with uncertainty propagation
print("[Eval] Computing AR and DR uncertainties via Monte Carlo sampling...")
y_ar_train_pred, y_ar_train_std, y_dr_train_pred, y_dr_train_std = predict_derived_with_uncertainty(
    gp_w_eval, gp_h_eval, gp_d_eval, train_X, n_samples=1000
)
y_ar_test_pred, y_ar_test_std, y_dr_test_pred, y_dr_test_std = predict_derived_with_uncertainty(
    gp_w_eval, gp_h_eval, gp_d_eval, test_X, n_samples=1000
)

# Calculate true AR and DR for train set
y_ar_train = y_w_train / (y_h_train + 1e-10)
y_dr_train = y_d_train / (y_d_train + y_h_train + 1e-10)

# Calculate true AR and DR for test set
y_ar_test = y_w_test / (y_h_test + 1e-10)
y_dr_test = y_d_test / (y_d_test + y_h_test + 1e-10)

def _metrics(y_true, y_pred, label=""):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
    print(f"[Metrics] {label:15s} R²={r2:.4f} | MAE={mae:.4f} | RMSE={rmse:.4f} | MAPE={mape:.2f}%")
    return r2, mae, rmse, mape

print("\n=== Performance for w ===")
_metrics(y_w_train, y_w_train_pred, "Train-w")
_metrics(y_w_test, y_w_test_pred, "Test-w")

print("\n=== Performance for h ===")
_metrics(y_h_train, y_h_train_pred, "Train-h")
_metrics(y_h_test, y_h_test_pred, "Test-h")

print("\n=== Performance for d ===")
_metrics(y_d_train, y_d_train_pred, "Train-d")
_metrics(y_d_test, y_d_test_pred, "Test-d")

print("\n=== Performance for derived AR ===")
_metrics(y_ar_train, y_ar_train_pred, "Train-AR")
_metrics(y_ar_test, y_ar_test_pred, "Test-AR")

print("\n=== Performance for derived DR ===")
_metrics(y_dr_train, y_dr_train_pred, "Train-DR")
_metrics(y_dr_test, y_dr_test_pred, "Test-DR")

# ============================================
# Cell 11: Comprehensive Visualizations
# ============================================
print("\n[Viz] Creating comprehensive visualizations...")

# 1. Parity plots with uncertainty
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

for idx, (y_train, y_test, y_train_pred, y_test_pred,
          y_train_std, y_test_std, name, ax_train, ax_test) in enumerate([
    (y_w_train, y_w_test, y_w_train_pred, y_w_test_pred, y_w_train_std, y_w_test_std, 'w', axes[0,0], axes[1,0]),
    (y_h_train, y_h_test, y_h_train_pred, y_h_test_pred, y_h_train_std, y_h_test_std, 'h', axes[0,1], axes[1,1]),
    (y_d_train, y_d_test, y_d_train_pred, y_d_test_pred, y_d_train_std, y_d_test_std, 'd', axes[0,2], axes[1,2])
]):
    # Train set
    ax_train.errorbar(y_train, y_train_pred, yerr=y_train_std, fmt='o',
                      alpha=0.5, markersize=4, elinewidth=0.5, capsize=2)
    min_v = min(y_train.min(), y_train_pred.min())
    max_v = max(y_train.max(), y_train_pred.max())
    ax_train.plot([min_v, max_v], [min_v, max_v], 'r-', alpha=0.5, linewidth=2)
    r2_train = r2_score(y_train, y_train_pred)
    ax_train.text(0.05, 0.95, f'R² = {r2_train:.4f}\nn = {len(y_train)}', transform=ax_train.transAxes,
                  verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax_train.set_xlabel(f'True {name}', fontsize=10)
    ax_train.set_ylabel(f'Predicted {name}', fontsize=10)
    ax_train.set_title(f'Parity: {name} (Train Set)', fontsize=11, fontweight='bold')
    ax_train.grid(True, alpha=0.3)

    # Test set (honest holdout validation)
    ax_test.errorbar(y_test, y_test_pred, yerr=y_test_std, fmt='o',
                     alpha=0.5, markersize=4, elinewidth=0.5, capsize=2, color='green')
    min_v = min(y_test.min(), y_test_pred.min())
    max_v = max(y_test.max(), y_test_pred.max())
    ax_test.plot([min_v, max_v], [min_v, max_v], 'r-', alpha=0.5, linewidth=2)
    r2_test = r2_score(y_test, y_test_pred)
    ax_test.text(0.05, 0.95, f'R² = {r2_test:.4f}\nn = {len(y_test)}', transform=ax_test.transAxes,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    ax_test.set_xlabel(f'True {name}', fontsize=10)
    ax_test.set_ylabel(f'Predicted {name}', fontsize=10)
    ax_test.set_title(f'Parity: {name} (Test Set - Holdout)', fontsize=11, fontweight='bold')
    ax_test.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(plots_dir, "03_parity_plots.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[Plots] Saved: {os.path.basename(plot_path)}")

# 2. Residual analysis
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for idx, (y_test, y_test_pred, name, ax_res, ax_hist) in enumerate([
    (y_w_test, y_w_test_pred, 'w', axes[0,0], axes[1,0]),
    (y_h_test, y_h_test_pred, 'h', axes[0,1], axes[1,1]),
    (y_d_test, y_d_test_pred, 'd', axes[0,2], axes[1,2])
]):
    residuals = y_test - y_test_pred
    
    # Residual plot
    ax_res.scatter(y_test_pred, residuals, alpha=0.5, s=30)
    ax_res.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax_res.set_xlabel(f'Predicted {name}', fontsize=10)
    ax_res.set_ylabel('Residuals', fontsize=10)
    ax_res.set_title(f'Residual Plot: {name}', fontsize=11, fontweight='bold')
    ax_res.grid(True, alpha=0.3)
    
    # Histogram of residuals
    ax_hist.hist(residuals, bins=20, edgecolor='black', alpha=0.7)
    ax_hist.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax_hist.set_xlabel('Residuals', fontsize=10)
    ax_hist.set_ylabel('Frequency', fontsize=10)
    ax_hist.set_title(f'Residual Distribution: {name}', fontsize=11, fontweight='bold')
    ax_hist.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plot_path = os.path.join(plots_dir, "04_residual_analysis.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[Plots] Saved: {os.path.basename(plot_path)}")

# 3. Prediction intervals
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for idx, (y_test, y_test_pred, y_test_std, name, ax) in enumerate([
    (y_w_test, y_w_test_pred, y_w_test_std, 'w', axes[0]),
    (y_h_test, y_h_test_pred, y_h_test_std, 'h', axes[1]),
    (y_d_test, y_d_test_pred, y_d_test_std, 'd', axes[2])
]):
    sorted_idx = np.argsort(y_test)
    y_sorted = y_test[sorted_idx]
    pred_sorted = y_test_pred[sorted_idx]
    std_sorted = y_test_std[sorted_idx]
    
    ax.plot(y_sorted, label='True', linewidth=2)
    ax.plot(pred_sorted, label='Predicted', linewidth=2)
    ax.fill_between(range(len(y_sorted)), 
                     pred_sorted - 1.96*std_sorted, 
                     pred_sorted + 1.96*std_sorted,
                     alpha=0.3, label='95% CI')
    ax.set_xlabel('Sample Index (sorted)', fontsize=10)
    ax.set_ylabel(name, fontsize=10)
    ax.set_title(f'Prediction Intervals: {name}', fontsize=11, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(plots_dir, "05_prediction_intervals.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[Plots] Saved: {os.path.basename(plot_path)}")

# 4. Derived quantities (AR and DR) parity plots with uncertainty
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# AR Train
ax = axes[0, 0]
ax.errorbar(y_ar_train, y_ar_train_pred, yerr=y_ar_train_std, fmt='o',
            alpha=0.5, markersize=4, elinewidth=0.5, capsize=2)
min_v = min(y_ar_train.min(), y_ar_train_pred.min())
max_v = max(y_ar_train.max(), y_ar_train_pred.max())
ax.plot([min_v, max_v], [min_v, max_v], 'r-', alpha=0.5, linewidth=2)
r2_ar_train = r2_score(y_ar_train, y_ar_train_pred)
ax.text(0.05, 0.95, f'R² = {r2_ar_train:.4f}\nn = {len(y_ar_train)}', transform=ax.transAxes,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax.set_xlabel('True AR', fontsize=11)
ax.set_ylabel('Predicted AR', fontsize=11)
ax.set_title('AR Parity (Train Set)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

# AR Test
ax = axes[0, 1]
ax.errorbar(y_ar_test, y_ar_test_pred, yerr=y_ar_test_std, fmt='o',
            alpha=0.5, markersize=4, elinewidth=0.5, capsize=2, color='green')
min_v = min(y_ar_test.min(), y_ar_test_pred.min())
max_v = max(y_ar_test.max(), y_ar_test_pred.max())
ax.plot([min_v, max_v], [min_v, max_v], 'r-', alpha=0.5, linewidth=2)
r2_ar_test = r2_score(y_ar_test, y_ar_test_pred)
ax.text(0.05, 0.95, f'R² = {r2_ar_test:.4f}\nn = {len(y_ar_test)}', transform=ax.transAxes,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
ax.set_xlabel('True AR (Test)', fontsize=11)
ax.set_ylabel('Predicted AR', fontsize=11)
ax.set_title('AR Parity (Test Set - Holdout)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

# DR Train
ax = axes[1, 0]
ax.errorbar(y_dr_train, y_dr_train_pred, yerr=y_dr_train_std, fmt='o',
            alpha=0.5, markersize=4, elinewidth=0.5, capsize=2, color='purple')
min_v = min(y_dr_train.min(), y_dr_train_pred.min())
max_v = max(y_dr_train.max(), y_dr_train_pred.max())
ax.plot([min_v, max_v], [min_v, max_v], 'r-', alpha=0.5, linewidth=2)
r2_dr_train = r2_score(y_dr_train, y_dr_train_pred)
ax.text(0.05, 0.95, f'R² = {r2_dr_train:.4f}\nn = {len(y_dr_train)}', transform=ax.transAxes,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax.set_xlabel('True DR', fontsize=11)
ax.set_ylabel('Predicted DR', fontsize=11)
ax.set_title('DR Parity (Train Set)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

# DR Test
ax = axes[1, 1]
ax.errorbar(y_dr_test, y_dr_test_pred, yerr=y_dr_test_std, fmt='o',
            alpha=0.5, markersize=4, elinewidth=0.5, capsize=2, color='orange')
min_v = min(y_dr_test.min(), y_dr_test_pred.min())
max_v = max(y_dr_test.max(), y_dr_test_pred.max())
ax.plot([min_v, max_v], [min_v, max_v], 'r-', alpha=0.5, linewidth=2)
r2_dr_test = r2_score(y_dr_test, y_dr_test_pred)
ax.text(0.05, 0.95, f'R² = {r2_dr_test:.4f}', transform=ax.transAxes,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
ax.set_xlabel('True DR (Test)', fontsize=11)
ax.set_ylabel('Predicted DR', fontsize=11)
ax.set_title('DR Parity (Test) with Uncertainty', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(plots_dir, "06_derived_quantities_parity.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[Plots] Saved: {os.path.basename(plot_path)}")

# 5. Feature correlation heatmap
feature_corr = X_train_df.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(feature_corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plot_path = os.path.join(plots_dir, "07_feature_correlation.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[Plots] Saved: {os.path.basename(plot_path)}")

# ============================================
# Cell 12: SHAP Analysis
# ============================================
print("\n[SHAP] Computing SHAP values for model interpretability...")

# Create wrapper for SHAP (uses numpy)
class GPWrapper:
    def __init__(self, model):
        self.model = model
    
    def predict(self, X):
        X_tensor = torch.tensor(X, dtype=dtype, device=device)
        self.model.eval()
        with torch.no_grad():
            return self.model.posterior(X_tensor).mean.cpu().numpy()

# Use a subset of training data as background for SHAP
background_size = min(100, len(X_train_scaled))
background_indices = np.random.choice(len(X_train_scaled), background_size, replace=False)
background_data = X_train_scaled[background_indices]

# Compute SHAP for each model
shap_values_dict = {}

for model_name, model in [('w', gp_w), ('h', gp_h), ('d', gp_d)]:
    print(f"[SHAP] Computing for {model_name}...")
    
    # Create explainer
    wrapper = GPWrapper(model)
    explainer = shap.KernelExplainer(wrapper.predict, background_data)
    
    # Compute SHAP values on test set
    shap_values = explainer.shap_values(X_test_scaled)
    shap_values_dict[model_name] = shap_values

# Visualization 1: Summary plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, (model_name, ax) in enumerate(zip(['w', 'h', 'd'], axes)):
    shap_vals = shap_values_dict[model_name]
    # Ensure proper shape for SHAP plots
    if len(shap_vals.shape) > 2:
        shap_vals = shap_vals.squeeze()
    
    shap.summary_plot(
        shap_vals, 
        X_test_scaled,
        feature_names=feature_names,
        show=False,
        plot_size=None
    )
    ax = plt.gca()
    ax.set_title(f'SHAP Summary: {model_name}', fontsize=12, fontweight='bold')
    plt.sca(axes[idx] if idx < len(axes)-1 else ax)

plt.tight_layout()
plot_path = os.path.join(plots_dir, "08_shap_summary.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[Plots] Saved: {os.path.basename(plot_path)}")

# Visualization 2: Feature importance (mean absolute SHAP)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for idx, (model_name, ax) in enumerate(zip(['w', 'h', 'd'], axes)):
    shap_vals = shap_values_dict[model_name]
    # Ensure proper shape - flatten if needed
    if len(shap_vals.shape) > 2:
        shap_vals = shap_vals.squeeze()
    shap_abs_mean = np.abs(shap_vals).mean(axis=0)
    # Ensure 1D
    if len(shap_abs_mean.shape) > 1:
        shap_abs_mean = shap_abs_mean.flatten()
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': shap_abs_mean
    }).sort_values('Importance', ascending=True)
    
    ax.barh(importance_df['Feature'], importance_df['Importance'])
    ax.set_xlabel('Mean |SHAP Value|', fontsize=11)
    ax.set_title(f'Feature Importance: {model_name}', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plot_path = os.path.join(plots_dir, "09_shap_importance.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[Plots] Saved: {os.path.basename(plot_path)}")

# Visualization 3: Dependence plots for top features
for model_name in ['w', 'h', 'd']:
    shap_vals = shap_values_dict[model_name]
    # Ensure proper shape
    if len(shap_vals.shape) > 2:
        shap_vals = shap_vals.squeeze()
    shap_abs_mean = np.abs(shap_vals).mean(axis=0)
    if len(shap_abs_mean.shape) > 1:
        shap_abs_mean = shap_abs_mean.flatten()
    
    top_features_idx = np.argsort(shap_abs_mean)[-3:][::-1]  # Top 3 features
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax_idx, feat_idx in enumerate(top_features_idx):
        shap.dependence_plot(
            feat_idx,
            shap_vals,
            X_test_scaled,
            feature_names=feature_names,
            ax=axes[ax_idx],
            show=False
        )
        axes[ax_idx].set_title(f'{feature_names[feat_idx]} dependence', 
                              fontsize=11, fontweight='bold')
    
    plt.suptitle(f'SHAP Dependence Plots: {model_name}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plot_path = os.path.join(plots_dir, f"10_shap_dependence_{model_name}.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plots] Saved: {os.path.basename(plot_path)}")

print("[SHAP] Analysis complete!")

# ============================================
# Cell 13: BO Progress Visualizations (if data available)
# ============================================
if len(bo_history['iteration']) > 0:
    print("\n[Viz] Creating BO progress visualizations...")
    
    # Convert history to DataFrame
    bo_df = pd.DataFrame({
        'iteration': bo_history['iteration'],
        'dr': bo_history['dr'],
        'ar': bo_history['ar'],
        'objective': bo_history['objective'],
        'feasible': bo_history['feasible'],
        'acquisition_value': bo_history['acquisition_value'],
        'best_so_far': bo_history['best_objective_so_far']
    })
    
    # 1. Convergence plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Best objective over iterations
    ax = axes[0, 0]
    iterations_unique = sorted(bo_df['iteration'].unique())
    best_per_iter = [bo_df[bo_df['iteration'] <= it]['objective'].min() for it in iterations_unique]
    ax.plot(iterations_unique, best_per_iter, 'b-', linewidth=2, marker='o')
    ax.set_xlabel('BO Iteration', fontsize=11)
    ax.set_ylabel('Best Objective Value', fontsize=11)
    ax.set_title('Convergence: Best Objective Over Time', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # DR error over iterations
    ax = axes[0, 1]
    dr_error = np.abs(np.array(bo_history['dr']) - TARGET_DR)
    iterations = np.array(bo_history['iteration'])
    for it in iterations_unique:
        mask = iterations == it
        ax.scatter([it] * mask.sum(), dr_error[mask], alpha=0.6, s=50, label=f'Iter {it}')
    ax.axhline(y=0, color='r', linestyle='--', linewidth=2, alpha=0.5)
    ax.set_xlabel('BO Iteration', fontsize=11)
    ax.set_ylabel('|DR - Target|', fontsize=11)
    ax.set_title('DR Error Progress', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    if len(iterations_unique) <= 10:
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    
    # Feasibility over iterations
    ax = axes[1, 0]
    feasible_counts = []
    for it in iterations_unique:
        mask = bo_df['iteration'] == it
        feasible_counts.append(bo_df.loc[mask, 'feasible'].sum())
    ax.bar(iterations_unique, feasible_counts, alpha=0.7, edgecolor='black')
    ax.set_xlabel('BO Iteration', fontsize=11)
    ax.set_ylabel('# Feasible Candidates', fontsize=11)
    ax.set_title('Feasibility Progress', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Acquisition values
    ax = axes[1, 1]
    for it in iterations_unique:
        mask = iterations == it
        ax.scatter([it] * mask.sum(), bo_df.loc[mask, 'acquisition_value'], alpha=0.6, s=50)
    ax.set_xlabel('BO Iteration', fontsize=11)
    ax.set_ylabel(f'{ACQUISITION_FUNCTION} Value', fontsize=11)
    ax.set_title('Acquisition Function Values', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(plots_dir, "13_bo_convergence.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plots] Saved: {os.path.basename(plot_path)}")

    # 2. DR-AR space exploration
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(
        bo_df['ar'], bo_df['dr'],
        c=bo_df['iteration'], cmap='viridis',
        s=100, alpha=0.6, edgecolors='black', linewidth=1
    )
    feasible_mask = bo_df['feasible'].values
    if feasible_mask.sum() > 0:
        ax.scatter(
            bo_df.loc[feasible_mask, 'ar'],
            bo_df.loc[feasible_mask, 'dr'],
            marker='*', s=300, c='red', edgecolors='black',
            linewidth=2, label='Feasible', zorder=5
        )
    ax.axhline(y=TARGET_DR, color='blue', linestyle='--', linewidth=2, alpha=0.7)
    ax.set_xlabel('AR (w/h)', fontsize=12)
    ax.set_ylabel('DR (d/(d+h))', fontsize=12)
    ax.set_title('BO Exploration in DR-AR Space', fontsize=14, fontweight='bold')
    plt.colorbar(scatter, ax=ax, label='BO Iteration')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(plots_dir, "14_bo_exploration.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plots] Saved: {os.path.basename(plot_path)}")

# ============================================
# Cell 14: Save state
# ============================================
print("\n" + "="*60)
print("SAVING BO STATE")
print("="*60)

# Save current state for next iteration
state = {
    'history': bo_history,
    'train_X': bo_train_X,
    'train_Y_w': bo_train_Y_w,
    'train_Y_h': bo_train_Y_h,
    'train_Y_d': bo_train_Y_d,
    'original_data_X': original_data_X,
    'original_data_w': original_data_w,
    'original_data_h': original_data_h,
    'original_data_d': original_data_d,
    'original_data_count': original_data_count,
    'scaler': X_scaler,
    'feature_names': feature_names,
    'iteration': ITERATION_NUMBER,
    'acquisition_function': ACQUISITION_FUNCTION,
    'best_configs': best_configs
}

with open(STATE_FILE, 'wb') as f:
    pickle.dump(state, f)

print(f"[BO] State saved to: {STATE_FILE}")

# Also save an iteration-specific checkpoint so that re-running this iteration
# later always loads from the correct prior state (the checkpoint for iter N-1).
checkpoint_file = get_checkpoint_file(ITERATION_NUMBER)
with open(checkpoint_file, 'wb') as f:
    pickle.dump(state, f)
print(f"[BO] Checkpoint saved to: {os.path.basename(checkpoint_file)}")

# Create comprehensive summary report
if len(bo_history['iteration']) > 0:
    bo_df = pd.DataFrame({
        'iteration': bo_history['iteration'],
        'dr': bo_history['dr'],
        'ar': bo_history['ar'],
        'objective': bo_history['objective'],
        'feasible': bo_history['feasible'],
    })
    
    summary_path = os.path.join(out_dir, "bo_summary.csv")
    bo_df.to_csv(summary_path, index=False)
    print(f"[BO] Summary saved to: {summary_path}")
    
    print("\n=== BO Campaign Summary ===")
    print(f"Total iterations completed: {max(bo_history['iteration'], default=0)}")
    print(f"Total samples evaluated: {len(bo_history['iteration'])}")
    print(f"Feasible solutions found: {sum(bo_history['feasible'])}")
    print(f"Best objective achieved: {min(bo_history['objective']):.6f}")
    
    if sum(bo_history['feasible']) > 0:
        feasible_indices = [i for i, f in enumerate(bo_history['feasible']) if f]
        best_feasible_idx = min(feasible_indices, key=lambda i: bo_history['objective'][i])
        print(f"Best feasible DR: {bo_history['dr'][best_feasible_idx]:.4f}")
        print(f"Best feasible AR: {bo_history['ar'][best_feasible_idx]:.3f}")

# ============================================
# Cell 15: Create Master Infographic
# ============================================
print("\n" + "="*60)
print("CREATING MASTER INFOGRAPHIC")
print("="*60)

# Collect all saved plots
plot_files = sorted(glob.glob(os.path.join(plots_dir, "*.png")))
print(f"[Infographic] Found {len(plot_files)} plots to include")

if len(plot_files) > 0:
    # Create a comprehensive multi-page PDF
    pdf_path = os.path.join(plots_dir, f"MASTER_INFOGRAPHIC_iteration_{ITERATION_NUMBER:02d}.pdf")

    with PdfPages(pdf_path) as pdf:
        # Title page
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.5, 0.7, 'Bayesian Optimization Campaign',
                ha='center', va='center', fontsize=28, fontweight='bold')
        fig.text(0.5, 0.6, f'Iteration {ITERATION_NUMBER}',
                ha='center', va='center', fontsize=22)
        fig.text(0.5, 0.5, f'Acquisition Function: {ACQUISITION_FUNCTION}',
                ha='center', va='center', fontsize=16)

        # Add summary statistics
        summary_text = f"""
        Training Samples: {len(bo_train_X)}
        Test Samples: {len(test_X)}
        Batch Size: {BATCH_SIZE}
        Target DR: {TARGET_DR}
        """

        if len(bo_history['iteration']) > 0:
            summary_text += f"""
        Total BO Iterations: {max(bo_history['iteration'], default=0)}
        Total Evaluations: {len(bo_history['iteration'])}
        Feasible Solutions: {sum(bo_history['feasible'])}
        Best Objective: {min(bo_history['objective']):.6f}
            """

        fig.text(0.5, 0.3, summary_text,
                ha='center', va='center', fontsize=12,
                family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        fig.text(0.5, 0.1, f'Generated: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}',
                ha='center', va='center', fontsize=10, style='italic')

        plt.axis('off')
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()

        # Add each plot as a separate page
        for i, plot_file in enumerate(plot_files):
            print(f"[Infographic] Adding page {i+2}/{len(plot_files)+1}: {os.path.basename(plot_file)}")

            # Load the image
            img = plt.imread(plot_file)

            # Create figure with the image
            fig = plt.figure(figsize=(11, 8.5))
            ax = fig.add_subplot(111)
            ax.imshow(img)
            ax.axis('off')

            # Add title with plot name
            plot_name = os.path.basename(plot_file).replace('.png', '').replace('_', ' ').title()
            fig.suptitle(plot_name, fontsize=16, fontweight='bold', y=0.98)

            pdf.savefig(fig, bbox_inches='tight')
            plt.close()

        # Metadata
        d = pdf.infodict()
        d['Title'] = f'BO Campaign - Iteration {ITERATION_NUMBER}'
        d['Author'] = 'Multi-Objective BO Script'
        d['Subject'] = 'Bayesian Optimization Results'
        d['Keywords'] = f'BO, {ACQUISITION_FUNCTION}, Iteration {ITERATION_NUMBER}'
        d['CreationDate'] = pd.Timestamp.now()

    print(f"[Infographic] Master PDF saved to: {pdf_path}")
    print(f"[Infographic] Total pages: {len(plot_files) + 1}")

    # Also create a single-page summary figure
    print("[Infographic] Creating single-page summary...")

    # Select key plots for summary
    key_plots = []
    for pattern in ["02_proposed_experiments", "15_pca_3d", "03_parity_plots", "06_derived_quantities"]:
        matching = [f for f in plot_files if pattern in f]
        if matching:
            key_plots.append(matching[0])

    if len(key_plots) >= 2:
        fig = plt.figure(figsize=(17, 11))
        rows = 2
        cols = 2

        for i, plot_file in enumerate(key_plots[:4]):  # Max 4 key plots
            ax = fig.add_subplot(rows, cols, i+1)
            img = plt.imread(plot_file)
            ax.imshow(img)
            ax.axis('off')
            plot_name = os.path.basename(plot_file).replace('.png', '').replace('_', ' ').title()
            ax.set_title(plot_name, fontsize=14, fontweight='bold', pad=10)

        fig.suptitle(f'BO Campaign Summary - Iteration {ITERATION_NUMBER}',
                    fontsize=18, fontweight='bold', y=0.98)

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        summary_path = os.path.join(plots_dir, f"00_SUMMARY_iteration_{ITERATION_NUMBER:02d}.png")
        plt.savefig(summary_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[Infographic] Summary image saved to: {summary_path}")
else:
    print("[Infographic] No plots found to create infographic")

print("\n" + "="*60)
print("SESSION COMPLETE")
print("="*60)
print(f"[Summary] All plots saved to: {plots_dir}")
print(f"[Summary] Master infographic: {pdf_path if len(plot_files) > 0 else 'N/A'}")