# WP-LDED_BO

Data and code for **"Multi-Objective Bayesian Optimization for Geometric Quality Control in Wire-Powder Laser Directed
Energy Deposition"**.

A Gaussian-process Bayesian-optimisation (BO) campaign searched an eight-parameter process space of wire-powder laser
directed energy deposition (WP-LDED) for single beads with an acceptable cross-section, defined as

* aspect ratio **AR = w/h < 3**, and
* dilution ratio **0.20 ≤ DR = d/(d+h) ≤ 0.30**,

where *w*, *h* and *d* are the bead width, height and penetration depth. The campaign consists of 30 initial beads
plus five BO batches of 30 (180 measured beads, 53 feasible). It is compared with a 180-bead DoE baseline
(24 feasible; its first batch is the same 30 initial beads). This repository contains every measurement, the code that proposed the batches, and the code that
regenerates each data-driven figure of the manuscript.

## Repository layout

```
data/                    raw data (CSV) and the micrographs shown in the paper   -> data/README.md
  doe_baseline_230.csv        230 DoE beads (180 of them form the DoE baseline)
  bo_initial_30.csv           the 30 initial beads of the BO campaign
  bo_iterations/              iterations 1-5 (measured) and iteration 6 (proposed only)
  micrograph_index.csv, micrographs/
wplded_bo/               importable package: data loading + one module per figure
scripts/reproduce_figures.py   regenerate Figures 4-10
bo/                      the BoTorch script that proposed each batch              -> bo/README.md
analysis/gp_process_maps.py    optional: tuned-GP process maps (P(feasible)) and accuracy tables
figures/static/          Figures 1-3 (photographs / schematic, not code-generated)
figures/reproduced/      output of scripts/reproduce_figures.py (300 dpi)
tests/                   checks on the data (counts, feasible numbers quoted in the paper)
```

## Quick start

```bash
git clone <this repository> && cd WP-LDED_BO
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # torch/botorch are only needed for bo/ and analysis/
python tests/test_data.py                                # data sanity checks
python scripts/reproduce_figures.py                      # Figures 4-10 -> figures/reproduced/ (600 dpi, ~2 min)
python scripts/reproduce_figures.py 4 5 --dpi 300        # selected figures only
```

Developed with Python 3.12, matplotlib 3.11, scikit-learn, SHAP and pandas 2.x.

## Figures of the manuscript (v8 numbering)

| Figure (v8) | Content | How it is produced |
|---|---|---|
| 1 | Experimental set-up | photographs, `figures/static/fig02_experimental_setup.jpeg` |
| 2 | Deposition geometry schematic | drawing, `figures/static/fig03_deposition_schematic.jpeg` |
| 3 | Feasible beads per batch and cumulatively, BO vs DoE | `python scripts/reproduce_figures.py 4` (`wplded_bo/figures/fig04_feasibility.py`) |
| 4 | PCA of the 8-D parameter space (PC2 vs PC3) | `... 5` (`fig05_pca.py`); PCA fitted on all beads, inputs standardised |
| 5 | SHAP beeswarm of w, h, d | `shap_figs.py:fig_beeswarm_whd` (exact Shapley values of the tuned GP posterior means, `shap_gp.py`) |
| 6 | SHAP beeswarm of DR and AR | `... 8` (`shap_figs.py:fig08_beeswarm`) |
| 7 | Processing maps of GP-predicted P(feasible) | `python analysis/gp_process_maps.py --stage figs` |
| 8 | 5 × 5 micrograph grid, laser power × powder feed | `... 9` (`morphology.py`) |

All plotted figures are generated without grid lines (and without SHAP's horizontal dotted row guides). Legacy script indices `4–10` in `scripts/reproduce_figures.py` correspond to the original pre-v7 numbering.


## Supplemental information (v8 numbering)

`supplemental/supplemental_information.docx` mirrors `supplemental_information_v8.docx`, organized in order of first appearance in the main manuscript (Sections S1–S9; Tables S1–S5; Algorithm S1; Figures S1–S11):

* **S1:** Feedstock characterization (`Table S1`, `Figure S1`, powder PSD/density/flowability prose)
* **S2:** Gaussian process settings and cross-validation (`Tables S2–S4`)
* **S3:** Iterative BO algorithm (`Algorithm S1`)
* **S4:** SHAP bar charts for w, h, d (`Figure S2`)
* **S5:** PCA projections onto PC1–PC2 and PC1–PC3 (`Figures S3–S4`)
* **S6:** SHAP bar charts for DR and AR and summary table (`Figure S5`, `Table S5`)
* **S7:** SHAP analysis with linear energy density LED (`Figures S6–S8`)
* **S8:** Processing maps with measured beads overlaid and Z-height maps (`Figures S9–S10`)
* **S9:** Evolution of bead morphology across BO iterations (`Figure S11`, with Iteration 1 prioritizing measured feasibility)

```
python scripts/make_supplement.py             # PCA and LED SHAP figures
python analysis/supplement_tables.py          # CV tables (csv), ~10 min on a GPU
```

## Data

See [`data/README.md`](data/README.md) for the data dictionary. Short version: eight process parameters
(power, scan speed, wire feed, powder-gas flow, powder-feed rate, Z-height, hot-wire current, Ar fraction), three measured
dimensions (w, h, d in µm), and the derived AR, DR and feasibility flag, for 230 DoE beads and 180 BO-campaign beads.

## Bayesian optimisation

`bo/multiobjective_bo.py` is the script that proposed every batch (BoTorch GPs for w, h, d; qEI; 30 experiments per
batch; discrete Ar fraction). `bo/stage_inputs.py` prepares a working directory with the inputs under the file names the script
expects. See [`bo/README.md`](bo/README.md). Re-running proposes a new, not identical, batch because the optimisation is
stochastic.

## GP process maps

`analysis/gp_process_maps.py` generates **Figure 7** (main manuscript), **Table 3** (cross-validated surrogate accuracy), **Figures S9–S10**, and **Tables S2–S4** in the Supplemental Information. It refits the GP surrogates on the 180 measured beads (hyper-parameters tuned by repeated K-fold cross-validation), reports their accuracy (RMSE, Spearman, calibration, feasibility AUC), and draws maps of the probability of feasibility on two-parameter slices with the other parameters fixed at the nominal WP-LDED reference condition. A CUDA GPU is optional.

```bash
python analysis/gp_process_maps.py --stage hpo      # tune GPs, write tables to figures/process_maps/tables/
python analysis/gp_process_maps.py --stage figs     # draw the process maps (uses analysis/best_gp_configs.json)
```

## License and citation

Code: MIT License (see `LICENSE`). Data and figures: CC BY 4.0. Please cite the paper (reference to be added on publication)
when using the data or code.
