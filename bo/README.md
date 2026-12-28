# Bayesian-optimisation script

`multiobjective_bo.py` is the script used to propose each batch of 30 experiments.

* Surrogates: independent `SingleTaskGP` models (BoTorch) for bead width *w*, height *h* and depth *d*;
  the script in this repository is pinned to the tuned settings of the process maps (`best_configs`, `PERFORM_HPO = False`):
  Matérn-0.5 for *w* and Matérn-1.5 for *h* and *d*, with the Gamma priors listed in `analysis/best_gp_configs.json`. The campaign itself ran a
  cross-validated configuration search at every iteration (set `PERFORM_HPO = True` to repeat it), so the batches were proposed with
  per-iteration settings; see `analysis/campaign_gp_configs.json` for the configuration stored with the last iteration.
* Objective (`compute_objective`): minimise (DR − 0.25)² + 1000 × (violation of AR < 3 and 0.20 ≤ DR ≤ 0.30), with AR = w/h and DR = d/(d+h) obtained from the w, h, d surrogates.
* Acquisition: `qEI`, batch size 30, with `ArGas(%)` treated as a discrete variable (92, 98, 100 %).
* Search space: see `ORIGINAL_BOUNDS` in the script.

To reproduce the state in which a given iteration was proposed:

```bash
python bo/stage_inputs.py --upto 4          # data of the initial set + iterations 1-4
cd bo/run                                    # then in multiobjective_bo.py set ITERATION_NUMBER = 5, FIRST_RUN = False
python multiobjective_bo.py
```

Re-running proposes a *new* batch: the acquisition optimisation and the GP fits are stochastic, so the proposals are
not bit-identical to the ones in `data/bo_iterations/`. The measured outcomes of the experiments that were actually
run are what the manuscript figures use. The script also writes diagnostic plots and checkpoint files
(`bo_state*.pkl`); those pickles are not part of this repository.
