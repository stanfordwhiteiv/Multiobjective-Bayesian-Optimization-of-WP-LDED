# GP / BO metrics

All accuracy numbers are out-of-fold (10-fold CV, 3 repeats) on the 180 measured beads.

## Table 1. Single-output GP accuracy (w, h, d)

| target | tag | config | R2 | RMSE | MAE | Spearman | Kendall | NLPD | Cov95 |
|---|---|---|---|---|---|---|---|---|---|
| w | tuned | Matern-0.5 ; LS~Gamma(3.0, 2.0) ; OS~Gamma(2.0, 0.15) | 0.4745 | 163.9447 | 104.8207 | 0.7675 | 0.5868 | 6.6091 | 0.9352 |
| w | campaign | Matern-0.5 ; LS~Gamma(3.0, 6.0) ; OS~Gamma(2.0, 0.15) | 0.3924 | 176.2784 | 114.9713 | 0.7369 | 0.5512 | 6.6392 | 0.9407 |
| h | tuned | Matern-1.5 ; LS~Gamma(2.0, 0.5) ; OS~Gamma(2.0, 0.15) | 0.5963 | 133.3667 | 86.3715 | 0.7371 | 0.5791 | 6.3339 | 0.9352 |
| h | campaign | RBF ; LS~Gamma(2.0, 4.0) ; OS~Gamma(2.0, 0.15) | 0.5272 | 144.325 | 90.1965 | 0.7261 | 0.5606 | 6.2886 | 0.937 |
| d | tuned | Matern-1.5 ; LS~Gamma(2.0, 0.5) ; OS~Gamma(2.0, 0.15) | 0.6337 | 113.5335 | 76.8689 | 0.806 | 0.648 | 6.1154 | 0.9389 |
| d | campaign | RBF ; LS~Gamma(3.0, 6.0) ; OS~Gamma(1.5, 0.1) | 0.5392 | 127.3589 | 91.2738 | 0.7581 | 0.5814 | 6.1623 | 0.9537 |

## Table 2. Derived quantities and feasibility classification (mean/sd over 3 CV repeats)

| index | campaign | tuned |
|---|---|---|
| AR_Spearman_mean | 0.6748 | 0.69 |
| AR_Spearman_std | 0.0138 | 0.0035 |
| AR_R2_mean | 0.0147 | 0.0489 |
| AR_R2_std | 0.0029 | 0.0074 |
| AR_RMSE_mean | 1.2096 | 1.1884 |
| AR_RMSE_std | 0.0018 | 0.0046 |
| DR_Spearman_mean | 0.7356 | 0.7687 |
| DR_Spearman_std | 0.0137 | 0.0121 |
| DR_R2_mean | 0.4834 | 0.5497 |
| DR_R2_std | 0.0149 | 0.0255 |
| DR_RMSE_mean | 0.0946 | 0.0883 |
| DR_RMSE_std | 0.0014 | 0.0025 |
| Feas_AUC_mean | 0.7701 | 0.7991 |
| Feas_AUC_std | 0.0146 | 0.0108 |
| Feas_Brier_mean | 0.1736 | 0.1618 |
| Feas_Brier_std | 0.0036 | 0.004 |
| Feas_LogLoss_mean | 0.5555 | 0.5232 |
| Feas_LogLoss_std | 0.0108 | 0.0117 |
| Feas_Acc_at_0p5_mean | 0.7611 | 0.7667 |
| Feas_Acc_at_0p5_std | 0.0056 | 0.0192 |
| Feas_Spearman_Pf_vs_label_mean | 0.4264 | 0.4723 |
| Feas_Spearman_Pf_vs_label_std | 0.0231 | 0.017 |

## Table 3. BO campaign by batch

| batch | n_new | n_feasible | hit_rate | cum_n | cum_feasible | cum_hit_rate | best_abs_DR_minus_0p25_so_far | median_AR_batch | median_DR_batch | frac_AR_ok | frac_DR_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DoE (initial) | 30 | 3 | 0.1 | 30 | 3 | 0.1 | 0.0026 | 2.2983 | 0.1119 | 0.8333 | 0.1333 |
| BO 1 | 30 | 4 | 0.1333 | 60 | 7 | 0.1167 | 0.0026 | 2.3103 | 0.3426 | 0.9667 | 0.1667 |
| BO 2 | 30 | 14 | 0.4667 | 90 | 21 | 0.2333 | 0.0026 | 2.0787 | 0.2172 | 0.9667 | 0.4667 |
| BO 3 | 30 | 10 | 0.3333 | 120 | 31 | 0.2583 | 0.0026 | 2.28 | 0.3529 | 1.0 | 0.3333 |
| BO 4 | 30 | 9 | 0.3 | 150 | 40 | 0.2667 | 0.0022 | 1.9474 | 0.2148 | 1.0 | 0.3 |
| BO 5 | 30 | 13 | 0.4333 | 180 | 53 | 0.2944 | 0.0018 | 1.6433 | 0.282 | 0.9667 | 0.4333 |

## Table 4. Fitted ARD length-scales (standardised inputs; small = influential)

| target | Power | Speed | WireFeed(%) | PowderGas(L/min) | PowderFeed(RPM) | Zheight(mm) | Amp(A) | ArGas(%) | noise | outputscale |
|---|---|---|---|---|---|---|---|---|---|---|
| w | 1.3049 | 1.5742 | 3.1968 | 1.8669 | 2.0072 | 1.5461 | 2.4663 | 2.1817 | 0.0198 | 0.833 |
| h | 3.7851 | 2.6251 | 7.9739 | 1.8514 | 4.855 | 3.6376 | 2.2046 | 4.2978 | 0.069 | 1.8155 |
| d | 3.0933 | 5.1855 | 5.1899 | 4.8569 | 3.9963 | 1.5754 | 3.3897 | 2.4599 | 0.0756 | 1.4866 |
