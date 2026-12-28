# Data

All measurements are bead cross-sections of single-track 316L stainless-steel deposits made by wire-powder laser
directed energy deposition (WP-LDED). Width `w`, height `h` and penetration depth `d` are in micrometres.
Derived quantities used everywhere: **AR = w/h**, **DR = d/(d+h)**. A bead is **feasible** if **AR < 3 and 0.20 ≤ DR ≤ 0.30**.

| File | Rows | Content |
|---|---|---|
| `doe_baseline_230.csv` | 230 | DoE of the eight process parameters (all beads measured). The DoE baseline of the manuscript is the 30 initial beads (batch 1) plus five random batches of 30 (seed 5, see below). |
| `bo_initial_30.csv` | 30 | The 30 beads that initialise the BO campaign; also the first batch of both curves in Fig. 4 (these 30 beads are part of the 230-bead DoE). |
| `bo_iterations/iteration_01_measured.csv` … `iteration_05_measured.csv` | 5 × 30 | Batches proposed by BO (qEI) and subsequently printed and measured. Includes the GP predictions at proposal time. |
| `bo_iterations/iteration_06_proposed_unmeasured.csv` | 30 | Batch 6 as proposed; not yet printed (no measurements). |
| `micrograph_index.csv` | 150 | Links each BO bead (`iteration`, `ml_order`) to its micrograph (`sample_num`, `file`). `included` marks the 34 micrographs shipped in `micrographs/`. |
| `micrographs/iterN/*.jpg` | 34 | The cross-section micrographs drawn in Figures 9 and 10 (see note below). |

In total the campaign contains 30 + 5 × 30 = **180 measured beads (53 feasible)**; the DoE baseline of 180 beads has 24 feasible (3 of them in the shared initial batch).

## Process parameters (columns)

| Column | Unit | BO search bounds |
|---|---|---|
| `Power` | W | 500 – 1200 |
| `Speed` | mm/min | 400 – 800 |
| `WireFeed(%)` | % | 75 – 125 |
| `PowderGas(L/min)` | L/min | 2 – 5 |
| `PowderFeed(RPM)` | powder-feeder rpm | 1.125 – 3 |
| `Zheight(mm)` | mm (nominal 5.85) | 5 – 7 |
| `Amp(A)` | A, hot-wire current | 2 – 50 |
| `ArGas(%)` | % Ar in the shielding mix (discrete: 92, 98, 100) | 92 – 100 |
| `Voltage(V)` | V, constant 5 V (DoE files only) | – |

Measured outputs: `w`, `h`, `d` (µm). `AR`, `DR`, `theta` in the DoE files are as logged; the code always recomputes AR and DR from w, h, d.

Columns of the iteration files that start with `predicted_` are the GP posterior means/standard deviations, the feasibility
flag and the acquisition values at the time the batch was proposed. `actual_AR` / `actual_DR` are values typed into the sheet
during the campaign and are **not** used by the analysis code (iteration 5 stores DR in percent, and the `notes` column of
iterations 3 and 4 holds stray numbers). Use `w`, `h`, `d`.

## The 180-bead DoE baseline

`wplded_bo.data.load_campaign()` builds the baseline from two parts. Batch 1 is the 30 initial beads of the BO campaign,
located in the 230-bead DoE by matching their parameters and w, h, d, so the BO and DoE curves in Fig. 4 start from the
same data. Batches 2-6 are unchanged from the original split: rows 30-179 of `random.Random(5).shuffle` applied to all 230
DoE rows. Those batches happen to contain 20 of the 30 initial beads (2 feasible), which therefore occur twice in the
180-bead baseline.

## Micrographs

Optical micrographs (Zeiss 5×, 2048 × 1536 px, 1.198 µm/px) of the etched, polished cross-sections. Only the 34 images drawn in
the manuscript figures are included, re-encoded as JPEG (quality 93) to keep the repository small; the other 116 are not part of this repository. `micrograph_index.csv` lists all 150 so that the selection logic for Figs. 9–10 is unchanged.

## Data corrections relative to earlier working copies

Two entries differ by a factor of ten between the copies of the iteration files kept in the per-iteration image folders and
the top-level working copies: iteration 3, bead at 954 W (`d` = 3997.11 vs 399.71 µm) and iteration 5, bead at 933 W (`w` = 22405.75
vs 2240.57 µm). The files in this repository contain the smaller values, which give physically plausible AR and DR (the
larger ones look like a misplaced decimal point). See the main README, section "Known discrepancy".
