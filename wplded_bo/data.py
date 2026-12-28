"""Loading of the raw experimental data and the derived quantities.

Every bead is described by eight process parameters and three measured
cross-section dimensions (width w, height h, penetration depth d, in micrometres).
AR = w/h and DR = d/(d+h) are always recomputed from w, h and d.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import pandas as pd

from .config import (AR_MAX, BATCH_SIZE, DATA_DIR, DOE_SUBSET_SEED, DR_HIGH, DR_LOW, EPS,
                     N_BO_ITERATIONS)


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Add DR, AR, laser energy density (LED = P/v) and the feasibility flag."""
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")].copy()
    df["DR"] = df["d"] / (df["d"] + df["h"] + EPS)
    df["AR"] = df["w"] / (df["h"] + EPS)
    df["LED"] = df["Power"] / (df["Speed"] + EPS)
    df["feasible"] = (df["DR"] >= DR_LOW) & (df["DR"] <= DR_HIGH) & (df["AR"] < AR_MAX)
    return df


def load_doe_baseline(data_dir=DATA_DIR) -> pd.DataFrame:
    """All 230 DoE beads."""
    df = derive(pd.read_csv(data_dir / "doe_baseline_230.csv"))
    df["source"], df["iteration"] = "DOE", 0
    return df


def doe_subset_indices(n_rows: int, seed: int = DOE_SUBSET_SEED) -> list[int]:
    """Shuffled row order of the DoE baseline (deterministic for a given seed)."""
    idx = list(range(n_rows))
    random.Random(seed).shuffle(idx)
    return idx


def load_bo_initial(data_dir=DATA_DIR) -> pd.DataFrame:
    """The 30-bead initial training set shared by the BO campaign (iteration 0)."""
    df = derive(pd.read_csv(data_dir / "bo_initial_30.csv"))
    df["source"], df["iteration"] = "BO Init", 0
    return df


def load_iterations(data_dir=DATA_DIR, verbose=True) -> list[pd.DataFrame]:
    """Measured beads of BO iterations 1-5 (one DataFrame per iteration)."""
    out = []
    for it in range(1, N_BO_ITERATIONS + 1):
        df = pd.read_csv(data_dir / "bo_iterations" / f"iteration_{it:02d}_measured.csv")
        df = derive(df[df[["w", "h", "d"]].notna().all(axis=1)])
        df["source"], df["iteration"] = f"Iter {it}", it
        out.append(df)
        if verbose:
            print(f"  iteration {it}: {len(df)} beads, {int(df.feasible.sum())} feasible")
    return out


@dataclass
class Campaign:
    """Everything the manuscript figures need."""
    doe_all: pd.DataFrame                  # 230 DoE beads
    doe_180: pd.DataFrame                  # random 180-bead DoE baseline
    doe_batches: list[pd.DataFrame]        # six batches of 30 from doe_180
    bo_init: pd.DataFrame                  # shared initial 30 beads
    iters: list[pd.DataFrame]              # BO iterations 1-5
    iter_labels: list[str] = field(default_factory=list)

    @property
    def bo_all(self) -> pd.DataFrame:
        return pd.concat([self.bo_init] + self.iters, ignore_index=True)


MATCH_COLS = ["Power", "Speed", "WireFeed(%)", "PowderGas(L/min)", "PowderFeed(RPM)",
              "Zheight(mm)", "Amp(A)", "ArGas(%)", "w", "h", "d"]


def initial_rows_in_doe(doe_all: pd.DataFrame, bo_init: pd.DataFrame) -> list[int]:
    """Row positions in the 230-bead DoE of the 30 beads that initialise the BO campaign.

    The initial batch was drawn from the DoE, so every initial bead appears there with identical
    parameters and measurements. Matching is done on rounded values of all parameters and w, h, d.
    """
    key = lambda df: df[MATCH_COLS].astype(float).round(3).apply(tuple, axis=1)
    pos = {}
    for i, k in enumerate(key(doe_all)):
        pos.setdefault(k, []).append(i)
    rows = []
    for k in key(bo_init):
        cand = [i for i in pos.get(k, []) if i not in rows]
        if not cand:
            raise ValueError(f"initial bead {k} not found in the DoE data")
        rows.append(cand[0])
    return rows


def load_campaign(data_dir=DATA_DIR, verbose=True) -> Campaign:
    """DoE baseline = the 30 shared initial beads (batch 1) + the original random batches 2-6.

    Batch 1 of the DoE curve is the same 30 beads that initialise the BO campaign, so both curves start
    from identical data. 
    """
    doe_all = load_doe_baseline(data_dir)
    bo_init = load_bo_initial(data_dir)
    first = initial_rows_in_doe(doe_all, bo_init)
    order = first + doe_subset_indices(len(doe_all))[BATCH_SIZE:]
    doe_180 = doe_all.iloc[order[:180]].reset_index(drop=True)
    batches = [doe_all.iloc[order[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]].reset_index(drop=True)
               for i in range(6)]
    iters = load_iterations(data_dir, verbose)
    c = Campaign(doe_all, doe_180, batches, bo_init, iters,
                 [d["source"].iloc[0] for d in iters])
    if verbose:
        print(f"  DoE baseline: {len(doe_180)} beads, {int(doe_180.feasible.sum())} feasible; "
              f"BO: {len(c.bo_all)} beads, {int(c.bo_all.feasible.sum())} feasible")
    return c
