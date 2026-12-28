#!/usr/bin/env python3
"""Create a working directory in which bo/multiobjective_bo.py finds its inputs under the
file names it expects (the names used during the experimental campaign).

    python bo/stage_inputs.py [--upto N] [--dest bo/run]

--upto N copies the measured data of iterations 1..N (default 5), i.e. the state in which the
campaign stood before proposing iteration N+1. Then set ITERATION_NUMBER = N+1 and FIRST_RUN = False in
multiobjective_bo.py (FIRST_RUN = True and ITERATION_NUMBER = 1 starts from the initial 30 beads only).
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--upto", type=int, default=5, choices=range(0, 6))
ap.add_argument("--dest", type=Path, default=ROOT / "bo" / "run")
a = ap.parse_args()
a.dest.mkdir(parents=True, exist_ok=True)
shutil.copy(ROOT / "data" / "bo_initial_30.csv", a.dest / "Filtered3.csv")
for i in range(1, a.upto + 1):
    shutil.copy(ROOT / "data" / "bo_iterations" / f"iteration_{i:02d}_measured.csv",
                a.dest / f"experiments_iteration_{i:02d}_qEI.csv")
shutil.copy(ROOT / "bo" / "multiobjective_bo.py", a.dest / "multiobjective_bo.py")
print(f"Inputs for the campaign state after iteration {a.upto} written to {a.dest}\nRun:  cd {a.dest} && python multiobjective_bo.py")
