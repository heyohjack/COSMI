# -*- coding: utf-8 -*-
"""
Reproduce Table 7: Robustness to treatment-affected non-mediators (Z)
across 25 paired base configurations (c, m in {1, 3, 5, 7, 10}, n=1000)
generated with collision-free seeds 900001-900025, evaluated across
|Z| in {1, 5, 10} (plus paired |Z|=0 reference) and averaged over
three internal search seeds (0, 1, 2).
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from cosmi import compute_metrics, run_cosmi
from data import SUBGRID_LEVELS, nonmediator_data_seed, scm_data_generation


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Table 7 non-mediator Z robustness.")
    parser.add_argument("--data-dir", type=str, default=str(REPO_ROOT / "data"))
    parser.add_argument("--search-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output-csv", type=str, default="", help="Optional CSV output path")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    t0 = time.perf_counter()
    rows = []

    for z in [0, 1, 5, 10]:
        for idx_c, c in enumerate(SUBGRID_LEVELS):
            for idx_m, m in enumerate(SUBGRID_LEVELS):
                data_seed = nonmediator_data_seed(idx_c, idx_m)
                if z == 0:
                    df = scm_data_generation(1000, c, m, seed=data_seed, n_nonmediator_z=0)
                else:
                    csv_path = data_dir / f"negative_c{c}_m{m}_z{z}.csv"
                    if csv_path.exists():
                        df = pd.read_csv(csv_path)
                    else:
                        df = scm_data_generation(1000, c, m, seed=data_seed, n_nonmediator_z=z)

                universe = set(df.columns) - {"treatment", "outcome"}
                truth = {col for col in universe if col.startswith("mediator")}
                true_z = {col for col in universe if col.startswith("nonmediator")}

                for sseed in args.search_seeds:
                    out = run_cosmi(df, search_seed=sseed, verbose=False)
                    pred_full = set(out["mediators"])
                    pred_woverif = set(out["candidates"])
                    met_full = compute_metrics(truth, pred_full, universe)
                    z_fp_full = (len(pred_full & true_z) / len(true_z)) if true_z else np.nan
                    z_fp_woverif = (len(pred_woverif & true_z) / len(true_z)) if true_z else np.nan

                    rows.append(
                        {
                            "c": c,
                            "m": m,
                            "z": z,
                            "data_seed": data_seed,
                            "search_seed": sseed,
                            "Precision": met_full["Precision"],
                            "Recall": met_full["Recall"],
                            "Accuracy": met_full["Accuracy"],
                            "F1": met_full["F1"],
                            "z_fp_cosmi": z_fp_full,
                            "z_fp_woverif": z_fp_woverif,
                        }
                    )

    df_runs = pd.DataFrame(rows)
    df_inst = df_runs.groupby(["z", "c", "m", "data_seed"], as_index=False)[
        ["Precision", "Recall", "Accuracy", "F1", "z_fp_cosmi", "z_fp_woverif"]
    ].mean()

    elapsed = time.perf_counter() - t0
    print(f"Completed Table 7 ({len(df_runs)} runs across seeds 900001-900025) in {elapsed:.2f}s\n")
    print(f"{'|Z|':>6s}  {'Precision':>9s}  {'Recall':>8s}  {'F1':>8s}  {'Z FP (COSMI)':>13s}  {'Z FP (w/o verif)':>17s}")
    print("-" * 72)
    for z in [0, 1, 5, 10]:
        sub = df_inst[df_inst["z"] == z]
        zf_c = "N/A" if z == 0 else f"{sub['z_fp_cosmi'].mean() * 100:.1f}%"
        zf_w = "N/A" if z == 0 else f"{sub['z_fp_woverif'].mean() * 100:.1f}%"
        print(
            f"{z:6d}  {sub['Precision'].mean():9.3f}  {sub['Recall'].mean():8.3f}  "
            f"{sub['F1'].mean():8.3f}  {zf_c:>13s}  {zf_w:>17s}"
        )

    z_pos = df_inst[df_inst["z"] > 0]
    print("-" * 72)
    print(
        f"{'Z>0':>6s}  {z_pos['Precision'].mean():9.3f}  {z_pos['Recall'].mean():8.3f}  "
        f"{z_pos['F1'].mean():8.3f}  {z_pos['z_fp_cosmi'].mean() * 100:12.1f}%  "
        f"{z_pos['z_fp_woverif'].mean() * 100:16.1f}%"
    )

    if args.output_csv:
        out_path = Path(args.output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_inst.to_csv(out_path, index=False)
        print(f"\nSaved per-instance Table 7 metrics to {out_path}")


if __name__ == "__main__":
    main()
