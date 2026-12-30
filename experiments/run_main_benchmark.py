# -*- coding: utf-8 -*-
"""
Reproduce Table 3 (main comparison), Table 4 (matched T < Y prior comparison),
and Table 6 (effect of BIC-based verification given the learned ordering)
on the 100 main synthetic benchmark datasets (c, m in {1..10}, n=1000, seed=1).

Note:
  - DrBO (ICLR 2025) and CBE-Bayes (ICLR 2026) use their official external
    PyTorch/CUDA repositories with the hyperparameters listed in Appendix Table A1.
  - All local methods share identical per-dataset seed=0 initialization and
    unweighted macro-averaging over the 100 datasets.
"""

import argparse
import os
import random
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Set

# Pin BLAS/OpenMP threads to 1 for reproducible single-threaded execution
for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

import baselines as bl
from cosmi import compute_metrics, run_cosmi


DEFAULT_FAST_METHODS = [
    "COSMI_wo_verification",
    "COSMI",
    "DirectLiNGAM_prior",
    "GRaSP",
    "BOSS",
    "BOSS_prior",
    "NOTEARS",
    "NOTEARS_prior",
    "DAGMA",
]

ALL_LOCAL_METHODS = DEFAULT_FAST_METHODS + ["COSMO", "GES", "RCD"]


def _evaluate_method(
    method_name: str,
    datasets: list,
    search_seed: int = 0,
) -> pd.DataFrame:
    rows = []
    t_all = time.perf_counter()

    for c, m, df, names, X_np, truth, universe in datasets:
        random.seed(search_seed)
        np.random.seed(search_seed)

        t0 = time.perf_counter()
        if method_name == "COSMI":
            out = run_cosmi(df, search_seed=search_seed, verbose=False)
            pred: Set[str] = set(out["mediators"])
        elif method_name == "COSMI_wo_verification":
            out = run_cosmi(df, search_seed=search_seed, verbose=False)
            pred = set(out["candidates"])
        elif method_name == "GES":
            adj = bl.run_ges(X_np)
            pred = {names[i] for i in bl.extract_mediators(adj, 0, 1)}
        elif method_name == "RCD":
            adj = bl.run_rcd(X_np)
            pred = {names[i] for i in bl.extract_mediators(adj, 0, 1)}
        elif method_name == "GRaSP":
            adj = bl.run_grasp(X_np)
            pred = {names[i] for i in bl.extract_mediators(adj, 0, 1)}
        elif method_name == "BOSS":
            adj = bl.run_boss(X_np, prior=False)
            pred = {names[i] for i in bl.extract_mediators(adj, 0, 1)}
        elif method_name == "BOSS_prior":
            adj = bl.run_boss(X_np, prior=True)
            pred = {names[i] for i in bl.extract_mediators(adj, 0, 1)}
        elif method_name == "NOTEARS":
            adj = bl.run_notears(X_np, prior=False)
            pred = {names[i] for i in bl.extract_mediators(adj, 0, 1)}
        elif method_name == "NOTEARS_prior":
            adj = bl.run_notears(X_np, prior=True)
            pred = {names[i] for i in bl.extract_mediators(adj, 0, 1)}
        elif method_name == "DAGMA":
            adj = bl.run_dagma(X_np)
            pred = {names[i] for i in bl.extract_mediators(adj, 0, 1)}
        elif method_name == "DirectLiNGAM_prior":
            adj = bl.run_directlingam(X_np, prior=True, random_state=search_seed)
            pred = {names[i] for i in bl.extract_mediators(adj, 0, 1)}
        elif method_name == "COSMO":
            adj = bl.run_cosmo(X_np, seed=search_seed)
            pred = {names[i] for i in bl.extract_mediators(adj, 0, 1)}
        else:
            raise ValueError(f"Unknown method: {method_name}")

        dt = time.perf_counter() - t0
        met = compute_metrics(truth, pred, universe)
        rows.append(
            {
                "method": method_name,
                "c": c,
                "m": m,
                "p": c + m + 2,
                "Precision": met["Precision"],
                "Recall": met["Recall"],
                "Accuracy": met["Accuracy"],
                "F1": met["F1"],
                "runtime_s": dt,
            }
        )

    df_out = pd.DataFrame(rows)
    elapsed = time.perf_counter() - t_all
    print(
        f"  [{method_name:22s}] "
        f"P={df_out['Precision'].mean():.3f}  "
        f"R={df_out['Recall'].mean():.3f}  "
        f"Acc={df_out['Accuracy'].mean():.3f}  "
        f"F1={df_out['F1'].mean():.3f}  "
        f"({elapsed:.2f}s)",
        flush=True,
    )
    return df_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Tables 3, 4, and 6 on the 100 main synthetic datasets."
    )
    parser.add_argument("--data-dir", type=str, default=str(REPO_ROOT / "data"))
    parser.add_argument(
        "--methods",
        nargs="+",
        default=DEFAULT_FAST_METHODS,
        choices=ALL_LOCAL_METHODS + ["all"],
        help="Methods to run (use 'all' to include slower GES, RCD, and COSMO).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Per-dataset search seed (default: 0)")
    parser.add_argument("--output-dir", type=str, default="", help="Optional directory to save CSV results")
    args = parser.parse_args()

    methods = ALL_LOCAL_METHODS if "all" in args.methods else args.methods
    data_dir = Path(args.data_dir)

    datasets = []
    for c in range(1, 11):
        for m in range(1, 11):
            df = pd.read_csv(data_dir / f"data{c}_{m}.csv")
            names = list(df.columns)
            X_np = df.to_numpy(dtype=np.float64)
            universe = set(names) - {"treatment", "outcome"}
            truth = {col for col in universe if col.startswith("mediator")}
            datasets.append((c, m, df, names, X_np, truth, universe))

    print(f"Running {len(methods)} method(s) on 100 main benchmark datasets (seed={args.seed}):", flush=True)
    all_frames = [_evaluate_method(m_name, datasets, search_seed=args.seed) for m_name in methods]
    df_all = pd.concat(all_frames, ignore_index=True)

    summary = (
        df_all.groupby("method", sort=False)[["Precision", "Recall", "Accuracy", "F1", "runtime_s"]]
        .mean()
        .reset_index()
    )
    print("\n=== Macro-Averaged Summary (100 Main Datasets) ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df_all.to_csv(out_dir / "main_benchmark_per_dataset.csv", index=False)
        summary.to_csv(out_dir / "main_benchmark_summary.csv", index=False)
        print(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()
