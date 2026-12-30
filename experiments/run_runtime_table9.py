# -*- coding: utf-8 -*-
"""
Reproduce Table 9: Unified single-threaded CPU wall-clock runtime benchmark
across the 100 main synthetic datasets (n=1000, p in [4, 22]).

Protocol (Section 3.9):
  - Single uncontested process with OMP/OPENBLAS/MKL/NUMEXPR threads pinned to 1.
  - All 100 datasets preloaded into RAM prior to timing (excludes CSV disk I/O).
  - In-process warm-up on data3_3 before timing each method.
  - End-to-end timing covers algorithm fitting plus mediator extraction.
"""

import argparse
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_key] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

import baselines as bl
from cosmi import compute_metrics, run_cosmi


UNIFIED_CPU_METHODS = [
    "COSMI",
    "DirectLiNGAM_prior",
    "GRaSP",
    "BOSS",
    "NOTEARS",
    "DAGMA",
]


def _run_one(method: str, df: pd.DataFrame, names: List[str], X_np: np.ndarray) -> set:
    if method == "COSMI":
        return set(run_cosmi(df, search_seed=0, verbose=False)["mediators"])
    if method == "DirectLiNGAM_prior":
        return {names[i] for i in bl.extract_mediators(bl.run_directlingam(X_np, prior=True), 0, 1)}
    if method == "GRaSP":
        return {names[i] for i in bl.extract_mediators(bl.run_grasp(X_np), 0, 1)}
    if method == "BOSS":
        return {names[i] for i in bl.extract_mediators(bl.run_boss(X_np, prior=False), 0, 1)}
    if method == "BOSS_prior":
        return {names[i] for i in bl.extract_mediators(bl.run_boss(X_np, prior=True), 0, 1)}
    if method == "NOTEARS":
        return {names[i] for i in bl.extract_mediators(bl.run_notears(X_np, prior=False), 0, 1)}
    if method == "NOTEARS_prior":
        return {names[i] for i in bl.extract_mediators(bl.run_notears(X_np, prior=True), 0, 1)}
    if method == "DAGMA":
        return {names[i] for i in bl.extract_mediators(bl.run_dagma(X_np), 0, 1)}
    raise ValueError(f"Unknown timing method: {method}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Table 9 single-threaded CPU runtime benchmark.")
    parser.add_argument("--data-dir", type=str, default=str(REPO_ROOT / "data"))
    parser.add_argument(
        "--methods",
        nargs="+",
        default=UNIFIED_CPU_METHODS,
        choices=UNIFIED_CPU_METHODS + ["BOSS_prior", "NOTEARS_prior"],
    )
    parser.add_argument("--output-csv", type=str, default="", help="Optional CSV output path")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    datasets = []
    for c in range(1, 11):
        for m in range(1, 11):
            df = pd.read_csv(data_dir / f"data{c}_{m}.csv")
            names = list(df.columns)
            X_np = df.to_numpy(dtype=np.float64)
            universe = set(names) - {"treatment", "outcome"}
            truth = {col for col in universe if col.startswith("mediator")}
            datasets.append((c, m, c + m + 2, df, names, X_np, truth, universe))

    # In-process warm-up on data3_3 (index 22)
    _, _, _, df_w, names_w, X_w, _, _ = datasets[22]
    for method in args.methods:
        random.seed(0)
        np.random.seed(0)
        _ = _run_one(method, df_w, names_w, X_w)

    timings: Dict[str, List[float]] = {}
    f1_means: Dict[str, float] = {}

    print("Unified single-threaded CPU timing (100 RAM-preloaded datasets):\n", flush=True)
    print(f"{'Method':22s} {'Total (s)':>10s} {'Mean +/- SD (s)':>18s} {'Median (s)':>11s} {'Rel.':>8s} {'F1':>8s}")
    print("-" * 84)

    cosmi_total = None
    for method in args.methods:
        ts, f1s = [], []
        for _, _, _, df, names, X_np, truth, universe in datasets:
            random.seed(0)
            np.random.seed(0)
            t0 = time.perf_counter()
            pred = _run_one(method, df, names, X_np)
            ts.append(time.perf_counter() - t0)
            f1s.append(compute_metrics(truth, pred, universe)["F1"])

        timings[method] = ts
        f1_means[method] = float(np.mean(f1s))
        tot = float(np.sum(ts))
        if method == "COSMI":
            cosmi_total = tot
        rel_str = f"{tot / cosmi_total:.2f}x" if cosmi_total else "---"
        print(
            f"{method:22s} {tot:10.3f} {np.mean(ts):7.3f} +/- {np.std(ts, ddof=1):6.3f} "
            f"{np.median(ts):11.3f} {rel_str:>8s} {f1_means[method]:8.3f}",
            flush=True,
        )

    if args.output_csv:
        rows = []
        for idx, (c, m, p, _, _, _, _, _) in enumerate(datasets):
            r = {"c": c, "m": m, "p": p, "dataset": f"data{c}_{m}.csv"}
            for method in args.methods:
                r[f"{method}_s"] = timings[method][idx]
            rows.append(r)
        out_path = Path(args.output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"\nSaved per-dataset timings to {out_path}")


if __name__ == "__main__":
    main()
