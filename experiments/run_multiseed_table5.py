# -*- coding: utf-8 -*-
"""
Reproduce Table 5: Paired multi-seed stability comparison between COSMI
(3-search-seed average, seed=0, 1, 2) and constrained NOTEARS (with T < Y)
across 10 independent data-generation runs x 100 configurations
(1,000 datasets, data seeds 300001-301000).
"""

import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from scipy import stats

from baselines import extract_mediators, run_notears
from cosmi import compute_metrics, run_cosmi
from data import multiseed_data_seed, scm_data_generation


def _worker_dataset(args: Tuple[int, int, int, Tuple[int, ...]]) -> Dict[str, float]:
    repeat_idx, c, m, search_seeds = args
    data_seed = multiseed_data_seed(repeat_idx, c, m)
    df = scm_data_generation(1000, c, m, seed=data_seed)
    names = list(df.columns)
    X_np = df.to_numpy(dtype=np.float64)
    universe = set(names) - {"treatment", "outcome"}
    truth = {col for col in universe if col.startswith("mediator")}

    # Constrained NOTEARS (deterministic given dataset)
    adj_nt = run_notears(X_np, prior=True, t_idx=0, y_idx=1)
    pred_nt = {names[i] for i in extract_mediators(adj_nt, 0, 1)}
    met_nt = compute_metrics(truth, pred_nt, universe)

    # COSMI across search seeds (default: 0, 1, 2)
    f1_by_seed = {}
    p_vals, r_vals, acc_vals, f1_vals = [], [], [], []
    for s in search_seeds:
        out = run_cosmi(df, search_seed=s, verbose=False)
        met = compute_metrics(truth, set(out["mediators"]), universe)
        f1_by_seed[s] = met["F1"]
        p_vals.append(met["Precision"])
        r_vals.append(met["Recall"])
        acc_vals.append(met["Accuracy"])
        f1_vals.append(met["F1"])

    row = {
        "repeat": repeat_idx,
        "c": c,
        "m": m,
        "data_seed": data_seed,
        "cosmi_precision": float(np.mean(p_vals)),
        "cosmi_recall": float(np.mean(r_vals)),
        "cosmi_accuracy": float(np.mean(acc_vals)),
        "cosmi_f1": float(np.mean(f1_vals)),
        "notears_f1": met_nt["F1"],
    }
    for s, v in f1_by_seed.items():
        row[f"cosmi_f1_seed{s}"] = v
    return row


def summarize_paired_runs(df: pd.DataFrame, cosmi_col: str = "cosmi_f1") -> Dict[str, float]:
    rep = df.groupby("repeat", as_index=False)[[cosmi_col, "notears_f1"]].mean()
    diff = rep[cosmi_col] - rep["notears_f1"]
    n_rep = len(diff)
    mean_d = float(diff.mean())
    sd_d = float(diff.std(ddof=1)) if n_rep > 1 else 0.0
    ci_half = float(stats.t.ppf(0.975, n_rep - 1) * sd_d / math.sqrt(n_rep)) if n_rep > 1 else 0.0
    t_stat, p_t = stats.ttest_rel(rep[cosmi_col], rep["notears_f1"]) if n_rep > 1 else (0.0, 1.0)
    try:
        _, p_w = stats.wilcoxon(rep[cosmi_col], rep["notears_f1"]) if n_rep > 1 else (0.0, 1.0)
    except ValueError:
        p_w = 1.0

    low = df[df["m"] <= 3]
    high = df[df["m"] >= 4]
    d_ds = df[cosmi_col] - df["notears_f1"]
    cfg_d = df.assign(_d=d_ds).groupby(["c", "m"])["_d"].mean()

    return {
        "cosmi_mean": float(rep[cosmi_col].mean()),
        "cosmi_sd": float(rep[cosmi_col].std(ddof=1)) if n_rep > 1 else 0.0,
        "cosmi_min": float(rep[cosmi_col].min()),
        "cosmi_max": float(rep[cosmi_col].max()),
        "notears_mean": float(rep["notears_f1"].mean()),
        "notears_sd": float(rep["notears_f1"].std(ddof=1)) if n_rep > 1 else 0.0,
        "notears_min": float(rep["notears_f1"].min()),
        "notears_max": float(rep["notears_f1"].max()),
        "diff_mean": mean_d,
        "diff_sd": sd_d,
        "diff_min": float(diff.min()),
        "diff_max": float(diff.max()),
        "ci95_low": mean_d - ci_half,
        "ci95_high": mean_d + ci_half,
        "paired_t": float(t_stat),
        "paired_p": float(p_t),
        "wilcoxon_p": float(p_w),
        "positive_repeats": int((diff > 1e-12).sum()),
        "n_repeats": int(n_rep),
        "low_m_cosmi": float(low[cosmi_col].mean()),
        "low_m_notears": float(low["notears_f1"].mean()),
        "low_m_diff": float(low[cosmi_col].mean() - low["notears_f1"].mean()),
        "high_m_cosmi": float(high[cosmi_col].mean()),
        "high_m_notears": float(high["notears_f1"].mean()),
        "high_m_diff": float(high[cosmi_col].mean() - high["notears_f1"].mean()),
        "cfg_wins": int((cfg_d > 1e-12).sum()),
        "cfg_ties": int((cfg_d.abs() <= 1e-12).sum()),
        "cfg_losses": int((cfg_d < -1e-12).sum()),
        "ds_wins": int((d_ds > 1e-12).sum()),
        "ds_ties": int((d_ds.abs() <= 1e-12).sum()),
        "ds_losses": int((d_ds < -1e-12).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Table 5 paired multi-seed benchmark.")
    parser.add_argument("--repeats", type=int, default=10, help="Number of 100-config repeats (default: 10)")
    parser.add_argument("--search-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4)")
    parser.add_argument("--output-dir", type=str, default="", help="Optional output directory for CSVs")
    args = parser.parse_args()

    search_seeds = tuple(args.search_seeds)
    tasks = [
        (rep, c, m, search_seeds)
        for rep in range(args.repeats)
        for c in range(1, 11)
        for m in range(1, 11)
    ]

    print(
        f"Running Table 5 benchmark: {len(tasks)} paired datasets "
        f"(repeats={args.repeats}, search_seeds={list(search_seeds)}, workers={args.workers})...",
        flush=True,
    )
    t0 = time.perf_counter()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(_worker_dataset, tasks))
    else:
        rows = [_worker_dataset(t) for t in tasks]

    df = pd.DataFrame(rows).sort_values(["repeat", "c", "m"]).reset_index(drop=True)
    stats_avg = summarize_paired_runs(df, "cosmi_f1")
    elapsed = time.perf_counter() - t0

    print(f"\nCompleted {len(df)} datasets in {elapsed:.1f}s")
    print(f"  COSMI (3-seed avg):   {stats_avg['cosmi_mean']:.3f} +/- {stats_avg['cosmi_sd']:.3f} "
          f"(range {stats_avg['cosmi_min']:.3f}-{stats_avg['cosmi_max']:.3f})")
    print(f"  Constrained NOTEARS:  {stats_avg['notears_mean']:.3f} +/- {stats_avg['notears_sd']:.3f} "
          f"(range {stats_avg['notears_min']:.3f}-{stats_avg['notears_max']:.3f})")
    print(f"  Paired Delta F1:      {stats_avg['diff_mean']:+.4f} +/- {stats_avg['diff_sd']:.4f} "
          f"(95% CI [{stats_avg['ci95_low']:+.4f}, {stats_avg['ci95_high']:+.4f}])")
    print(f"  Paired t={stats_avg['paired_t']:.3f}, p={stats_avg['paired_p']:.3e} | "
          f"Wilcoxon p={stats_avg['wilcoxon_p']:.5f} | "
          f"Leads in {stats_avg['positive_repeats']}/{stats_avg['n_repeats']} runs")
    print(f"  Low-mediator (m=1-3): COSMI={stats_avg['low_m_cosmi']:.3f} vs NOTEARS={stats_avg['low_m_notears']:.3f} "
          f"(diff={stats_avg['low_m_diff']:+.4f})")
    print(f"  Multi-med (m=4-10):   COSMI={stats_avg['high_m_cosmi']:.3f} vs NOTEARS={stats_avg['high_m_notears']:.3f} "
          f"(diff={stats_avg['high_m_diff']:+.4f})")
    print(f"  Config W/T/L: {stats_avg['cfg_wins']}/{stats_avg['cfg_ties']}/{stats_avg['cfg_losses']} | "
          f"Dataset W/T/L: {stats_avg['ds_wins']}/{stats_avg['ds_ties']}/{stats_avg['ds_losses']}")

    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "table5_multiseed_per_dataset.csv", index=False)
        print(f"\nSaved Table 5 results to {out_dir}")


if __name__ == "__main__":
    main()
