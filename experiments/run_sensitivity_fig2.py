# -*- coding: utf-8 -*-
"""
Reproduce Figure 2: 47-point verification-threshold sensitivity analysis
on the 25 independent validation datasets (c, m in {1, 3, 5, 7, 10}, n=1000,
data seeds 10001-10025), averaged across three search seeds (0, 1, 2).
"""

import argparse
import os
import sys
import time
from pathlib import Path

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from cosmi import compute_metrics, run_cosmi
from data import SUBGRID_LEVELS, scm_data_generation, validation_data_seed

GRID_DELTA0 = [0, 0.0001, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1]
GRID_DELTA1 = list(range(600, 1601, 50))
GRID_DELTA2 = [-50, -25, -10, -5, 0, 1, 2, 5, 10, 20, 25, 50, 75, 100, 125, 150, 175, 200]


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Figure 2 47-point sensitivity analysis.")
    parser.add_argument("--data-dir", type=str, default=str(REPO_ROOT / "data"))
    parser.add_argument("--search-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--save-csv", type=str, default="", help="Optional summary CSV output path")
    parser.add_argument("--save-fig", type=str, default="", help="Optional PNG output path for Figure 2")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    t0 = time.perf_counter()
    rows = []

    for idx_c, c in enumerate(SUBGRID_LEVELS):
        for idx_m, m in enumerate(SUBGRID_LEVELS):
            data_seed = validation_data_seed(idx_c, idx_m)
            csv_path = data_dir / f"validation_c{c}_m{m}_z0.csv"
            if csv_path.exists():
                df = pd.read_csv(csv_path)
            else:
                df = scm_data_generation(1000, c, m, seed=data_seed)

            universe = set(df.columns) - {"treatment", "outcome"}
            truth = {col for col in universe if col.startswith("mediator")}

            for sseed in args.search_seeds:
                out = run_cosmi(df, search_seed=sseed, verbose=False)
                tbl = out["verification_table"]

                for factor, grid in [("delta0", GRID_DELTA0), ("delta1", GRID_DELTA1), ("delta2", GRID_DELTA2)]:
                    for val in grid:
                        d0 = float(val) if factor == "delta0" else 0.001
                        d1 = float(val) if factor == "delta1" else 1000.0
                        d2 = float(val) if factor == "delta2" else 2.0
                        if tbl.empty:
                            pred = set()
                        else:
                            mask = (
                                (tbl["a"].abs() >= d0)
                                & (tbl["b_given_T"].abs() >= d0)
                                & (tbl["delta_path"] <= d1)
                                & (tbl["delta_out"] > d2)
                            )
                            pred = set(tbl.loc[mask, "candidate"])
                        met = compute_metrics(truth, pred, universe)
                        rows.append(
                            {
                                "c": c,
                                "m": m,
                                "data_seed": data_seed,
                                "search_seed": sseed,
                                "factor": factor,
                                "value": float(val),
                                "Precision": met["Precision"],
                                "Recall": met["Recall"],
                                "Accuracy": met["Accuracy"],
                                "F1": met["F1"],
                            }
                        )

    df_all = pd.DataFrame(rows)
    avg = (
        df_all.groupby(["factor", "value"], as_index=False)[["Precision", "Recall", "Accuracy", "F1"]]
        .mean()
        .sort_values(["factor", "value"])
        .reset_index(drop=True)
    )

    elapsed = time.perf_counter() - t0
    print(f"Completed 47-point sensitivity scan ({len(df_all)} evaluations) in {elapsed:.2f}s\n")
    for fac, default_v in [("delta0", 0.001), ("delta1", 1000.0), ("delta2", 2.0)]:
        part = avg[avg["factor"] == fac]
        row = part[part["value"].sub(default_v).abs() < 1e-9].iloc[0]
        max_f1 = float(part["F1"].max())
        best_vals = part[part["F1"] >= max_f1 - 1e-12]["value"].tolist()
        print(
            f"  [{fac:6s}] default={default_v:6g} -> "
            f"P={row['Precision']:.3f} R={row['Recall']:.3f} "
            f"Acc={row['Accuracy']:.3f} F1={row['F1']:.3f} | "
            f"peak F1={max_f1:.3f} at {best_vals}"
        )

    if args.save_csv:
        out_csv = Path(args.save_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        avg.to_csv(out_csv, index=False)
        print(f"\nSaved sensitivity summary to {out_csv}")

    if args.save_fig:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), sharey=True)
        panel_meta = [
            ("delta0", r"(a) $\delta_0$ (min standardized slope)", 0.001),
            ("delta1", r"(b) $\delta_1$ (path BIC upper bound)", 1000.0),
            ("delta2", r"(c) $\delta_2$ (outcome BIC gain floor)", 2.0),
        ]
        styles = [
            ("Precision", "#1f77b4", "o"),
            ("Recall", "#ff7f0e", "s"),
            ("Accuracy", "#2ca02c", "^"),
            ("F1", "#d62728", "D"),
        ]
        for ax, (fac, title, default_v) in zip(axes, panel_meta):
            part = avg[avg["factor"] == fac].sort_values("value")
            for col, clr, mk in styles:
                ax.plot(part["value"], part[col], marker=mk, markersize=4, linewidth=1.5, color=clr, label=col)
            ax.axvline(default_v, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
            ax.set_title(title)
            ax.set_ylim(0.0, 1.05)
            ax.grid(True, linestyle=":", alpha=0.4)
        axes[0].set_ylabel("Score (25 val datasets, 3 search seeds)")
        axes[2].legend(loc="lower left", frameon=True)
        fig.tight_layout()
        out_fig = Path(args.save_fig)
        out_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_fig, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved Figure 2 plot to {out_fig}")


if __name__ == "__main__":
    main()
