# -*- coding: utf-8 -*-
"""
Reproduce Table 8: Stress-test evaluation under structural departures from
the independent parallel-mediator benchmark:
  1. Shared observed common cause U (c = 3, 5):
       U ~ N(0, 1), Z = 2T + U + eps_Z, Y = T + sum(C) + M1 + M2 + U + eps_Y
  2. Two-mediator sequential chain (c = 3, 5):
       M1 = 2T + eps_1, M2 = M1 + eps_2, Y = T + sum(C) + M2 + eps_Y

Each scenario evaluates 30 paired instances (data_seed = 700000 + s,
search_seed = s for s = 0..29, n = 1000) comparing full COSMI against
COSMI (w/o verification) sharing the exact same Stage I ordering.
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

import numpy as np
import pandas as pd

from cosmi import compute_metrics, run_cosmi
from data import STRESS_TEST_SCENARIOS, generate_stress_test_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Table 8 shared-cause & sequential stress tests.")
    parser.add_argument("--n-instances", type=int, default=30, help="Paired instances per scenario (default: 30)")
    parser.add_argument("--output-csv", type=str, default="", help="Optional CSV output path")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rows = []

    for scenario in STRESS_TEST_SCENARIOS:
        for s in range(args.n_instances):
            data_seed = 700000 + s
            df = generate_stress_test_dataset(scenario, data_seed=data_seed, n_samples=1000)
            universe = set(df.columns) - {"treatment", "outcome"}
            truth = {col for col in universe if col.startswith("mediator")}
            true_u = {col for col in universe if col.startswith("covariate_")}
            true_z = {col for col in universe if col.startswith("nonmediator")}

            out = run_cosmi(df, search_seed=s, verbose=False)
            pred_full = set(out["mediators"])
            pred_woverif = set(out["candidates"])

            for label, pred in [("COSMI", pred_full), ("w/o verification", pred_woverif)]:
                met = compute_metrics(truth, pred, universe)
                rows.append(
                    {
                        "scenario": scenario,
                        "method": label,
                        "seed_idx": s,
                        "data_seed": data_seed,
                        "Precision": met["Precision"],
                        "Recall": met["Recall"],
                        "Accuracy": met["Accuracy"],
                        "F1": met["F1"],
                        "u_fp": (len(pred & true_u) / len(true_u)) if true_u else np.nan,
                        "z_fp": (len(pred & true_z) / len(true_z)) if true_z else np.nan,
                        "m0_hit": int("mediator0" in pred),
                        "m1_hit": int("mediator1" in pred),
                        "both_hit": int({"mediator0", "mediator1"}.issubset(pred)),
                        "any_m_outside_interval": int(not truth.issubset(pred_woverif)),
                    }
                )

    df_res = pd.DataFrame(rows)
    elapsed = time.perf_counter() - t0
    print(f"Completed Table 8 ({len(df_res) // 2} datasets) in {elapsed:.2f}s\n")
    print(
        f"{'Scenario':18s} {'Method':18s} {'Precision':>15s} {'Recall':>15s} "
        f"{'F1':>15s} {'U FP':>8s} {'Z FP':>8s}"
    )
    print("-" * 102)

    for scenario in STRESS_TEST_SCENARIOS:
        for label in ("COSMI", "w/o verification"):
            sub = df_res[(df_res["scenario"] == scenario) & (df_res["method"] == label)]
            p_str = f"{sub['Precision'].mean():.3f} +/- {sub['Precision'].std(ddof=1):.3f}"
            r_str = f"{sub['Recall'].mean():.3f} +/- {sub['Recall'].std(ddof=1):.3f}"
            f_str = f"{sub['F1'].mean():.3f} +/- {sub['F1'].std(ddof=1):.3f}"
            u_str = "---" if sub["u_fp"].isna().all() else f"{sub['u_fp'].mean() * 100:.1f}%"
            z_str = "---" if sub["z_fp"].isna().all() else f"{sub['z_fp'].mean() * 100:.1f}%"
            print(f"{scenario:18s} {label:18s} {p_str:>15s} {r_str:>15s} {f_str:>15s} {u_str:>8s} {z_str:>8s}")

    print("\nSequential-chain marginal and joint recall (COSMI):")
    for sc in ("sequential_c3", "sequential_c5"):
        sub = df_res[(df_res["scenario"] == sc) & (df_res["method"] == "COSMI")]
        print(
            f"  {sc}: M1={sub['m0_hit'].mean():.3f} ({int(sub['m0_hit'].sum())}/{len(sub)}), "
            f"M2={sub['m1_hit'].mean():.3f} ({int(sub['m1_hit'].sum())}/{len(sub)}), "
            f"both={sub['both_hit'].mean():.3f} ({int(sub['both_hit'].sum())}/{len(sub)})"
        )

    cosmi_rows = df_res[df_res["method"] == "COSMI"]
    print(
        f"\nInstances with >=1 true mediator outside Stage I (T, Y) interval: "
        f"{int(cosmi_rows['any_m_outside_interval'].sum())}/{len(cosmi_rows)}"
    )

    if args.output_csv:
        out_path = Path(args.output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_res.to_csv(out_path, index=False)
        print(f"Saved Table 8 results to {out_path}")


if __name__ == "__main__":
    main()
