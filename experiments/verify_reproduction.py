# -*- coding: utf-8 -*-
"""
Verification suite checking core COSMI invariants and exact manuscript reproducibility:
  1. Incremental complete-score move evaluation vs brute-force permutation scoring (< 1e-10).
  2. Exact Table 3 / Table 6 reproduction on the 100 main benchmark datasets (seed=0).
  3. Scale invariance across all 100 main datasets when non-endpoint variables are scaled x10.
  4. Table 7 collision-free seed verification (900001-900025 disjoint from 10001-10025 & 300001-301000).
  5. Table 8 shared-cause (+U in Y) and sequential-chain DGP smoke verification.
"""

import os
import random
import sys
from pathlib import Path

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from cosmi import (
    compute_full_move_scores,
    compute_metrics,
    global_order_score,
    make_score_class,
    run_cosmi,
)
from data import (
    STRESS_TEST_SCENARIOS,
    SUBGRID_LEVELS,
    generate_stress_test_dataset,
    multiseed_data_seed,
    nonmediator_data_seed,
    scm_data_generation,
    validation_data_seed,
)
from gst import GST


def check_move_scores(data_dir: Path) -> None:
    checked = 0
    max_err = 0.0
    for c, m in [(1, 1), (3, 3), (5, 5), (7, 5), (10, 10)]:
        df = pd.read_csv(data_dir / f"data{c}_{m}.csv")
        X_np = df.to_numpy(dtype=np.float64)
        p = X_np.shape[1]
        score = make_score_class(X_np, "local_score_BIC_from_cov", {"lambda_value": 2})
        gsts = [GST(v, score) for v in range(p)]

        rng = random.Random(42 + c * 100 + m)
        perm = list(range(p))
        rng.shuffle(perm)
        if perm.index(0) > perm.index(1):
            i0, i1 = perm.index(0), perm.index(1)
            perm[i0], perm[i1] = perm[i1], perm[i0]

        for order in (list(range(p)), perm):
            for v in range(min(p, 6)):
                i = order.index(v)
                inc = compute_full_move_scores(v, order, gsts)
                for j in range(p + 1):
                    trial = order.copy()
                    trial.remove(v)
                    trial.insert(j - int(j > i), v)
                    if trial.index(0) >= trial.index(1):
                        continue
                    bf = global_order_score(trial, gsts)
                    max_err = max(max_err, abs(float(inc[j]) - bf))
                    checked += 1

    assert checked >= 50 and max_err < 1e-10, f"Move score check failed: max_err={max_err}"
    print(f"[PASS] Move-score equivalence: {checked} feasible slots, max_abs_err={max_err:.2e}")


def check_main100_and_scale_invariance(data_dir: Path) -> None:
    full_metrics = []
    woverif_metrics = []
    scale_diffs = 0

    for c in range(1, 11):
        for m in range(1, 11):
            df = pd.read_csv(data_dir / f"data{c}_{m}.csv")
            universe = set(df.columns) - {"treatment", "outcome"}
            truth = {col for col in universe if col.startswith("mediator")}

            out = run_cosmi(df, search_seed=0, verbose=False)
            full_metrics.append(compute_metrics(truth, set(out["mediators"]), universe))
            woverif_metrics.append(compute_metrics(truth, set(out["candidates"]), universe))

            df_x10 = df.copy()
            for col in df_x10.columns:
                if col not in ("treatment", "outcome"):
                    df_x10[col] = df_x10[col] * 10.0
            out_x10 = run_cosmi(df_x10, search_seed=0, verbose=False)
            if set(out["mediators"]) != set(out_x10["mediators"]) or set(out["candidates"]) != set(out_x10["candidates"]):
                scale_diffs += 1

    df_full = pd.DataFrame(full_metrics)
    df_wov = pd.DataFrame(woverif_metrics)

    full_summary = {k: round(float(df_full[k].mean()), 3) for k in ("Precision", "Recall", "Accuracy", "F1")}
    wov_summary = {k: round(float(df_wov[k].mean()), 3) for k in ("Precision", "Recall", "Accuracy", "F1")}

    assert full_summary == {"Precision": 0.907, "Recall": 0.975, "Accuracy": 0.893, "F1": 0.909}, (
        f"COSMI main100 mismatch: {full_summary}"
    )
    assert wov_summary == {"Precision": 0.527, "Recall": 1.000, "Accuracy": 0.529, "F1": 0.661}, (
        f"COSMI w/o verification mismatch: {wov_summary}"
    )
    assert scale_diffs == 0, f"Scale invariance x10 failed on {scale_diffs}/100 datasets"

    print(f"[PASS] Main 100 COSMI:            {full_summary}")
    print(f"[PASS] Main 100 w/o verification: {wov_summary}")
    print("[PASS] x10 scale invariance:      100/100 identical")


def check_seed_disjointness_and_dgp(data_dir: Path) -> None:
    main_seeds = {1}
    val_seeds = {validation_data_seed(ic, im) for ic in range(5) for im in range(5)}
    t5_seeds = {multiseed_data_seed(r, c, m) for r in range(10) for c in range(1, 11) for m in range(1, 11)}
    t7_seeds = {nonmediator_data_seed(ic, im) for ic in range(5) for im in range(5)}
    t8_seeds = {700000 + s for s in range(30)}

    all_sets = [main_seeds, val_seeds, t5_seeds, t7_seeds, t8_seeds]
    total_count = sum(len(s) for s in all_sets)
    union_count = len(set().union(*all_sets))
    assert total_count == union_count, "Seed sets are not mutually disjoint!"
    assert val_seeds == set(range(10001, 10026))
    assert t7_seeds == set(range(900001, 900026))

    # Verify bundled negative_c1_m1_z1.csv matches new seed 900001 (not 10001)
    neg_csv = data_dir / "negative_c1_m1_z1.csv"
    if neg_csv.exists():
        df_disk = pd.read_csv(neg_csv)
        df_gen = scm_data_generation(1000, 1, 1, seed=900001, n_nonmediator_z=1)
        max_diff = float(np.max(np.abs(df_disk.to_numpy() - df_gen.to_numpy())))
        assert max_diff < 1e-12, f"Bundled negative_c1_m1_z1.csv does not match seed 900001 (diff={max_diff})"

    # Verify Table 8 shared-cause DGP includes +U term in Y (slope of Y on U ~ +1 given T, C, M)
    df_sc = generate_stress_test_dataset("shared_cause_c3", data_seed=700000, n_samples=5000)
    predictors = [c for c in df_sc.columns if c not in ("outcome", "nonmediator0")]
    X_reg = np.column_stack([np.ones(len(df_sc)), df_sc[predictors].to_numpy()])
    beta, *_ = np.linalg.lstsq(X_reg, df_sc["outcome"].to_numpy(), rcond=None)
    u_coef = float(beta[1 + predictors.index("covariate_U")])
    assert abs(u_coef - 1.0) < 0.08, f"Expected U coefficient ~1.0 in Y, got {u_coef:.3f}"

    for sc in STRESS_TEST_SCENARIOS:
        df_t8 = generate_stress_test_dataset(sc, data_seed=700000, n_samples=1000)
        out = run_cosmi(df_t8, search_seed=0, verbose=False)
        assert out["order"].index("treatment") < out["order"].index("outcome")

    print(f"[PASS] Seed disjointness:         {union_count} unique seeds across all 5 suites (0 overlap)")
    print(f"[PASS] Table 8 DGP & smoke test:  shared-cause U->Y coef={u_coef:.3f}, all 4 scenarios OK")


def main() -> None:
    data_dir = REPO_ROOT / "data"
    check_move_scores(data_dir)
    check_main100_and_scale_invariance(data_dir)
    check_seed_disjointness_and_dgp(data_dir)
    print("\nAll verification checks passed.")


if __name__ == "__main__":
    main()
