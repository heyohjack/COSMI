# -*- coding: utf-8 -*-
"""
Synthetic structural causal model (SCM) data generators for all experiments in:
  "COSMI: Constrained Order Search with Verification for Mediator Identification"

Seed registry (zero overlap across experimental suites):
  - Main 10x10 benchmark (Tables 2-4, 6, 9):
      c, m in {1..10}, n = 1000, data_seed = 1
  - Validation set for sensitivity analysis (Figure 2):
      c, m in {1, 3, 5, 7, 10}, n = 1000, data_seed = 10001..10025
  - Paired multi-seed stability benchmark (Table 5):
      10 repeats x 10x10 grid = 1,000 datasets, n = 1000,
      data_seed = 300000 + 100*repeat_idx + 10*(c - 1) + m (300001..301000)
  - Shared common-cause and sequential-chain stress tests (Table 8):
      4 scenarios x 30 paired instances = 120 datasets, n = 1000,
      data_seed = 700000 + s (s = 0..29), non-endpoint columns permuted by data_seed + 99999
  - Post-treatment non-mediator (Z) robustness benchmark (Table 7):
      c, m in {1, 3, 5, 7, 10}, z in {1, 5, 10} (paired with z = 0 reference),
      n = 1000, collision-free data_seed = 900001..900025
"""

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

SUBGRID_LEVELS: List[int] = [1, 3, 5, 7, 10]
NONMEDIATOR_Z_LEVELS: List[int] = [1, 5, 10]
STRESS_TEST_SCENARIOS: List[str] = [
    "shared_cause_c3",
    "shared_cause_c5",
    "sequential_c3",
    "sequential_c5",
]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def validation_data_seed(idx_c: int, idx_m: int) -> int:
    """Seed formula for Figure 2 validation datasets (10001..10025)."""
    return 10001 + 5 * idx_c + idx_m


def multiseed_data_seed(repeat_idx: int, c: int, m: int) -> int:
    """Seed formula for Table 5 paired multi-seed datasets (300001..301000)."""
    return 300000 + 100 * repeat_idx + 10 * (c - 1) + m


def nonmediator_data_seed(idx_c: int, idx_m: int) -> int:
    """Collision-free seed formula for Table 7 non-mediator Z datasets (900001..900025)."""
    return 900001 + 5 * idx_c + idx_m


def scm_data_generation(
    n_samples: int,
    n_confounder: int,
    n_mediator: int,
    seed: int = 1,
    n_nonmediator_z: int = 0,
) -> pd.DataFrame:
    """
    Generate observational data from the binary-treatment, linear-Gaussian SCM
    described in Section 3.1 (optionally appending post-treatment non-mediators Z).
    """
    rng = np.random.RandomState(seed)

    # Exogenous treatment noise and confounders
    u_t = rng.normal(0.0, 1.0, n_samples)
    confounders = [rng.normal(0.0, 1.0, n_samples) for _ in range(n_confounder)]

    # Binary logistic-Bernoulli treatment
    treatment_score = sum(confounders) + u_t
    p = sigmoid(treatment_score)
    treatment = rng.binomial(1, p)

    # Parallel linear-Gaussian mediators
    mediators = [2.0 * treatment + rng.normal(0.0, 1.0, n_samples) for _ in range(n_mediator)]

    # Linear-Gaussian outcome
    u_y = rng.normal(0.0, 1.0, n_samples)
    outcome = treatment + sum(confounders) + sum(mediators) + u_y

    data = {
        "treatment": treatment,
        "outcome": outcome,
    }
    for i, m_vec in enumerate(mediators):
        data[f"mediator{i}"] = m_vec
    for i, c_vec in enumerate(confounders):
        data[f"confounder{i}"] = c_vec
    for k in range(n_nonmediator_z):
        data[f"nonmediator{k}"] = 2.0 * treatment + rng.normal(0.0, 1.0, n_samples)

    return pd.DataFrame(data)


def generate_stress_test_dataset(
    scenario: str,
    data_seed: int,
    n_samples: int = 1000,
) -> pd.DataFrame:
    """
    Generate one dataset for the Section 3.7 / Table 8 stress tests:
      - 'shared_cause_c3' / 'shared_cause_c5':
          Two parallel mediators (M_j = 2T + eps), observed common cause U ~ N(0,1),
          non-mediator Z = 2T + U + eps_Z, and outcome Y = T + sum(C) + M1 + M2 + U + eps_Y.
      - 'sequential_c3' / 'sequential_c5':
          Two-mediator sequential chain T -> M1 -> M2 -> Y with direct effect T -> Y:
          M1 = 2T + eps_1, M2 = M1 + eps_2, Y = T + sum(C) + M2 + eps_Y.

    Non-endpoint columns are randomly permuted using `np.random.default_rng(data_seed + 99999)`.
    """
    rng = np.random.RandomState(data_seed)

    if scenario in ("shared_cause_c3", "shared_cause_c5"):
        c = 3 if scenario.endswith("c3") else 5
        m = 2
        u_t = rng.normal(size=n_samples)
        cs = [rng.normal(size=n_samples) for _ in range(c)]
        u_cov = rng.normal(size=n_samples)
        t = rng.binomial(1, sigmoid(sum(cs) + u_t))
        ms = [2.0 * t + rng.normal(size=n_samples) for _ in range(m)]
        z0 = 2.0 * t + u_cov + rng.normal(size=n_samples)
        y = t + sum(cs) + sum(ms) + u_cov + rng.normal(size=n_samples)

        data = {"treatment": t, "outcome": y}
        for j, m_vec in enumerate(ms):
            data[f"mediator{j}"] = m_vec
        for k, c_vec in enumerate(cs):
            data[f"confounder{k}"] = c_vec
        data["covariate_U"] = u_cov
        data["nonmediator0"] = z0
    elif scenario in ("sequential_c3", "sequential_c5"):
        c = 3 if scenario.endswith("c3") else 5
        u_t = rng.normal(size=n_samples)
        cs = [rng.normal(size=n_samples) for _ in range(c)]
        t = rng.binomial(1, sigmoid(sum(cs) + u_t))
        m0 = 2.0 * t + rng.normal(size=n_samples)
        m1 = 1.0 * m0 + rng.normal(size=n_samples)
        y = t + sum(cs) + m1 + rng.normal(size=n_samples)

        data = {"treatment": t, "outcome": y, "mediator0": m0, "mediator1": m1}
        for k, c_vec in enumerate(cs):
            data[f"confounder{k}"] = c_vec
    else:
        raise ValueError(f"Unknown stress-test scenario: {scenario}")

    df = pd.DataFrame(data)
    rng_col = np.random.default_rng(data_seed + 99999)
    others = [col for col in df.columns if col not in ("treatment", "outcome")]
    return df[["treatment", "outcome"] + list(rng_col.permutation(others))]


def generate_all_static_datasets(data_dir: str = "data") -> None:
    """
    Generate the 200 static CSV datasets bundled in `data/`:
      1. 100 main benchmark datasets: data{c}_{m}.csv (seed=1)
      2. 25 validation datasets: validation_c{c}_m{m}_z0.csv (seeds 10001..10025)
      3. 75 post-treatment non-mediator (Z) datasets: negative_c{c}_m{m}_z{z}.csv (seeds 900001..900025)
    """
    out = Path(data_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Main 10x10 benchmark (Section 3.1; Tables 2-4, 6, 9)
    for c in range(1, 11):
        for m in range(1, 11):
            df = scm_data_generation(1000, c, m, seed=1)
            df.to_csv(out / f"data{c}_{m}.csv", index=False)

    # 2. Validation datasets for sensitivity analysis (Section 3.8; Figure 2)
    for idx_c, c in enumerate(SUBGRID_LEVELS):
        for idx_m, m in enumerate(SUBGRID_LEVELS):
            seed = validation_data_seed(idx_c, idx_m)
            df = scm_data_generation(1000, c, m, seed=seed)
            df.to_csv(out / f"validation_c{c}_m{m}_z0.csv", index=False)

    # 3. Post-treatment non-mediator (Z) datasets (Section 3.6; Table 7, collision-free seeds 900001..900025)
    for z in NONMEDIATOR_Z_LEVELS:
        for idx_c, c in enumerate(SUBGRID_LEVELS):
            for idx_m, m in enumerate(SUBGRID_LEVELS):
                seed = nonmediator_data_seed(idx_c, idx_m)
                df = scm_data_generation(1000, c, m, seed=seed, n_nonmediator_z=z)
                df.to_csv(out / f"negative_c{c}_m{m}_z{z}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate COSMI synthetic benchmark CSV datasets.")
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory for CSV files")
    args = parser.parse_args()
    generate_all_static_datasets(args.output_dir)
    print(f"Generated 200 datasets (100 main + 25 validation + 75 non-mediator Z) in '{args.output_dir}'.")


if __name__ == "__main__":
    main()
