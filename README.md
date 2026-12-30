# COSMI: Constrained Order Search with Verification for Mediator Identification

Official Python implementation, synthetic data generators, and experiment reproduction scripts for the revised *Information* manuscript:

> **"COSMI: Constrained Order Search with Verification for Mediator Identification"**

## Overview

COSMI identifies candidate mediators between a known treatment $T$ and outcome $Y$ from observational data under an unknown causal topology using a two-stage framework:

- **Stage I — Constrained Variable-Order Search (`gst.py`, `cosmi.py`)**:
  - Uses decomposable Gaussian BIC local scores (`causal-learn==0.1.4.3`, `local_score_BIC_from_cov`, explicit `lambda_value=2`).
  - Caches local parent-set evaluations in per-variable Grow–Shrink Trees (GSTs) initialized from an empty parent set (`required=[]`, `forbidden=[v]`) with strictly descending `grow()` branch caching and stable ascending variable-index tie-breaking.
  - Initializes the ordering to the input column order (swapping $T$ and $Y$ whenever $Y \prec T$) and performs greedy single-variable relocation with complete permutation score evaluation via shared forward-prefix and backward-suffix accumulation (`move_tol=1e-6`, `tie_tol=1e-9`, `stop_tol=1e-9`, `max_passes=200`).
- **Stage II — Order-Guided Candidate Selection & BIC-Based Statistical Verification (`cosmi.py`)**:
  - Extracts non-endpoint variables located strictly between $T$ and $Y$ in the learned feasible ordering $\widehat{\pi}$.
  - Standardizes variables to zero mean and unit variance (`ddof=0`) and verifies each candidate using four OLS-BIC conditions:
    1. $|a_i| \ge \delta_0$ (`delta0 = 0.001`)
    2. $|b_i| \ge \delta_0$ (`delta0 = 0.001`)
    3. $\Delta_{\mathrm{path}} = \mathrm{BIC}(X_i \mid T) + \mathrm{BIC}(Y \mid X_i) - \mathrm{BIC}(Y \mid T) \le \delta_1$ (`delta1 = 1000.0`)
    4. $\Delta_{\mathrm{out}} = \mathrm{BIC}(Y \mid T) - \mathrm{BIC}(Y \mid T, X_i) > \delta_2$ (`delta2 = 2.0`)

## Repository Structure

```text
.
├── cosmi.py                             # Core two-stage COSMI implementation & main 100-dataset CLI
├── gst.py                               # Grow-Shrink Tree (strictly descending grow + shrink caching)
├── data.py                              # Synthetic SCM generators & collision-free seed registry
├── baselines.py                         # Baseline wrappers & multi-hop mediator extraction utilities
├── data/                                # 200 static CSV benchmark datasets (regenerable via data.py)
│   ├── data1_1.csv .. data10_10.csv     # 100 main benchmark datasets (seed=1; Tables 2-4, 6, 9)
│   ├── validation_c*_m*_z0.csv          # 25 validation datasets (seeds 10001-10025; Figure 2)
│   └── negative_c*_m*_z*.csv            # 75 non-mediator Z datasets (seeds 900001-900025; Table 7)
├── experiments/
│   ├── run_main_benchmark.py            # Tables 3, 4, and 6 (main & matched-prior comparisons)
│   ├── run_multiseed_table5.py          # Table 5 (1,000 paired datasets, seeds 300001-301000)
│   ├── run_nonmediator_table7.py        # Table 7 (non-mediator Z robustness, seeds 900001-900025)
│   ├── run_stress_tests_table8.py       # Table 8 (shared common cause U & sequential chain, 700000-700029)
│   ├── run_sensitivity_fig2.py          # Figure 2 (47-point threshold sensitivity scan & plot)
│   ├── run_runtime_table9.py            # Table 9 (unified single-threaded CPU timing benchmark)
│   └── verify_reproduction.py           # Automated invariant & exact reproduction self-check
├── requirements.txt
└── README.md
```

> **Note on repository cleanup**: The superseded legacy script `BossM2.py` has been replaced by the unified, specification-aligned `cosmi.py` and `gst.py` modules.

## Installation

Python 3.11 (tested with Python 3.11.14) and `causal-learn==0.1.4.3` are recommended for exact reproduction:

```bash
pip install -r requirements.txt
```

For the optional `COSMO` baseline, install PyTorch (`torch>=2.0.0`). External neural/ensemble baselines (`DrBO` ICLR 2025 and `CBE-Bayes` ICLR 2026) are run via their official repositories using the fixed hyperparameters documented in Appendix Table A1 of the manuscript.

## Synthetic Data & Collision-Free Seed Registry

All 200 static CSV files in `data/` can be deterministically regenerated via:

```bash
python data.py
```

Each experimental suite uses a strictly disjoint random seed range (`n = 1000` samples per dataset):

| Experiment | Manuscript Reference | Configurations | Data Seeds | Search Seeds |
| :--- | :--- | :--- | :--- | :--- |
| Main benchmark | Tables 2–4, 6, 9 | $10 \times 10$ ($|\mathcal{C}|, |\mathcal{M}| \in \{1,\dots,10\}$) | `1` per config | `0` (reset per dataset) |
| Sensitivity validation | Figure 2 | $5 \times 5$ ($|\mathcal{C}|, |\mathcal{M}| \in \{1,3,5,7,10\}$) | `10001–10025` | `0, 1, 2` (3-seed avg) |
| Multi-seed stability | Table 5 | $10 \text{ repeats} \times 10 \times 10$ (1,000 datasets) | `300001–301000` | `0, 1, 2` (3-seed avg) |
| Stress tests (shared $U$ & sequential) | Table 8 | $4 \text{ scenarios} \times 30$ (120 datasets) | `700000–700029` | `0–29` (paired) |
| Non-mediator $Z$ robustness | Table 7 | $5 \times 5 \times \{1,5,10\}$ (paired with $z=0$) | `900001–900025` | `0, 1, 2` (3-seed avg) |

## Quick Start & Reproducing Paper Results

### 1. Run COSMI on the 100 Main Datasets (Tables 3 & 6)

```bash
python cosmi.py
```

Expected macro-averaged output (`search_seed=0`):
- `COSMI (w/o verification)`: `Precision = 0.527`, `Recall = 1.000`, `Accuracy = 0.529`, `F1 = 0.661`
- `COSMI`: `Precision = 0.907`, `Recall = 0.975`, `Accuracy = 0.893`, `F1 = 0.909`

### 2. Run the Automated Verification Suite

Checks incremental complete-score equivalence (`< 1e-10`), exact Table 3/6 metrics, $10\times$ scale invariance across all 100 main datasets, seed disjointness, and Table 8 DGP correctness:

```bash
python experiments/verify_reproduction.py
```

### 3. Reproduce Individual Tables and Figures

- **Tables 3, 4, and 6 (main & matched $T \prec Y$ prior comparisons)**:
  ```bash
  # Fast local suite (COSMI, DirectLiNGAM, GRaSP, BOSS, NOTEARS, DAGMA)
  python experiments/run_main_benchmark.py

  # Include slower baselines (COSMO, GES, RCD)
  python experiments/run_main_benchmark.py --methods all
  ```
- **Table 5 (1,000-dataset paired stability vs. constrained NOTEARS)**:
  ```bash
  python experiments/run_multiseed_table5.py --workers 4
  ```
- **Table 7 (post-treatment non-mediator $Z$ robustness)**:
  ```bash
  python experiments/run_nonmediator_table7.py
  ```
- **Table 8 (shared common cause $U$ and two-mediator sequential chain stress tests)**:
  ```bash
  python experiments/run_stress_tests_table8.py
  ```
- **Figure 2 (47-point verification-threshold sensitivity scan & plot)**:
  ```bash
  python experiments/run_sensitivity_fig2.py --save-fig results/fig2_sensitivity.png
  ```
- **Table 9 (unified single-threaded CPU runtime benchmark)**:
  ```bash
  python experiments/run_runtime_table9.py
  ```

## Minimal Programmatic API

```python
import pandas as pd
from cosmi import run_cosmi

df = pd.read_csv("data/data5_5.csv")
res = run_cosmi(df, X_name="treatment", Y_name="outcome", search_seed=0)

print("Learned feasible ordering:", res["order"])
print("Stage I candidates (T < X < Y):", res["candidates"])
print("Stage II verified mediators:", res["mediators"])
```
