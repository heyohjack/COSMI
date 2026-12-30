# -*- coding: utf-8 -*-
"""
COSMI: Constrained Order Search with Verification for Mediator Identification.

Implements the complete two-stage COSMI framework described in Section 2,
Algorithms 1-3, and Appendix Table A1 of the manuscript:

  Stage I (Constrained Variable-Order Search):
    - Decomposable Gaussian BIC local scores via causal-learn 0.1.4.3
      `local_score_BIC_from_cov` with explicit `lambda_value=2`.
    - Per-variable Grow-Shrink Trees (GST) rooted at the empty parent set
      (`required=[]`, `forbidden=[v]`) with strictly descending branch caching
      and ascending variable-index tie-breaking.
    - Input column-order initialization with explicit T < Y swap if Y precedes T.
    - Complete permutation score evaluation across all insertion slots via
      shared forward-prefix and backward-suffix accumulation.
    - Move acceptance tolerance `move_tol=1e-6`, near-tie tolerance `tie_tol=1e-9`,
      pass-stop tolerance `stop_tol=1e-9`, and maximum passes `max_passes=200`.

  Stage II (Order-Guided Candidate Selection & BIC-Based Statistical Verification):
    - Extracts non-endpoint variables positioned strictly between T and Y in the
      learned feasible ordering.
    - Standardizes variables to zero mean and unit variance (`ddof=0`) and
      applies four OLS-BIC verification conditions:
        (i)   |a_i| >= delta0  (default 0.001)
        (ii)  |b_i| >= delta0  (default 0.001)
        (iii) Delta_path = BIC(X_i | T) + BIC(Y | X_i) - BIC(Y | T) <= delta1 (default 1000.0)
        (iv)  Delta_out  = BIC(Y | T) - BIC(Y | T, X_i) > delta2             (default 2.0)
"""

import argparse
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import numpy as np
import pandas as pd

from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.GraphNode import GraphNode
from causallearn.score.LocalScoreFunction import (
    local_score_BDeu,
    local_score_BIC_from_cov,
    local_score_cv_general,
    local_score_cv_multi,
    local_score_marginal_general,
    local_score_marginal_multi,
)
from causallearn.score.LocalScoreFunctionClass import LocalScoreClass

from gst import GST


# ==============================================================================
# Local Score Construction
# ==============================================================================
def make_score_class(
    X: np.ndarray,
    score_func: str = "local_score_BIC_from_cov",
    parameters: Optional[Dict[str, Any]] = None,
) -> LocalScoreClass:
    """Construct a causal-learn LocalScoreClass (defaults to BIC_from_cov with lambda=2)."""
    if score_func in ("local_score_BIC", "local_score_BIC_from_cov"):
        if score_func == "local_score_BIC":
            warnings.warn("Using 'local_score_BIC_from_cov' instead for efficiency")
        if parameters is None:
            parameters = {"lambda_value": 2}
        return LocalScoreClass(data=X, local_score_fun=local_score_BIC_from_cov, parameters=parameters)
    if score_func == "local_score_BDeu":
        return LocalScoreClass(data=X, local_score_fun=local_score_BDeu, parameters=None)
    if score_func == "local_score_CV_general":
        if parameters is None:
            parameters = {"kfold": 10, "lambda": 0.01}
        return LocalScoreClass(data=X, local_score_fun=local_score_cv_general, parameters=parameters)
    if score_func == "local_score_marginal_general":
        return LocalScoreClass(data=X, local_score_fun=local_score_marginal_general, parameters={})
    if score_func == "local_score_CV_multi":
        if parameters is None:
            parameters = {"kfold": 10, "lambda": 0.01, "dlabel": {f"{i}": i for i in range(X.shape[1])}}
        return LocalScoreClass(data=X, local_score_fun=local_score_cv_multi, parameters=parameters)
    if score_func == "local_score_marginal_multi":
        if parameters is None:
            parameters = {"dlabel": {f"{i}": i for i in range(X.shape[1])}}
        return LocalScoreClass(data=X, local_score_fun=local_score_marginal_multi, parameters=parameters)
    raise ValueError(f"Unknown score function: {score_func}")


# ==============================================================================
# Stage I: Constrained Variable-Order Search (Algorithm 3)
# ==============================================================================
def global_order_score(order: List[int], gsts: List[GST]) -> float:
    """Compute the full permutation score L(pi) as the sum of GST-cached local scores."""
    prefix: List[int] = []
    total = 0.0
    for w in order:
        total += float(gsts[w].trace(prefix))
        prefix.append(w)
    return float(total)


def _reversed_enumerate(seq: List[int], j: int):
    for w in reversed(seq):
        yield j, w
        j -= 1


def compute_full_move_scores(v: int, order: List[int], gsts: List[GST]) -> np.ndarray:
    """
    Compute the complete permutation score L(tilde_pi^(j)) for every insertion slot
    j in {0, ..., p} of variable v using shared forward-prefix and backward-suffix passes.
    """
    p = len(order)
    scores = np.zeros(p + 1, dtype=np.float64)

    prefix: List[int] = []
    s = 0.0
    for j, w in enumerate(order):
        scores[j] = gsts[v].trace(prefix) + s
        if v != w:
            s += gsts[w].trace(prefix)
            prefix.append(w)
    scores[p] = gsts[v].trace(prefix) + s

    prefix.append(v)
    s = 0.0
    for j, w in _reversed_enumerate(order, p - 1):
        if v != w:
            prefix.remove(w)
            s += gsts[w].trace(prefix)
        scores[j] += s

    return scores


def _better_mutation_constrained(
    v: int,
    order: List[int],
    gsts: List[GST],
    must_before: Optional[Tuple[int, int]],
    move_tol: float = 1e-6,
    tie_tol: float = 1e-9,
) -> bool:
    """
    Evaluate all feasible re-insertion slots for variable v under the T < Y constraint.
    Accepts the move iff max feasible complete score exceeds the current score by > move_tol,
    selecting the earliest feasible slot within tie_tol of the maximum feasible score.
    """
    i = order.index(v)
    p = len(order)
    scores = compute_full_move_scores(v, order, gsts)

    allowed: List[int] = []
    for j in range(p + 1):
        trial = order.copy()
        trial.remove(v)
        trial.insert(j - int(j > i), v)
        if must_before is None or trial.index(must_before[0]) < trial.index(must_before[1]):
            allowed.append(j)

    if not allowed:
        return False

    max_s = max(scores[k] for k in allowed)
    if max_s <= scores[i] + move_tol:
        return False

    best = next(k for k in allowed if scores[k] >= max_s - tie_tol)
    order.remove(v)
    order.insert(best - int(best > i), v)
    return True


def best_order_with_constraint(
    X: np.ndarray,
    node_names: List[str],
    score_func: str = "local_score_BIC_from_cov",
    parameters: Optional[Dict[str, Any]] = None,
    X_name: Optional[str] = "treatment",
    Y_name: Optional[str] = "outcome",
    max_passes: int = 200,
    move_tol: float = 1e-6,
    tie_tol: float = 1e-9,
    stop_tol: float = 1e-9,
    verbose: bool = False,
) -> Tuple[List[int], Dict[str, int]]:
    """
    Learn a high-scoring variable ordering satisfying X_name < Y_name via greedy
    complete-score variable relocation over GST-cached local scores.
    """
    _, p = X.shape
    score = make_score_class(X, score_func, parameters)
    name_to_idx = {name: i for i, name in enumerate(node_names)}
    x_var = name_to_idx[X_name] if X_name is not None else None
    y_var = name_to_idx[Y_name] if Y_name is not None else None
    must_before = (x_var, y_var) if (x_var is not None and y_var is not None) else None

    # Initialize to input column order; swap T and Y if Y precedes T
    order = list(range(p))
    if must_before is not None:
        ix, iy = order.index(must_before[0]), order.index(must_before[1])
        if ix >= iy:
            order[ix], order[iy] = order[iy], order[ix]

    gsts = [GST(v, score) for v in range(p)]
    variables = list(range(p))

    t0 = time.perf_counter()
    prev_global = global_order_score(order, gsts)

    for pass_id in range(1, max_passes + 1):
        improved = False
        random.shuffle(variables)

        for v in variables:
            if _better_mutation_constrained(
                v, order, gsts, must_before, move_tol=move_tol, tie_tol=tie_tol
            ):
                improved = True

        curr_global = global_order_score(order, gsts)
        if verbose:
            sys.stdout.write(f"\rOrder search pass #{pass_id:3d} | score: {curr_global:.6f}  ")
            sys.stdout.flush()

        if not improved or curr_global <= prev_global + stop_tol:
            break
        prev_global = curr_global

    if verbose:
        dt = time.perf_counter() - t0
        sys.stdout.write(f"\nOrder search completed in {dt:.3f}s\n")
        sys.stdout.flush()

    if must_before is not None:
        assert order.index(must_before[0]) < order.index(must_before[1]), "T < Y constraint violated"

    return order, name_to_idx


# ==============================================================================
# Stage II: Order-Guided Candidate Selection & BIC-Based Statistical Verification
# ==============================================================================
def _ols_bic(y: np.ndarray, X: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute lower-is-better OLS BIC with an explicit intercept and RSS floor 1e-12."""
    y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    X = np.asarray(X, dtype=np.float64)
    n = y.shape[0]
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    Xc = np.column_stack([np.ones((n, 1), dtype=np.float64), X])
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    resid = y - Xc @ beta
    rss = max(float((resid.T @ resid).item()), 1e-12)
    k = Xc.shape[1]
    bic = n * np.log(rss / n) + k * np.log(n)
    return float(bic), beta.flatten()


def verify_candidates(
    df: pd.DataFrame,
    candidates: List[str],
    X_name: str = "treatment",
    Y_name: str = "outcome",
    delta0: float = 1e-3,
    delta1: float = 1000.0,
    delta2: float = 2.0,
    standardize: bool = True,
) -> pd.DataFrame:
    """
    Evaluate candidate mediators via Stage II standardized OLS-BIC verification.

    A candidate X_i is retained iff all four conditions hold:
      (1) |a_i| >= delta0  (standardized slope of X_i on T)
      (2) |b_i| >= delta0  (partial standardized slope of X_i in Y ~ T + X_i)
      (3) Delta_path = BIC(X_i | T) + BIC(Y | X_i) - BIC(Y | T) <= delta1
      (4) Delta_out  = BIC(Y | T) - BIC(Y | T, X_i) > delta2
    """
    columns = [
        "candidate",
        "a",
        "b_given_T",
        "bic_Y_T",
        "bic_M_T_plus_Y_M",
        "bic_Y_TM",
        "delta_path",
        "delta_out",
        "is_mediator",
    ]
    if not candidates:
        return pd.DataFrame([], columns=columns)

    Z = df.astype(np.float64).copy()
    if standardize:
        for col in Z.columns:
            s = Z[col].std(ddof=0)
            if s > 0:
                Z[col] = (Z[col] - Z[col].mean()) / s

    y_vals = Z[Y_name].to_numpy()
    x_vals = Z[X_name].to_numpy()
    bic_Y_T, _ = _ols_bic(y_vals, x_vals)

    rows = []
    for cand in candidates:
        m_vals = Z[cand].to_numpy()
        bic_M_T, beta_M_T = _ols_bic(m_vals, x_vals)
        a = float(beta_M_T[1])

        bic_Y_M, _ = _ols_bic(y_vals, m_vals)
        bic_Y_TM, beta_Y_TM = _ols_bic(y_vals, np.column_stack([x_vals, m_vals]))
        b_given_T = float(beta_Y_TM[2])

        bic_path_total = bic_M_T + bic_Y_M
        delta_path = bic_path_total - bic_Y_T
        delta_out = bic_Y_T - bic_Y_TM

        is_med = (
            abs(a) >= delta0
            and abs(b_given_T) >= delta0
            and delta_path <= delta1
            and delta_out > delta2
        )
        rows.append(
            {
                "candidate": cand,
                "a": a,
                "b_given_T": b_given_T,
                "bic_Y_T": bic_Y_T,
                "bic_M_T_plus_Y_M": bic_path_total,
                "bic_Y_TM": bic_Y_TM,
                "delta_path": delta_path,
                "delta_out": delta_out,
                "is_mediator": bool(is_med),
            }
        )

    table = (
        pd.DataFrame(rows)
        .sort_values(by=["is_mediator", "delta_path", "delta_out"], ascending=[False, True, False])
        .reset_index(drop=True)
    )
    return table


def find_mediators_on_order(
    df: pd.DataFrame,
    node_names: List[str],
    order: List[int],
    X_name: str = "treatment",
    Y_name: str = "outcome",
    delta0: float = 1e-3,
    delta1: float = 1000.0,
    delta2: float = 2.0,
    standardize: bool = True,
) -> pd.DataFrame:
    """Extract candidates strictly between X_name and Y_name in `order` and verify them."""
    idx = {name: i for i, name in enumerate(node_names)}
    px = order.index(idx[X_name])
    py = order.index(idx[Y_name])
    if px >= py:
        return verify_candidates(df, [], X_name=X_name, Y_name=Y_name)
    between_vars = [node_names[order[k]] for k in range(px + 1, py)]
    return verify_candidates(
        df=df,
        candidates=between_vars,
        X_name=X_name,
        Y_name=Y_name,
        delta0=delta0,
        delta1=delta1,
        delta2=delta2,
        standardize=standardize,
    )


# ==============================================================================
# High-Level COSMI Entry Point & Evaluation Utilities
# ==============================================================================
def run_cosmi(
    df: pd.DataFrame,
    X_name: str = "treatment",
    Y_name: str = "outcome",
    search_seed: Optional[int] = 0,
    score_func: str = "local_score_BIC_from_cov",
    lambda_value: float = 2,
    max_passes: int = 200,
    move_tol: float = 1e-6,
    tie_tol: float = 1e-9,
    stop_tol: float = 1e-9,
    delta0: float = 1e-3,
    delta1: float = 1000.0,
    delta2: float = 2.0,
    standardize: bool = True,
    build_min_graph: bool = False,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Execute full two-stage COSMI on a pandas DataFrame.

    Returns a dictionary containing:
      - `order`: learned feasible variable ordering (List[str])
      - `candidates`: Stage I interval candidates between T and Y (List[str]; w/o verification)
      - `mediators`: Stage II verified estimated mediators (List[str]; full COSMI)
      - `verification_table`: Stage II diagnostic table (pd.DataFrame)
      - `graph`: optional minimal mediation graph (when `build_min_graph=True`)
    """
    if search_seed is not None:
        random.seed(search_seed)
        np.random.seed(search_seed)

    node_names = list(df.columns)
    X_np = df.to_numpy(dtype=np.float64)

    order, _ = best_order_with_constraint(
        X=X_np,
        node_names=node_names,
        score_func=score_func,
        parameters={"lambda_value": lambda_value},
        X_name=X_name,
        Y_name=Y_name,
        max_passes=max_passes,
        move_tol=move_tol,
        tie_tol=tie_tol,
        stop_tol=stop_tol,
        verbose=verbose,
    )

    ordered_names = [node_names[i] for i in order]
    px = ordered_names.index(X_name)
    py = ordered_names.index(Y_name)
    candidates = ordered_names[px + 1 : py]

    table = verify_candidates(
        df=df,
        candidates=candidates,
        X_name=X_name,
        Y_name=Y_name,
        delta0=delta0,
        delta1=delta1,
        delta2=delta2,
        standardize=standardize,
    )
    mediators = [] if table.empty else table.loc[table["is_mediator"], "candidate"].tolist()

    result: Dict[str, Any] = {
        "order": ordered_names,
        "candidates": candidates,
        "mediators": mediators,
        "verification_table": table,
    }

    if build_min_graph:
        nodes = [GraphNode(nm) for nm in node_names]
        name_to_node = {nm: nodes[i] for i, nm in enumerate(node_names)}
        G = GeneralGraph(nodes)
        G.add_directed_edge(name_to_node[X_name], name_to_node[Y_name])
        for m in mediators:
            G.add_directed_edge(name_to_node[X_name], name_to_node[m])
            G.add_directed_edge(name_to_node[m], name_to_node[Y_name])
        result["graph"] = G

    return result


def compute_metrics(truth: Set[str], pred: Set[str], universe: Set[str]) -> Dict[str, Any]:
    """
    Compute per-dataset binary classification metrics (Equation 16).
    Empty prediction yields Precision = 0, Recall = 0 (when truth is non-empty), F1 = 0.
    """
    pred = set(pred) & universe
    tp = len(pred & truth)
    fp = len(pred - truth)
    fn = len(truth - pred)
    tn = len(universe - truth - pred)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    accuracy = (tp + tn) / len(universe) if len(universe) > 0 else 0.0
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Precision": float(precision),
        "Recall": float(recall),
        "Accuracy": float(accuracy),
        "F1": float(f1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run COSMI on the 100 main synthetic benchmark datasets (Tables 3 & 6)."
    )
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing data{c}_{m}.csv")
    parser.add_argument("--seed", type=int, default=0, help="Per-dataset search seed (default: 0)")
    parser.add_argument("--save-csv", type=str, default="", help="Optional output CSV path for per-dataset metrics")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    rows = []
    t0 = time.perf_counter()

    for c in range(1, 11):
        for m in range(1, 11):
            fpath = data_dir / f"data{c}_{m}.csv"
            df = pd.read_csv(fpath)
            universe = set(df.columns) - {"treatment", "outcome"}
            truth = {col for col in universe if col.startswith("mediator")}

            out = run_cosmi(
                df,
                X_name="treatment",
                Y_name="outcome",
                search_seed=args.seed,
                lambda_value=2,
                delta0=1e-3,
                delta1=1000.0,
                delta2=2.0,
                verbose=False,
            )

            met_full = compute_metrics(truth, set(out["mediators"]), universe)
            met_woverif = compute_metrics(truth, set(out["candidates"]), universe)
            rows.append(
                {
                    "dataset": f"data{c}_{m}.csv",
                    "c": c,
                    "m": m,
                    "woverif_precision": met_woverif["Precision"],
                    "woverif_recall": met_woverif["Recall"],
                    "woverif_accuracy": met_woverif["Accuracy"],
                    "woverif_f1": met_woverif["F1"],
                    "cosmi_precision": met_full["Precision"],
                    "cosmi_recall": met_full["Recall"],
                    "cosmi_accuracy": met_full["Accuracy"],
                    "cosmi_f1": met_full["F1"],
                    "n_true_mediators": m,
                    "n_pred_mediators": len(out["mediators"]),
                }
            )

    elapsed = time.perf_counter() - t0
    res_df = pd.DataFrame(rows)

    print(f"Evaluated 100 main benchmark datasets (search_seed={args.seed}) in {elapsed:.3f}s\n")
    print(f"{'Method':28s} {'Precision':>10s} {'Recall':>10s} {'Accuracy':>10s} {'F1':>10s}")
    print("-" * 72)
    print(
        f"{'COSMI (w/o verification)':28s} "
        f"{res_df['woverif_precision'].mean():10.3f} "
        f"{res_df['woverif_recall'].mean():10.3f} "
        f"{res_df['woverif_accuracy'].mean():10.3f} "
        f"{res_df['woverif_f1'].mean():10.3f}"
    )
    print(
        f"{'COSMI':28s} "
        f"{res_df['cosmi_precision'].mean():10.3f} "
        f"{res_df['cosmi_recall'].mean():10.3f} "
        f"{res_df['cosmi_accuracy'].mean():10.3f} "
        f"{res_df['cosmi_f1'].mean():10.3f}"
    )

    if args.save_csv:
        out_path = Path(args.save_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(out_path, index=False)
        print(f"\nSaved per-dataset metrics to {out_path}")


if __name__ == "__main__":
    main()
