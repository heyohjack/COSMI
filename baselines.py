# -*- coding: utf-8 -*-
"""
Baseline causal discovery wrappers and mediator extraction utilities aligned with
Tables 3, 4, 9, and Appendix Table A1 of the COSMI manuscript.

Mediator extraction rule (Section 3.3):
  Given a scored directed adjacency matrix A (where A[i, j] == True denotes i -> j),
  the estimated mediator set is the intersection of directed descendants of T and
  directed ancestors of Y excluding {T, Y}, allowing arbitrary multi-hop directed paths.

Graph readout rules per baseline:
  - GES:          strictly definite directed edges of the returned CPDAG.
  - GRaSP:        internal representative DAG induced by final ordering and parent sets (unconstrained).
  - BOSS:         internal representative DAG induced by final ordering and parent sets
                  (unconstrained for Table 3; T < Y constrained for Table 4).
  - RCD:          finite nonzero entries of the transposed adjacency matrix
                  (`max_explanatory_num=2`, explicit `alpha=0.05`).
  - NOTEARS:      directed weighted DAG (`loss_type='l2'`, `lambda1=0.12`, `w_threshold=0.3`;
                  virtual T -> Y acyclicity anchor only for Table 4).
  - DAGMA:        directed weighted DAG (`loss_type='l2'`, `lambda1=0.02`, `w_threshold=0.3`).
  - DirectLiNGAM: finite nonzero entries of the transposed adjacency matrix
                  (`measure='pwling'`, `prior_knowledge` forbidding Y ~> T for Table 4).
  - COSMO:        directed weighted DAG from local 1-thread CPU PyTorch implementation
                  using official `cosmo.yaml` midpoint settings.
"""

import contextlib
import functools
import io
import math
import random
from typing import Optional, Set, Tuple

import numpy as np
import scipy.linalg as slin
import scipy.optimize as sopt
from scipy.special import expit as _expit


# ==============================================================================
# Graph Reachability & Mediator Extraction
# ==============================================================================
def reach(adj: np.ndarray, start: int) -> Set[int]:
    """Return all nodes reachable from `start` via directed paths of length >= 1."""
    seen: Set[int] = set()
    stack = list(np.flatnonzero(adj[start]))
    while stack:
        v = int(stack.pop())
        if v not in seen:
            seen.add(v)
            stack.extend(np.flatnonzero(adj[v]))
    return seen


def extract_mediators(adj: np.ndarray, t_idx: int = 0, y_idx: int = 1) -> Set[int]:
    """Extract indices lying on at least one directed path T ~> X_i ~> Y."""
    adj = np.asarray(adj, dtype=bool).copy()
    np.fill_diagonal(adj, False)
    return (reach(adj, t_idx) & reach(adj.T, y_idx)) - {t_idx, y_idx}


def has_cycle(adj: np.ndarray) -> bool:
    """Return True iff the directed graph `adj` contains a directed cycle."""
    return any(i in reach(adj, i) for i in range(adj.shape[0]))


def cpdag_definite_directed_adj(graph: object) -> np.ndarray:
    """
    Extract strictly definite directed edges from a causal-learn GeneralGraph CPDAG.
    In causal-learn convention, i --> j iff G[j, i] == 1 and G[i, j] == -1.
    """
    G_mat = np.asarray(graph.graph)
    adj = np.zeros_like(G_mat, dtype=bool)
    adj[(G_mat == -1) & (G_mat.T == 1)] = True
    np.fill_diagonal(adj, False)
    return adj


# ==============================================================================
# Self-Contained NOTEARS Linear (with Optional Virtual T -> Y Acyclicity Anchor)
# ==============================================================================
def notears_linear(
    X: np.ndarray,
    lambda1: float = 0.12,
    loss_type: str = "l2",
    max_iter: int = 100,
    h_tol: float = 1e-8,
    rho_max: float = 1e16,
    w_threshold: float = 0.3,
    anchor_edge: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Linear NOTEARS (Zheng et al., 2018) with optional virtual acyclicity anchor.

    When `anchor_edge=(t_idx, y_idx)` is specified, a fixed virtual weight
    `anchor[t_idx, y_idx] = 1.0` is added ONLY inside the acyclicity constraint
    `expm(W * W + anchor)`, forbidding any directed path Y ~> T without forcing a
    direct edge T -> Y in W or altering the data-fitting loss.
    """
    n, d = X.shape
    anchor = np.zeros((d, d), dtype=np.float64)
    if anchor_edge is not None:
        anchor[anchor_edge[0], anchor_edge[1]] = 1.0

    def _loss(W: np.ndarray):
        M = X @ W
        if loss_type == "l2":
            R = X - M
            loss = 0.5 / n * (R ** 2).sum()
            G_loss = -1.0 / n * X.T @ R
        elif loss_type == "logistic":
            loss = 1.0 / n * (np.logaddexp(0, M) - X * M).sum()
            G_loss = 1.0 / n * X.T @ (_expit(M) - X)
        elif loss_type == "poisson":
            S = np.exp(M)
            loss = 1.0 / n * (S - X * M).sum()
            G_loss = 1.0 / n * X.T @ (S - X)
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")
        return loss, G_loss

    def _h(W: np.ndarray):
        E = slin.expm(W * W + anchor)
        h = np.trace(E) - d
        G_h = E.T * W * 2.0
        return h, G_h

    def _adj(w: np.ndarray) -> np.ndarray:
        return (w[: d * d] - w[d * d :]).reshape([d, d])

    def _func(w: np.ndarray):
        W = _adj(w)
        loss, G_loss = _loss(W)
        h, G_h = _h(W)
        obj = loss + 0.5 * rho * h * h + alpha * h + lambda1 * w.sum()
        G_smooth = G_loss + (rho * h + alpha) * G_h
        g_obj = np.concatenate((G_smooth + lambda1, -G_smooth + lambda1), axis=None)
        return obj, g_obj

    w_est = np.zeros(2 * d * d, dtype=np.float64)
    rho, alpha, h = 1.0, 0.0, np.inf
    bnds = [(0, 0) if i == j else (0, None) for _ in range(2) for i in range(d) for j in range(d)]

    if loss_type == "l2":
        X = X - np.mean(X, axis=0, keepdims=True)

    for _ in range(max_iter):
        w_new, h_new = None, None
        while rho < rho_max:
            sol = sopt.minimize(_func, w_est, method="L-BFGS-B", jac=True, bounds=bnds)
            w_new = sol.x
            h_new, _ = _h(_adj(w_new))
            if h_new > 0.25 * h:
                rho *= 10.0
            else:
                break
        w_est, h = w_new, h_new
        alpha += rho * h
        if h <= h_tol or rho >= rho_max:
            break

    W_est = _adj(w_est)
    W_est[np.abs(W_est) < w_threshold] = 0.0
    return W_est


# ==============================================================================
# Baseline Runners (Returning Directed Adjacency Matrices A[i, j] = True for i -> j)
# ==============================================================================
def run_ges(X: np.ndarray) -> np.ndarray:
    """GES (causal-learn 0.1.4.3), scored strictly on definite directed CPDAG edges."""
    from causallearn.search.ScoreBased.GES import ges

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        G = ges(X)["G"]
    return cpdag_definite_directed_adj(G)


def run_rcd(
    X: np.ndarray,
    max_explanatory_num: int = 2,
    alpha: float = 0.05,
) -> np.ndarray:
    """RCD (Repetitive Causal Discovery, causal-learn 0.1.4.3) with explicit alpha=0.05."""
    from causallearn.search.FCMBased.lingam import RCD

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        model = RCD(
            max_explanatory_num=max_explanatory_num,
            cor_alpha=alpha,
            ind_alpha=alpha,
            shapiro_alpha=alpha,
        )
        model.fit(X)
    mat_t = model.adjacency_matrix_.T
    adj = np.isfinite(mat_t) & (mat_t != 0)
    np.fill_diagonal(adj, False)
    return adj


def run_grasp(X: np.ndarray, depth: int = 3, lambda_value: int = 2) -> np.ndarray:
    """
    Unconstrained GRaSP (causal-learn 0.1.4.3), scored on the internal representative DAG
    induced by the final variable ordering and parent sets.
    """
    from causallearn.score.LocalScoreFunction import local_score_BIC_from_cov
    from causallearn.score.LocalScoreFunctionClass import LocalScoreClass
    from causallearn.search.PermutationBased.GRaSP import Order, dfs
    from causallearn.search.PermutationBased.gst import GST as CLGST

    X_copy = X.copy()
    _, p = X_copy.shape
    score = LocalScoreClass(
        data=X_copy,
        local_score_fun=local_score_BIC_from_cov,
        parameters={"lambda_value": lambda_value},
    )
    gsts = [CLGST(i, score) for i in range(p)]
    order = Order(p, score)

    for i in range(p):
        y = order.get(i)
        y_parents = order.get_parents(y)
        candidates = [order.get(j) for j in range(0, i)]
        local_score = gsts[y].trace(candidates, y_parents)
        order.set_local_score(y, local_score)
        order.bump_edges(len(y_parents))

    while dfs(depth - 1, set(), [], order, gsts):
        pass

    adj = np.zeros((p, p), dtype=bool)
    for y in range(p):
        for x in order.get_parents(y):
            adj[x, y] = True
    np.fill_diagonal(adj, False)
    return adj


def run_boss(
    X: np.ndarray,
    prior: bool = False,
    t_idx: int = 0,
    y_idx: int = 1,
    lambda_value: int = 2,
    max_passes: int = 200,
) -> np.ndarray:
    """
    BOSS adapted loop (causal-learn 0.1.4.3 BIC, explicit lambda_value=2), scored on the
    internal representative DAG. When `prior=True`, relocations violating T < Y are excluded.
    """
    from causallearn.score.LocalScoreFunction import local_score_BIC_from_cov
    from causallearn.score.LocalScoreFunctionClass import LocalScoreClass
    from causallearn.search.PermutationBased.BOSS import reversed_enumerate
    from causallearn.search.PermutationBased.gst import GST as CLGST

    score = LocalScoreClass(
        data=X,
        local_score_fun=local_score_BIC_from_cov,
        parameters={"lambda_value": lambda_value},
    )
    p = X.shape[1]
    order = list(range(p))
    if prior and order.index(t_idx) >= order.index(y_idx):
        it, iy = order.index(t_idx), order.index(y_idx)
        order[it], order[iy] = order[iy], order[it]

    gsts = [CLGST(v, score) for v in range(p)]
    variables = list(range(p))

    for _ in range(max_passes):
        improved = False
        random.shuffle(variables)
        for v in variables:
            i = order.index(v)
            scores = np.zeros(p + 1, dtype=np.float64)
            prefix = []
            s = 0.0
            for j, w in enumerate(order):
                scores[j] = gsts[v].trace(prefix) + s
                if v != w:
                    s += gsts[w].trace(prefix)
                    prefix.append(w)
            scores[p] = gsts[v].trace(prefix) + s

            prefix.append(v)
            s = 0.0
            for j, w in reversed_enumerate(order, p - 1):
                if v != w:
                    prefix.remove(w)
                    s += gsts[w].trace(prefix)
                scores[j] += s

            if not prior:
                best = int(np.argmax(scores))
            else:
                allowed = []
                for j in range(p + 1):
                    trial = order.copy()
                    trial.remove(v)
                    trial.insert(j - int(j > i), v)
                    if trial.index(t_idx) < trial.index(y_idx):
                        allowed.append(j)
                best = max(allowed, key=lambda k: scores[k])

            if scores[best] > scores[i] + 1e-6:
                order.remove(v)
                order.insert(best - int(best > i), v)
                improved = True
        if not improved:
            break

    adj = np.zeros((p, p), dtype=bool)
    for i, v in enumerate(order):
        parents = []
        gsts[v].trace(order[:i], parents)
        adj[parents, v] = True
    np.fill_diagonal(adj, False)
    return adj


def run_notears(
    X: np.ndarray,
    prior: bool = False,
    t_idx: int = 0,
    y_idx: int = 1,
    lambda1: float = 0.12,
    w_threshold: float = 0.3,
) -> np.ndarray:
    """NOTEARS (`loss_type='l2'`, `lambda1=0.12`, `w_threshold=0.3`), optional T < Y anchor."""
    anchor = (t_idx, y_idx) if prior else None
    W = notears_linear(X, lambda1=lambda1, loss_type="l2", w_threshold=w_threshold, anchor_edge=anchor)
    adj = W != 0
    np.fill_diagonal(adj, False)
    return adj


def run_dagma(X: np.ndarray, lambda1: float = 0.02, w_threshold: float = 0.3) -> np.ndarray:
    """DAGMA (dagma 1.1.1, `DagmaLinear(loss_type='l2')`, `lambda1=0.02`, `w_threshold=0.3`)."""
    import dagma.linear as dlin
    from dagma.linear import DagmaLinear

    dlin.tqdm = functools.partial(dlin.tqdm, disable=True)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        W = DagmaLinear(loss_type="l2").fit(X, lambda1=lambda1, w_threshold=w_threshold)
    adj = W != 0
    np.fill_diagonal(adj, False)
    return adj


def run_directlingam(
    X: np.ndarray,
    prior: bool = True,
    t_idx: int = 0,
    y_idx: int = 1,
    random_state: int = 0,
) -> np.ndarray:
    """DirectLiNGAM (causal-learn 0.1.4.3), forbidding Y ~> T via prior_knowledge when prior=True."""
    from causallearn.search.FCMBased.lingam import DirectLiNGAM
    from causallearn.search.FCMBased.lingam.utils import make_prior_knowledge

    p = X.shape[1]
    pk = make_prior_knowledge(p, no_paths=[(y_idx, t_idx)]) if prior else None
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        model = DirectLiNGAM(random_state=random_state, measure="pwling", prior_knowledge=pk)
        model.fit(X)
    mat_t = model.adjacency_matrix_.T
    adj = np.isfinite(mat_t) & (mat_t != 0)
    np.fill_diagonal(adj, False)
    return adj


def run_cosmo(X: np.ndarray, seed: int = 0) -> np.ndarray:
    """
    COSMO (ICLR 2024) local 1-thread CPU PyTorch implementation using official
    `cosmo.yaml` midpoint settings (Appendix Table A1).
    """
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    _, p = X.shape
    X_c = X - X.mean(axis=0, keepdims=True)
    X_t = torch.tensor(X_c, dtype=torch.float32)

    shift = 0.01
    init_temp = 0.45
    min_temp = 0.001
    lr = 0.005
    l1_reg = 5e-4
    l2_reg = 2e-3
    prio_reg = 2e-3
    epochs = 2000
    w_threshold = 0.3

    adj_p = torch.nn.Parameter(torch.empty(p, p))
    prio = torch.nn.Parameter(torch.empty(p, 1))
    torch.nn.init.kaiming_uniform_(adj_p, nonlinearity="linear")
    torch.nn.init.normal_(prio, std=shift / math.sqrt(2.0))
    eye_mask = 1.0 - torch.eye(p)

    opt = torch.optim.Adam([adj_p, prio], lr=lr)
    temp = init_temp
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        dif = prio.T - prio
        orient = torch.sigmoid((dif - shift) / temp) * eye_mask
        W = adj_p * orient
        loss = torch.nn.functional.mse_loss(X_t @ W, X_t)
        reg = (
            l1_reg * torch.norm(adj_p, p=1)
            + l2_reg * torch.norm(adj_p, p=2)
            + prio_reg * torch.norm(prio, p=2)
        )
        (loss + reg).backward()
        opt.step()
        temp = min_temp + 0.5 * (init_temp - min_temp) * (1.0 + math.cos(math.pi * ep / epochs))

    with torch.no_grad():
        dif = prio.T - prio
        W_est = (adj_p * (torch.sigmoid((dif - shift) / temp) * eye_mask)).numpy()

    adj = np.abs(W_est) >= w_threshold
    np.fill_diagonal(adj, False)
    return adj
