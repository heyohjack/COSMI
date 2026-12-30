# -*- coding: utf-8 -*-
"""
Grow-Shrink Tree (GST) for decomposable local BIC score caching in COSMI.

Implements Algorithm 1 (Grow Phase) and Algorithm 2 (Shrink Phase) of:
  "COSMI: Constrained Order Search with Verification for Mediator Identification"

Key properties:
  - Starts from an empty parent set (required = [], forbidden = [vertex]).
  - On first visit to a tree node, expands all available non-forbidden variables
    yielding a strict local score improvement and caches child branches sorted
    strictly descending by score, breaking ties stably by ascending column index.
  - Lazily caches shrink deletion sequences for reuse across permutation queries.
"""

from typing import Any, List, Optional

import numpy as np


def _to_float(val: Any) -> float:
    return float(np.asarray(val).reshape(-1)[0])


class GSTNode:
    """Single node in a Grow-Shrink Tree caching grown branches and shrink deletions."""

    def __init__(self, tree: "GST", add: Optional[int] = None, score: Optional[float] = None):
        if score is None:
            score = -_to_float(tree.score.score_nocache(tree.vertex, []))
        self.tree = tree
        self.add = add
        self.grow_score = float(score)
        self.shrink_score = float(score)
        self.branches: Optional[List["GSTNode"]] = None
        self.remove: Optional[List[int]] = None

    def grow(self, available: List[int], parents: List[int]) -> None:
        """Expand and cache all strictly score-improving child branches in descending order."""
        self.branches = []
        for add in available:
            parents.append(add)
            score = -_to_float(self.tree.score.score_nocache(self.tree.vertex, parents))
            parents.remove(add)
            if score > self.grow_score:
                self.branches.append(GSTNode(self.tree, add, score))
        # Strictly descending by grow_score; ties broken stably by ascending variable index
        self.branches.sort(key=lambda b: (-b.grow_score, b.add))

    def shrink(self, parents: List[int]) -> None:
        """Greedily prune redundant parents while strictly improving the local score."""
        self.remove = []
        while True:
            best = None
            for remove in list(parents):
                parents.remove(remove)
                score = -_to_float(self.tree.score.score_nocache(self.tree.vertex, parents))
                parents.append(remove)
                if score > self.shrink_score:
                    self.shrink_score = score
                    best = remove
            if best is None:
                break
            self.remove.append(best)
            parents.remove(best)

    def trace(self, prefix: List[int], available: List[int], parents: List[int]) -> float:
        """Trace the cached tree for a given predecessor set and return the shrunk local score."""
        if self.branches is None:
            self.grow(available, parents)
        for branch in self.branches:
            available.remove(branch.add)
            if branch.add in prefix:
                parents.append(branch.add)
                return branch.trace(prefix, available, parents)
        if self.remove is None:
            self.shrink(parents)
            return self.shrink_score
        for remove in self.remove:
            parents.remove(remove)
        return self.shrink_score


class GST:
    """Per-variable Grow-Shrink Tree rooted at the empty parent set."""

    def __init__(self, vertex: int, score: Any):
        self.vertex = vertex
        self.score = score
        self.root = GSTNode(self)
        self.forbidden: List[int] = [vertex]
        self.required: List[int] = []

    def trace(self, prefix: List[int], parents: Optional[List[int]] = None) -> float:
        """Return the cached grow-shrink local score (and optionally populate parents)."""
        if parents is None:
            parents = []
        available = [i for i in range(self.score.data.shape[1]) if i not in self.forbidden]
        return float(self.root.trace(prefix, available, parents))

    def reset(self) -> None:
        """Reset the cached tree to an unexpanded empty-parent root."""
        self.root = GSTNode(self)
