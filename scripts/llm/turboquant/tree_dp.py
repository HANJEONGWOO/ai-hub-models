# SPDX-License-Identifier: BSD-3-Clause
"""Offline H/M/L allocation from single-layer and signed pairwise NLL costs."""

from __future__ import annotations

import math
from itertools import combinations
from operator import index

import numpy as np
from select_mixed_layers import OPTIONS, choose

TIERS = "LMH"
BITS = ((4, 2), (4, 4), (8, 4))
Edge = tuple[int, int]
Plans = dict[int, tuple[float, str]]


def sensitivity(delta: np.ndarray) -> np.ndarray:
    """Joint token sensitivity from N x (L,H) x T changes against the M reference."""
    delta = np.asarray(delta, dtype=np.float64)
    if (
        delta.ndim != 3
        or delta.shape[1] != 2
        or not delta.size
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Expected finite N x 2 x T token NLL changes")
    n, _, t = delta.shape
    # Take the maximum over the four precision pairs after pooling all tokens.
    changes = np.abs(delta).reshape(2 * n, t)
    gram = changes @ changes.T / t
    return gram.reshape(n, 2, n, 2).max(axis=(1, 3))


def mst(scores: np.ndarray) -> list[Edge]:
    """Maximum spanning tree via Kruskal, breaking ties by increasing (i,j)."""
    scores = np.asarray(scores, dtype=np.float64)
    if (
        scores.ndim != 2
        or not scores.size
        or not np.isfinite(scores).all()
        or not np.array_equal(scores, scores.T)
    ):
        raise ValueError("Expected a finite symmetric score matrix")
    n = len(scores)
    parents = list(range(n))

    def root(i: int) -> int:
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    result = []
    for i, j in sorted(combinations(range(n), 2), key=lambda e: (-scores[e], e)):
        a, b = root(i), root(j)
        if a != b:
            parents[a] = b
            result.append((i, j))
            if len(result) == n - 1:
                break
    return result


def _single(unary: np.ndarray) -> Plans:
    """Run the original quota DP, forbidding K8/V2 and allowing negative gains."""
    costs = [
        [float(row[BITS.index(b)]) if b in BITS else math.inf for b in OPTIONS]
        for row in unary
    ]
    n = len(unary)
    plans = {}
    for h in range(n // 3 + 1):
        states = [BITS.index(b) for b in choose(costs, h, n - 2 * h)]
        value = math.fsum(unary[i, s] for i, s in enumerate(states))
        plans[h] = value, "".join(TIERS[s] for s in states)
    return plans


def solve(
    unary: np.ndarray, interactions: dict[Edge, np.ndarray], method: str
) -> Plans:
    """Minimize calibration NLL change for every H with exactly 2H Low layers.

    B uses only unary costs. C is a chain rooted at the last layer, so its
    child state is the preceding layer's precision. D admits any spanning tree.
    Matrices for i < j use tier order L,M,H on both axes, rows for i.
    """
    unary = np.asarray(unary, dtype=np.float64)
    if (
        unary.ndim != 2
        or unary.shape[1] != 3
        or not unary.size
        or not np.isfinite(unary).all()
        or np.any(unary[:, 1])
    ):
        raise ValueError("Expected finite N x 3 unary costs, zero at M")
    n = len(unary)
    if method == "B" and not interactions:
        return _single(unary)
    if method not in ("C", "D") or len(interactions) != n - 1:
        raise ValueError("Expected B without edges or C/D with N-1 edges")
    graph: list[dict[int, np.ndarray]] = [{} for _ in range(n)]
    for (i, j), pair in sorted(interactions.items()):
        # Keep mask shifts in Python's arbitrary-width integers even for NumPy IDs.
        i, j = index(i), index(j)
        if not 0 <= i < j < n or (method == "C" and j != i + 1):
            raise ValueError(f"Invalid {method} edge {(i, j)}")
        pair = np.asarray(pair, dtype=np.float64)
        if (
            pair.shape != (3, 3)
            or not np.isfinite(pair).all()
            or np.any(pair[1, :])
            or np.any(pair[:, 1])
        ):
            raise ValueError("Expected finite 3 x 3 costs, zero for pairs involving M")
        graph[i][j], graph[j][i] = pair, pair.T

    # N-1 edges and connectivity suffice to establish a tree.
    order = [n - 1]
    parent = {n - 1: -1}
    for i in order:
        for j in graph[i]:
            if j not in parent:
                parent[j] = i
                order.append(j)
    if len(order) != n:
        raise ValueError("Disconnected layer graph")

    # D_i[s,h,l] holds (minimum cost, layer mask). Two bits per layer,
    # layer 0 most significant, give lexical L < M < H ties independent of
    # subtree traversal. Child masks occupy disjoint bits.
    limit = n // 3
    tables = {}
    for i in reversed(order):
        table = {
            (s, int(s == 2), int(s == 0)): (float(cost), s << (2 * (n - i - 1)))
            for s, cost in enumerate(unary[i])
        }
        for j, costs in graph[i].items():
            if j == parent[i]:
                continue
            child = tables.pop(j)
            merged = {}
            for (s, h, low), (value, mask) in table.items():
                for (t, ch, cl), (cv, cm) in child.items():
                    if h + ch > limit or low + cl > 2 * limit:
                        continue
                    key = s, h + ch, low + cl
                    candidate = value + cv + float(costs[s, t]), mask | cm
                    if key not in merged or candidate < merged[key]:
                        merged[key] = candidate
            table = merged
        tables[i] = table

    plans = {}
    for h in range(limit + 1):
        _, mask = min(
            item
            for (_, nh, nl), item in tables[n - 1].items()
            if (nh, nl) == (h, 2 * h)
        )
        states = [(mask >> (2 * i)) & 3 for i in reversed(range(n))]
        # Re-sum in layer order for a score independent of the tree's reduction order.
        terms = [unary[i, s] for i, s in enumerate(states)]
        terms.extend(graph[i][j][states[i], states[j]] for i, j in interactions)
        plans[h] = math.fsum(terms), "".join(TIERS[s] for s in states)
    return plans
