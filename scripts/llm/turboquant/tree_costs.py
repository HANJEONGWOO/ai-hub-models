# SPDX-License-Identifier: BSD-3-Clause
"""Construct the B/C/D calibration designs and signed costs without evaluation data."""

from __future__ import annotations

import itertools
import math

import numpy as np
from dp_placement_common import plan
from tree_dp import BITS, TIERS, mst, sensitivity, solve

ACTIVE = "LH"


def mask(n: int, *changes: tuple[int, str]) -> str:
    bits = ["M"] * n
    for layer, tier in changes:
        if not 0 <= layer < n or bits[layer] != "M" or tier not in ACTIVE:
            raise ValueError("Expected one non-M setting per changed layer")
        bits[layer] = tier
    return "".join(bits)


def singles(n: int) -> list[str]:
    return [mask(n)] + [mask(n, (i, c)) for i in range(n) for c in ACTIVE]


def pairs(n: int, edges: list[tuple[int, int]]) -> list[str]:
    return [
        mask(n, (i, a), (j, b))
        for i, j in edges
        for a, b in itertools.product(ACTIVE, repeat=2)
    ]


def design(n: int, losses: dict[str, np.ndarray]) -> tuple:
    """The first stage needs all 8,184 losses per mask, pooled by token."""
    vectors = np.stack([losses[k] for k in singles(n)]).astype(np.float64)
    if (
        vectors.shape != (1 + 2 * n, 8, 1023)
        or not np.isfinite(vectors).all()
        or (vectors < 0).any()
    ):
        raise ValueError("Incomplete per-token calibration record")
    f0 = float(vectors[0].mean())
    changes = (vectors[1:] - vectors[0]).reshape(n, 2, -1)
    unary = np.zeros((n, 3))
    unary[:, ::2] = changes.mean(axis=-1)
    scores = sensitivity(changes)
    tree = mst(scores)
    adjacent = [(i, i + 1) for i in range(n - 1)]
    common = sorted(set(tree) & set(adjacent))
    exclusive = sorted(set(tree) - set(adjacent))
    return (
        f0,
        unary,
        scores,
        tree,
        adjacent,
        dict(
            shared=common, adjacent=sorted(set(adjacent) - set(common)), tree=exclusive
        ),
    )


def matrices(
    unary: np.ndarray, f0: float, edges: list[tuple[int, int]], joint: dict[str, float]
) -> dict:
    """Iij = Fij - F0 - Ui - Uj, with structural zeros for M."""
    result = {}
    for i, j in edges:
        matrix = np.zeros((3, 3))
        for a, b in itertools.product(ACTIVE, repeat=2):
            x, y = TIERS.index(a), TIERS.index(b)
            value = joint[mask(len(unary), (i, a), (j, b))]
            if not math.isfinite(value) or value < 0:
                raise ValueError("Bad pair NLL")
            matrix[x, y] = value - f0 - unary[i, x] - unary[j, y]
        result[i, j] = matrix
    return result


def optimize(
    base: dict, f0: float, unary: np.ndarray, chain: dict, tree: dict
) -> tuple[dict, dict]:
    grids = {"A": base}

    def describe(edges: dict) -> list:
        return [dict(i=i, j=j, matrix=m.tolist()) for (i, j), m in edges.items()]

    costs = dict(
        f0=f0,
        unary=unary.tolist(),
        adjacent=describe(chain),
        tree=describe(tree),
        order=TIERS,
    )
    for m, edges in [("B", {}), ("C", chain), ("D", tree)]:
        grid = {}
        for h, (value, tiers) in solve(unary, edges, m).items():
            bits = [BITS[TIERS.index(c)] for c in tiers]
            if (
                tiers.count("H") != h
                or tiers.count("L") != 2 * h
                or not math.isfinite(value)
            ):
                raise ValueError("DP returned an infeasible budget")
            grid[f"h{h:02d}"] = plan("ctf", bits)
        if grid["h00"] != base["h00"] or grid.keys() != base.keys():
            raise ValueError("DP grid differs from original budgets")
        grids[m] = grid
    return grids, costs
