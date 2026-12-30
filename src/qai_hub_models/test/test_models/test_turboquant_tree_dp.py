# SPDX-License-Identifier: BSD-3-Clause
"""Check tree allocation, sensitivity and tree construction independently on CPU."""

import importlib
import math
from itertools import combinations, product
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def dp(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("tree_dp")


def test_token_sensitivity(dp: ModuleType) -> None:
    rng = np.random.default_rng(416)
    data = rng.normal(size=(7, 2, 37)).astype(np.float32)
    expected = np.empty((7, 7))
    for i, j in product(range(7), repeat=2):
        expected[i, j] = max(
            np.abs(data[i, a].astype(np.float64) * data[j, b]).mean()
            for a, b in product(range(2), repeat=2)
        )
    np.testing.assert_allclose(dp.sensitivity(data), expected, rtol=1e-14)
    with pytest.raises(ValueError, match="finite N x 2 x T"):
        dp.sensitivity(data[:, :, :0])
    data[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite N x 2 x T"):
        dp.sensitivity(data)


def test_maximum_spanning_tree(dp: ModuleType) -> None:
    # Top three edges form a cycle. The first connecting edge wins the 6-way tie.
    weights = np.full((5, 5), 6.0)
    for i, j, v in [(1, 3, 10), (0, 3, 9), (0, 1, 8), (2, 4, 7)]:
        weights[i, j] = weights[j, i] = v
    assert dp.mst(weights) == [(1, 3), (0, 3), (2, 4), (0, 2)]
    assert dp.mst(np.zeros((4, 4))) == [(0, 1), (0, 2), (0, 3)]
    assert dp.mst(np.zeros((1, 1))) == []
    weights[1, 0] = 0
    with pytest.raises(ValueError, match="finite symmetric"):
        dp.mst(weights)


def brute_force(unary: np.ndarray, pairs: dict) -> dict:
    """Enumerate every valid mask. First equal-cost result wins in L, M, H order."""
    result = {}
    for mask in product(range(3), repeat=len(unary)):
        h = mask.count(2)
        if mask.count(0) != 2 * h:
            continue
        value = math.fsum(
            [unary[i, s] for i, s in enumerate(mask)]
            + [cost[mask[i], mask[j]] for (i, j), cost in pairs.items()]
        )
        if h not in result or value < result[h][0]:
            result[h] = value, "".join("LMH"[s] for s in mask)
    return result


@pytest.mark.parametrize("n", [1, 2, 3, 5, 6, 7, 8, 9])
@pytest.mark.parametrize("discrete", [False, True])
def test_random_problems_against_enumeration(
    dp: ModuleType, n: int, discrete: bool
) -> None:
    rng = np.random.default_rng(42 + n)

    def sample(shape: tuple[int, ...]) -> np.ndarray:
        values = rng.normal(size=shape)
        return values.round() if discrete else values

    # A random tree independent of the MST implementation. Shuffle labels
    # so both orientations of an asymmetric H/L cost matrix occur.
    labels = rng.permutation(n)
    edges = [tuple(sorted((labels[i], labels[rng.integers(i)]))) for i in range(1, n)]
    unary = sample((n, 3))
    unary[:, 1] = 0
    for method, selected in (
        ("B", []),
        ("C", [(i, i + 1) for i in range(n - 1)]),
        ("D", edges),
    ):
        pairs = {e: sample((3, 3)) for e in selected}
        for x in pairs.values():
            x[1, :] = x[:, 1] = 0
        assert dp.solve(unary, pairs, method) == brute_force(unary, pairs)


@pytest.mark.parametrize("n", [28, 32, 36])
def test_zero_interactions_match_original_dp(dp: ModuleType, n: int) -> None:
    rng = np.random.default_rng(n)
    unary = rng.normal(size=(n, 3))
    unary[:, 1] = 0
    scores = dp.sensitivity(rng.normal(size=(n, 2, 128)))
    tree = dp.mst(scores)
    assert len(tree) == n - 1
    baseline = dp.solve(unary, {}, "B")
    assert set(baseline) == set(range(n // 3 + 1))
    for method, edges in (("C", [(i, i + 1) for i in range(n - 1)]), ("D", tree)):
        pairs = dict.fromkeys(edges, np.zeros((3, 3)))
        assert dp.solve(unary, pairs, method) == baseline
        for h, (cost, mask) in dp.solve(np.zeros_like(unary), pairs, method).items():
            assert cost == 0
            assert mask == "L" * (2 * h) + "M" * (n - 3 * h) + "H" * h


def test_invalid_cost_or_topology(dp: ModuleType) -> None:
    unary = np.zeros((4, 3))
    interaction = np.zeros((3, 3))
    triangle = dict.fromkeys(combinations(range(3), 2), interaction)
    with pytest.raises(ValueError, match="Disconnected"):
        dp.solve(unary, triangle, "D")
    star = dict.fromkeys([(0, 1), (0, 2), (0, 3)], interaction)
    with pytest.raises(ValueError, match="Invalid C edge"):
        dp.solve(unary, star, "C")
    with pytest.raises(ValueError, match="N-1 edges"):
        dp.solve(unary, {}, "D")
    interaction[2, 1] = 1
    with pytest.raises(ValueError, match="involving M"):
        dp.solve(unary, star, "D")
    unary[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite N x 3"):
        dp.solve(unary, {}, "B")
