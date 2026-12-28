# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for the constrained, signed decoder fit."""

import importlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

Solver = Callable[[np.ndarray, np.ndarray], np.ndarray]


@pytest.fixture
def solve(monkeypatch: pytest.MonkeyPatch) -> Solver:
    tools = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
    monkeypatch.syspath_prepend(str(tools))
    return importlib.import_module("value_centroid_solver").solve


def positive_half(lut: np.ndarray, n: int) -> np.ndarray:
    assert lut.shape == (2 * n,)
    assert lut.dtype == np.float16
    assert np.isfinite(lut).all()
    assert np.all(lut[1:] > lut[:-1])
    np.testing.assert_array_equal(lut, -lut[::-1])
    return lut[n:]


@pytest.mark.parametrize("n", [2, 8])
@pytest.mark.parametrize("heads", [2, 16])
def test_pool_matches_stacked_least_squares(solve: Solver, n: int, heads: int) -> None:
    rng = np.random.default_rng(427)
    x = rng.normal(size=(heads, 64, n))
    x *= np.arange(1, heads + 1)[:, None, None]
    y = x @ np.linspace(0.01, 0.3, n) + rng.normal(0, 0.002, size=x.shape[:2])
    gram = (x.transpose(0, 2, 1) @ x).sum(axis=0)
    rhs = (x.transpose(0, 2, 1) @ y[..., None]).sum(axis=0).ravel()
    expected = np.linalg.lstsq(x.reshape(-1, n), y.ravel(), rcond=None)[0]
    actual = positive_half(solve(gram, rhs), n)
    np.testing.assert_array_equal(actual, expected.astype(np.float16))


def test_binding_constraints_with_correlated_columns(solve: Solver) -> None:
    # Construct an optimum via KKT. The three positive multipliers activate
    # the lower bound and two ties. Sorting the unconstrained fit is incorrect.
    rng = np.random.default_rng(8)
    x = rng.normal(size=(64, 8))
    gram = x.T @ x
    optimal = np.array([0, 0.05, 0.05, 0.1, 0.1, 0.125, 0.15, 0.2])
    multipliers = np.array([1, 0, 2, 0, 3, 0, 0, 0])
    rhs = gram @ optimal - np.linalg.solve(np.tri(8).T, multipliers)
    actual = positive_half(solve(gram, rhs), 8)
    np.testing.assert_allclose(actual, optimal, atol=7e-5, rtol=0)


def test_rounding_cannot_collapse_adjacent_codes(solve: Solver) -> None:
    target = np.array([0.125, 0.1250001])
    actual = positive_half(solve(np.eye(2), target), 2)
    assert actual[0] == np.float16(target[0])
    assert actual[1] == np.nextafter(actual[0], np.float16(np.inf))


def test_unobserved_codes(solve: Solver) -> None:
    empty = positive_half(solve(np.zeros((2, 2)), np.zeros(2)), 2)
    assert empty[0] == np.finfo(np.float16).smallest_subnormal
    singular = positive_half(solve(np.ones((2, 2)), np.full(2, 0.25)), 2)
    assert singular.sum(dtype=np.float64) == pytest.approx(0.25, abs=2e-4)


@pytest.mark.parametrize(
    ("gram", "rhs"),
    [
        (np.eye(4), np.ones(4)),
        (np.eye(8), np.ones(2)),
        (np.eye(2), np.array([np.nan, 1])),
        (np.diag([np.inf, 1]), np.ones(2)),
        (np.array([[1, 0], [1, 1]]), np.ones(2)),
        (np.diag([-1, 1]), np.ones(2)),
        (np.ones((2, 2)), np.array([1, 0])),
        (np.eye(2), np.array([1, 70000])),
    ],
)
def test_invalid_statistics(solve: Solver, gram: np.ndarray, rhs: np.ndarray) -> None:
    with pytest.raises(ValueError, match=r"centroid|Gram|finite|FP16"):
        solve(gram, rhs)
