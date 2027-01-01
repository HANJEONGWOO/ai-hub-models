# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only checks for calibration placement selection and observation budgets."""

from __future__ import annotations

import importlib
from itertools import pairwise
from math import exp, pi, sqrt
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from scipy.special import ndtr

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
MODELS = ("qwen3_1_7b", "qwen3_4b")


@pytest.fixture
def pred(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("kvcal_predict")


@pytest.mark.parametrize("mid", MODELS)
def test_additive_effects_and_singular_features(pred: ModuleType, mid: str) -> None:
    codes = list(pred.CODES)
    # Powers of two keep even the constant-feature test exact.
    data = np.arange(8)[None, :] + np.asarray(codes)[:, None] / 1024.0
    for n in (2, 8):
        result = pred.predict(mid, codes, data[:, :n])
        assert set(result) == {
            "mean",
            "paired_se",
            "depth",
            "residual_025",
            "residual_100",
        }
        for scores in result.values():
            np.testing.assert_allclose(scores, np.asarray(codes) / 1024.0, atol=1e-14)
    data[3, 0] += 1.0
    result = pred.predict(mid, codes, data)
    delta = data - data[0]
    np.testing.assert_allclose(
        result["paired_se"], delta.mean(axis=1) + delta.std(axis=1, ddof=1) / sqrt(8)
    )
    np.testing.assert_allclose(
        result["residual_025"], 0.75 * result["depth"] + 0.25 * result["residual_100"]
    )


@pytest.mark.parametrize("pair", [True, False])
def test_target_and_document_excluded(pred: ModuleType, pair: bool) -> None:
    mid = MODELS[1]
    losses = np.random.default_rng(7).normal(size=(37, 4))
    d = 1
    s, b, targets, _, _, _ = pred._design(mid, pair)
    target = targets[0]
    which = targets == target
    original = pred._crossfit(mid, losses - losses[0], pair)
    # Hold out the entire endpoint, even on other documents.
    losses[target] += 123.0
    no_endpoint = pred._crossfit(mid, losses - losses[0], pair)
    for a, other in zip(original[1:], no_endpoint[1:], strict=True):
        np.testing.assert_array_equal(a[which], other[which])
    # Known controls on d can be used as input. No other losses on d
    # may influence the training fit, including other endpoint outcomes.
    unknown = np.ones(37, dtype=bool)
    unknown[0] = False
    if pair:
        unknown[[s[0], b[0]]] = False
    losses[unknown, d] -= 46.0
    no_document = pred._crossfit(mid, losses - losses[0], pair)
    for a, other in zip(original[1:], no_document[1:], strict=True):
        np.testing.assert_array_equal(a[which, d], other[which, d])


def test_depth_agrees_with_direct_prefix_estimate(pred: ModuleType) -> None:
    mid = MODELS[0]
    codes = list(pred.CODES)
    losses = np.random.default_rng(11).normal(size=(37, 4))
    # For singles, all seven other singletons are training backgrounds.
    # For pairs leave out the target background as well.
    estimated = pred.predict(mid, codes, losses)["depth"]
    for c in codes[1:]:
        predictions = []
        for s in pred.SINGLES:
            if not c & s:
                continue
            b = c ^ s
            others = [q for q in pred.SINGLES if q not in (s, b)]
            neighbors = pred._depth_neighbors([b, *others], pred._order(mid))[0, 1:]
            changes = np.array(
                [losses[codes.index(q | s)] - losses[codes.index(q)] for q in others]
            )
            predictions.append(
                (losses[codes.index(b)] - losses[0]).mean()
                + changes[neighbors == neighbors.max()].mean()
            )
        assert estimated[codes.index(c)] == pytest.approx(
            np.mean(predictions), abs=1e-13
        )


def _kg_integral(a: np.ndarray, b: np.ndarray) -> float:
    """Independent one-dimensional integral split at all line crossings."""
    cuts = sorted(
        {
            (a[j] - a[i]) / (b[i] - b[j])
            for i in range(len(a))
            for j in range(i)
            if b[i] != b[j]
        }
    )
    if not cuts:
        return 0.0
    cuts = [-np.inf, *cuts, np.inf]
    expectation = 0.0
    for lo, hi in pairwise(cuts):
        if np.isneginf(lo):
            j = int(np.argmin(a + b * (hi - 1)))
        elif np.isposinf(hi):
            j = int(np.argmin(a + b * (lo + 1)))
        else:
            j = int(np.argmin(a + b * ((lo + hi) / 2)))
        expectation += a[j] * (ndtr(hi) - ndtr(lo)) + b[j] * (
            exp(-lo * lo / 2) - exp(-hi * hi / 2)
        ) / sqrt(2 * pi)
    return float(a.min() - expectation)


def test_analytic_knowledge_gradient(pred: ModuleType) -> None:
    rng = np.random.default_rng(3)
    for mean in (
        np.zeros(6),
        np.array([0.0, 0.0, -2.0, 3.0, -1.0, 4.0]),
        rng.normal(size=6),
    ):
        slopes = rng.normal(size=(12, len(mean)))
        slopes[:3, :] = 1.0
        slopes[3:6, 2] = slopes[3:6, 3]
        expected = [_kg_integral(mean, s) for s in slopes]
        np.testing.assert_allclose(
            pred._kg(mean, slopes), expected, atol=1e-14, rtol=1e-12
        )
    # For two equally good options the expected gain is the slope gap
    # divided by sqrt(2 pi).
    assert pred._kg(np.zeros(2), np.array([[1.0, -2.0]]))[0] == pytest.approx(
        3 / sqrt(2 * pi)
    )


@pytest.mark.parametrize("mid", MODELS)
def test_dacs_budget_and_conditional_posterior(pred: ModuleType, mid: str) -> None:
    data = np.random.default_rng(19).normal(size=(37, 16))
    codes = list(pred.CODES)
    trace = pred.dacs(mid, codes, data)
    assert list(trace) == [2, 4, 8, 16]
    previous = np.zeros(37, dtype=int)
    precision, noise = pred._prior(mid)
    assert np.linalg.eigvalsh(precision).min() > 0
    for budget, (est, counts) in trace.items():
        assert counts.sum() == 37 * budget
        assert np.all(counts >= previous)
        assert counts.min() >= 2
        assert counts.max() == counts[0] <= 16
        previous = counts
        observed = np.array(
            [(data[i, :n] - data[0, :n]).sum() for i, n in enumerate(counts)]
        )
        direct = np.linalg.solve(
            precision + np.diag(counts[1:] / noise), observed[1:] / noise
        )
        np.testing.assert_allclose(est, np.r_[0.0, direct], atol=1e-14)
    reversed_trace = pred.dacs(mid, codes, data[:, ::-1], budgets=(16,))
    np.testing.assert_array_equal(trace[16][0], reversed_trace[16][0])


def test_dacs_invisible_cells_and_cold_start(pred: ModuleType) -> None:
    data = np.random.default_rng(9).normal(size=(37, 64))
    mid = MODELS[0]
    codes = list(pred.CODES)
    trace = pred.dacs(mid, codes, data, budgets=(2, 4, 8))
    final_counts = trace[8][1]
    for i, count in enumerate(final_counts):
        data[i, count:] = np.nan
    masked = pred.dacs(mid, codes, data, budgets=(2, 4, 8))
    for n, result in masked.items():
        np.testing.assert_array_equal(result, trace[n])
    with pytest.raises(ValueError, match="Nonfinite"):
        pred.dacs(mid, codes, data)
    all_equal = pred.dacs(mid, codes, np.zeros((37, 8)))
    for n, (scores, counts) in all_equal.items():
        np.testing.assert_array_equal(scores, 0)
        np.testing.assert_array_equal(counts, n)
    with pytest.raises(ValueError, match="codes"):
        pred.predict(mid, codes[::-1], np.zeros((37, 8)))
