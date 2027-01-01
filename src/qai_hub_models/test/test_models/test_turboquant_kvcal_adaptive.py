# SPDX-License-Identifier: BSD-3-Clause
"""Budget, pairing, and observation boundaries in adaptive calibration."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
CODES = [i for i in range(256) if i.bit_count() <= 2]
SMALL = "qwen3_1_7b"


@pytest.fixture
def adaptive(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("kvcal_adaptive")


@pytest.mark.parametrize("mid", [SMALL, "qwen3_4b"])
def test_nested_cost_and_paired_prefixes(adaptive: ModuleType, mid: str) -> None:
    x = np.random.default_rng(84).uniform(2, 5, (37, 64))
    x[0] = 1.0 + np.arange(64)
    out = adaptive.allocate_all(mid, CODES, x)
    assert list(out) == [2, 4, 8, 16, 32, 64]
    for n, snapshot in out.items():
        assert set(snapshot) == {"uniform", "depth", "variance", "hybrid"}
        for name, (scores, counts) in snapshot.items():
            assert counts.sum() == 37 * n
            assert counts.min() >= 2
            assert counts[0] == max(counts[1:]) <= 64
            assert scores[0] == 0.0
            if n > 2:
                assert np.all(counts >= out[n // 2][name][1])
            if name == "uniform" or n in (2, 64):
                assert np.all(counts == n)
            for i, k in enumerate(counts):
                assert scores[i] == pytest.approx((x[i, :k] - x[0, :k]).mean())
    direct = adaptive.allocate(mid, CODES, x, 8)
    for name, result in direct.items():
        np.testing.assert_array_equal(result, out[8][name])


def test_no_reads_beyond_requested_cells(adaptive: ModuleType) -> None:
    x = np.random.default_rng(4).uniform(1, 4, (37, 64))
    expected = adaptive.allocate(SMALL, CODES, x, 4)
    # A missing score even one past the longest requested prefix in any row
    # must be harmless. Conversely, missing requested data must be rejected.
    union = np.max([counts for _, counts in expected.values()], axis=0)
    visible = np.arange(64) < union[:, None]
    assert visible.sum() < x.size
    private = np.where(visible, x, np.nan)
    observed = adaptive.allocate(SMALL, CODES, private, 4)
    for name, result in observed.items():
        np.testing.assert_array_equal(result, expected[name])
    private[0, union[0] - 1] = np.nan
    with pytest.raises(ValueError, match="requested"):
        adaptive.allocate(SMALL, CODES, private, 4)
    x[1, 1] = np.nan
    with pytest.raises(ValueError, match="pilot"):
        adaptive.allocate(SMALL, CODES, x, 2)


def test_weights_use_only_two_paired_pilot_documents(adaptive: ModuleType) -> None:
    x = np.zeros((37, 64))
    x[:, 0] = 50.0
    x[CODES.index(1), 1] = 4.0
    # G1 and G1+G8 first change layer 8. Other G1 pairs start earlier.
    w = adaptive._weights(SMALL, x[:, :2])
    i = CODES.index(1) - 1
    j = CODES.index(129) - 1
    assert w["variance"][i] == 8
    assert w["variance"].sum() == 8
    assert w["hybrid"][i] == 6
    assert w["hybrid"][j] == 2
    assert w["hybrid"].sum() == 8
    assert w["depth"][i] == w["depth"][j] == 28 - 8
    assert w["depth"][CODES.index(128) - 1] == 28 - 26
    assert w["depth"][CODES.index(64) - 1] == 28 - 2
    original = adaptive.allocate_all(SMALL, CODES, x)
    x[:, 2:] = np.random.default_rng(44).normal(size=x[:, 2:].shape)
    changed = adaptive.allocate_all(SMALL, CODES, x)
    for n, snapshot in original.items():
        for method, (_, counts) in snapshot.items():
            np.testing.assert_array_equal(counts, changed[n][method][1])


def test_cap_and_degenerate_variance_fallback(adaptive: ModuleType) -> None:
    x = np.full((37, 64), 1.5)
    for n, snapshot in adaptive.allocate_all(SMALL, CODES, x).items():
        for method in ("variance", "hybrid"):
            scores, counts = snapshot[method]
            assert np.all(scores == 0)
            assert np.all(counts == n)
    x[1, 0] = 2.5
    # Only candidate 1 and its matching DP score need extensions at first.
    out = adaptive.allocate_all(SMALL, CODES, x)
    assert out[4]["variance"][1].tolist() == [39, 39, *([2] * 35)]
    counts = out[8]["variance"][1]
    assert counts[0] == counts[1] == 64
    assert np.ptp(counts[2:]) <= 1
    assert counts.sum() == 296
    # Restricting the pool to the historical eight documents caps all methods.
    historical = adaptive.allocate_all(SMALL, CODES, x[:, :8])
    assert list(historical) == [2, 4, 8]
    assert all(np.all(c == 8) for _, c in historical[8].values())
    with pytest.raises(ValueError, match="budget"):
        adaptive.allocate(SMALL, CODES, x[:, :8], 16)
    with pytest.raises(ValueError, match="sorted"):
        adaptive.allocate(SMALL, CODES[::-1], x, 4)
