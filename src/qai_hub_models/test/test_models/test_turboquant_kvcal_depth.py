# SPDX-License-Identifier: BSD-3-Clause
"""Document-level uncertainty and first-change controls for calibration studies."""

from __future__ import annotations

import importlib
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
CODES = [c for c in range(256) if c.bit_count() <= 2]


@pytest.fixture
def depth(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    module = importlib.import_module("kvcal_depth")
    monkeypatch.setattr(module, "RESAMPLES", 128)
    return module


def test_kvcal_earliest_layer_and_transition(depth: ModuleType) -> None:
    # Reversed BOKS groups promote the earlier layer. Do not use the first
    # written position as the first change or confuse opposite swap types.
    one = depth._design("qwen3_1_7b", 1)
    assert (one["depth"], one["change_type"]) == (8, "LH->HL")
    pair = depth._design("qwen3_4b", 24)
    assert pair["groups"] == "G4+G5"
    assert pair["changed_layers"] == "25 26 34 35"
    assert pair["change_type"] == "LH->HL+ML->LM"
    assert pair["depth"] == 25
    with pytest.raises(ValueError, match="Undefined"):
        depth._design("qwen3_1_7b", 0)


def test_kvcal_paired_bootstrap(depth: ModuleType) -> None:
    x = np.array([[5, -4, 3, -2, 1], [-1, 2, -3, 4, -5]], dtype=float)
    mu, sd = depth._bootstrap(x)
    draw = np.random.default_rng(depth.SEED).integers(5, size=(depth.RESAMPLES, 5))
    np.testing.assert_allclose(mu, x[:, draw].mean(axis=2).T, atol=1e-12)
    np.testing.assert_allclose(sd, x[:, draw].std(axis=2, ddof=1).T, atol=1e-12)


def test_kvcal_stratum_adjustment(depth: ModuleType) -> None:
    # The raw association is positive, but inside each stratum SD decreases.
    x = np.array([2, 3, 4, 10, 11, 12])
    y = np.array([[3, 2, 1, 13, 12, 11], [0.1, 0.1, 0.1, 5, 5, 5]])
    assert depth._correlations(x, y, [np.arange(6)])[0] > 0.9
    adjusted = depth._correlations(x, y, [np.arange(3), np.arange(3, 6)])
    assert adjusted[0] == pytest.approx(-1)
    assert np.isnan(adjusted[1])


def test_kvcal_threshold_and_code_ties(depth: ModuleType) -> None:
    rows = [
        {"n": n, "test_rmse": err}
        for n, err in zip(depth.BUDGETS, [1, 0.005, 1, 1, 0, 0], strict=True)
    ]
    hit = depth._first_hit(rows, "test")
    assert hit == {"min_n_test": 4, "sustained_n_test": 32}
    scores = np.array([[0, -1], [-1, -1], [1, -3]])
    np.testing.assert_array_equal(depth._ranks(scores), [[3, 2], [1, 3], [4, 1]])


@pytest.mark.parametrize("mid", ["qwen3_1_7b", "qwen3_4b"])
def test_kvcal_finite_population_errors(depth: ModuleType, mid: str) -> None:
    rng = np.random.default_rng(91)
    perms = np.array([rng.permutation(64) for _ in range(100)])
    cal = rng.normal(3, 0.01, (37, 64))
    test = rng.normal(3, 0.01, (37, 32))
    out = defaultdict(list)
    depth.analyze(mid, CODES, cal, test, perms, out)
    assert len(out["depth_candidates"]) == 36 * 6
    assert len(out["depth_analysis"]) == 8 * 6
    assert len(out["depth_controls"]) == 2 * 4
    for r in out["depth_candidates"]:
        i, n = CODES.index(r["code"]), r["n"]
        delta = cal[i] - cal[0]
        est = delta[perms[:, :n]].mean(axis=1) if n != 64 else delta.mean()
        target = (test[i] - test[0]).mean()
        assert r["cal_rmse"] == pytest.approx(np.mean((est - delta.mean()) ** 2) ** 0.5)
        assert r["test_rmse"] == pytest.approx(np.mean((est - target) ** 2) ** 0.5)
        assert r["se_fpc"] == pytest.approx(r["se"] * np.sqrt(1 - n / 64))
        assert r["test_rmse_expected"] ** 2 == pytest.approx(
            r["se_fpc"] ** 2 + (target - delta.mean()) ** 2
        )
        assert r["sign_accuracy"] == pytest.approx(
            np.mean(np.sign(est) == np.sign(target))
        )
        if n == 64:
            assert r["cal_rmse"] == r["rank_sd"] == r["se_fpc"] == 0
            assert r["se"] > 0
            assert r["seeds"] == 1
    for row in out["depth_analysis"]:
        obs = [
            r["test_rmse"] ** 2
            for r in out["depth_candidates"]
            if r["depth"] == row["depth"] and r["n"] == row["n"]
        ]
        assert len(obs) == row["placements"]
        assert row["test_rmse"] ** 2 == pytest.approx(np.mean(obs))
    with pytest.raises(ValueError, match="nested"):
        depth.analyze(mid, CODES, cal, test, perms * 0, out)
