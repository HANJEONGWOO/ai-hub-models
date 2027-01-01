# SPDX-License-Identifier: BSD-3-Clause
"""Check the LCB evaluation split boundaries, costs and paired uncertainty."""

from __future__ import annotations

import importlib
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def metrics(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("pgme2b_metrics")


def _fixture(metrics: ModuleType) -> tuple[dict, np.ndarray, dict]:
    orders = np.stack([np.random.default_rng(s).permutation(64) for s in range(100)])
    panel = {code: np.full(64, 2.5) for code in metrics.CODES}
    panel[2] += np.arange(64) / 100
    trials = {}
    for n in metrics.SIZES:
        batch = {}
        for method in (*metrics.METHODS, *metrics.SENSITIVITY):
            chosen = 0 if method == "dp" else 2
            batch[method] = [
                metrics.Decision(chosen, (0, 2) if chosen else ())
                for _ in range(1 if n == 64 else 100)
            ]
        trials[n] = batch
    return panel, orders, trials


def test_pgme2b_unused_suffix(metrics: ModuleType) -> None:
    cal, orders, trials = _fixture(metrics)
    out: dict = defaultdict(list)
    metrics.cross_validate(cal, orders, trials, out)
    for row in out["cv_seeds"]:
        if row["method"] == "lcb":
            expected = orders[row["seed"], row["n"] :].mean() / 100
            assert row["delta_nll"] == pytest.approx(expected)
    assert {r["n"] for r in out["cv"]} == {32, 48}
    assert {r["lambda"] for r in out["sensitivity"]} == {0.5, 1, 2}
    assert all(r["cv_nll"] is None for r in out["sensitivity"] if r["n"] == 64)
    orders[0, 0] = orders[0, -1]
    with pytest.raises(ValueError, match="permutations"):
        metrics.cross_validate(cal, orders, trials, out)


def test_pgme2b_reselect_on_corresponding_draw(metrics: ModuleType) -> None:
    codes = metrics.CODES
    test = np.arange(4 * len(codes)).reshape(4, len(codes)) / 100
    stats, observed = metrics._joint(codes, test, np.array([34, 34, 0]))
    assert stats["joint_same_choice"] == pytest.approx(5 / 9)
    assert stats["joint_code34_rate"] == pytest.approx(2 / 3)
    np.testing.assert_array_equal(
        observed, [test[1, codes.index(34)], test[2, codes.index(34)], test[3, 0]]
    )
    with pytest.raises(ValueError, match="all 37"):
        metrics._joint(codes[:-1], test[:, :-1], np.array([34, 34, 0]))


def test_pgme2b_weighted_ppl_and_order_stability(metrics: ModuleType) -> None:
    truth = np.array([[2.0, 2.4], [2.1, 2.4], [2.1, 2.5]])
    row, y, prob = metrics._summary(
        {}, np.full(4, 100), (0, 2), np.array([2, 0, 2, 2]), truth, {}
    )
    np.testing.assert_allclose(prob, [0.25, 0.75])
    np.testing.assert_allclose(y, [2.3, 2.325, 2.4])
    assert row["test_ppl"] == pytest.approx(np.exp(2.3))
    assert row["mean_path_ppl"] > row["test_ppl"]
    assert row["worse_dp"] == 0.75
    assert row["same_choice_rate"] == 0.5


def test_pgme2b_no_test_imputation(
    metrics: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    cal, orders, trials = _fixture(metrics)
    monkeypatch.setattr(metrics, "RESAMPLES", 24)
    old = {code: data[:32] for code, data in cal.items()}
    new = {0: np.full(32, 2.0), 2: np.full(32, 2.1)}
    # One missing selection must block the entire method at that size.
    trials[32]["lcb"][7] = metrics.Decision(34, (0, 2))
    out: dict = defaultdict(list)
    metrics.analyze(cal, orders, {"old": old, "new": new}, trials, out)
    coverage = [r for r in out["test_coverage"] if r["missing_codes"]]
    assert len(coverage) == 1
    assert coverage[0]["covered"] == 99
    assert coverage[0]["missing_codes"] == "34"
    new_rows = [r for r in out["summary"] if r["split"] == "new"]
    assert len(new_rows) == 3 * len(metrics.PRIMARY) - 1
    assert {r["method"] for r in new_rows} == set(metrics.PRIMARY)
    assert not any(r["n"] == 32 and r["method"] == "lcb" for r in new_rows)
    assert all(r["split"] == "old" for r in out["joint_choices"])
    for row in out["paired"]:
        if row["split"] == "new":
            assert row.get("joint_delta_nll_lo") is None
            if row["method"] == "lcb" and row["reference"] == "gate":
                assert row["equal_cost"]
                assert row["delta_nll_lo"] == row["delta_nll_hi"] == 0


def test_pgme2b_matched_cost_per_order(metrics: ModuleType) -> None:
    # Costs with identical means but different order are not matched.
    selections = {"lcb": np.array([0, 2]), "gate": np.array([0, 2])}
    costs = {"lcb": np.array([9, 15]), "gate": np.array([15, 9])}
    with pytest.raises(ValueError, match="identical costs"):
        metrics._paired("old", 32, selections, costs, selections, {}, defaultdict(list))
