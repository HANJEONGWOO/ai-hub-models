# SPDX-License-Identifier: BSD-3-Clause
"""CPU tests for target isolation, covariance identities and aggregation."""

from __future__ import annotations

import csv
import importlib
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def cov(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("dc_kv_covariance")


def test_covariance_contrast_and_identity(cov: ModuleType) -> None:
    x = np.array([[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0]])
    z = np.broadcast_to([2.0, 2.0, 3.0, 3.0], x.shape)
    y = 2 * z - 0.5 * x
    row = cov._describe(x, z, y)
    assert row["config_covariance"] == pytest.approx(
        row["config_identity"] + row["config_remainder"]
    )
    assert row["config_remainder"] == pytest.approx(-0.5 * row["config_identity"])
    assert row["exchange_covariance"] == pytest.approx(2 * z[0].var(ddof=1))
    assert row["pair_valid"] == 3
    assert cov._mean_corr(np.ones_like(x)) == dict(pearson=None, spearman=None, valid=0)


@pytest.mark.parametrize("fold", ["background", "document", "both"])
def test_holdout_union_and_known_inputs(cov: ModuleType, fold: str) -> None:
    rng = np.random.default_rng(3)
    x = rng.standard_normal((6, 8))
    z = np.broadcast_to(rng.standard_normal(8), x.shape)
    panel = np.stack((x, z, 2 * x - 3 * z + 1), axis=2)
    prefix = cov._depth_neighbors([1, 2, 3, 4, 5, 6], list(range(8)))
    pred = cov._cv(panel, prefix, fold)
    np.testing.assert_allclose(pred["joint"], panel[:, :, 2], atol=1e-12)
    if fold != "document":
        panel[2, :, 2] += 500
    if fold != "background":
        panel[:, 4, 2] -= 700
    perturbed = cov._cv(panel, prefix, fold)
    for method in pred:
        assert perturbed[method][2, 4] == pred[method][2, 4]


def test_depth_prefix_and_singular_covariance(cov: ModuleType) -> None:
    match = cov._depth_neighbors([2, 6, 34], list(range(8)))
    assert match.tolist() == [[5, 2, 5], [2, 5, 2], [5, 2, 5]]
    # Perfectly collinear signals. Training and evaluation use the same support.
    t = np.arange(7)
    train = np.column_stack((t, t, 2 * t + 1))
    result = cov._cov_predictions(train, np.array([[8, 8]]))
    assert result["joint"][0] == pytest.approx(17)
    assert result["contrast"][0] == pytest.approx(7)


def test_calibration_only_and_matched_support(cov: ModuleType) -> None:
    mid = "qwen3_4b"
    data = defaultdict(list)
    with (TOOLS / "experiments/dckv_phase1/document_nll.csv").open() as f:
        for r in csv.DictReader(f):
            if r["model"] == mid and r["split"] == "calibration":
                data[int(r["code"])].append(float(r["nll"]))
    docs = {k: np.asarray(v) for k, v in data.items()}
    assert 216 not in docs
    out = defaultdict(list)
    with pytest.raises(ValueError, match="original calibration"):
        cov.analyze(mid, {**docs, 216: np.ones(8)}, out)
    cov.analyze(mid, docs, out)
    assert len(out["exchange_correlations"]) == 36
    assert len(out["covariance_means"]) == 971
    for row in out["covariance_means"]:
        b, s = row["background"], row["exchange"]
        assert b and not b & s
        assert row["target"] == b | s
        assert row["actual"] == pytest.approx((docs[b | s] - docs[b]).mean())
        assert row["exchange_prediction"] == pytest.approx(row["mean_prediction"])
    assert len(out["covariance_prediction"]) == 4 * len(cov.METHODS)
    for row in out["covariance_prediction"]:
        mses = [
            r["mse"]
            for r in out["covariance_by_exchange"]
            if (r["method"], r["fold"]) == (row["method"], row["fold"])
        ]
        assert len(mses) == 36
        assert row["rmse"] ** 2 == pytest.approx(np.mean(mses))
        if row["method"] == "mean" and row["fold"] == "background_mean":
            assert row["spearman"] == pytest.approx(-1)


def test_two_backgrounds_are_compared_using_the_same_fit(cov: ModuleType) -> None:
    x = np.arange(6.0)[:, None] + np.zeros((6, 8))
    z = np.broadcast_to(np.arange(8.0), x.shape)
    unequal = np.stack((x, z, x * 3 + z), axis=2)
    prefix = cov._depth_neighbors([1, 2, 3, 4, 5, 6], list(range(8)))
    result = {r["method"]: r for r in cov._pair_order(unequal, prefix)}
    assert result["joint"]["concordance"] == 1
    for m in ("mean", "exchange"):
        assert result[m]["ties"] == result[m]["compared_pairs"] == 15
        assert result[m]["concordance"] == 0.5


def test_fixed_case_requires_absent_combined_endpoint(cov: ModuleType) -> None:
    docs = {c: np.arange(8) + (c % 2) * 0.125 + c // 2 for c in range(8)}
    with pytest.raises(ValueError, match="combined endpoint"):
        cov.target_predictions("qwen3_1_7b", docs, 1, 4)
    del docs[5]
    rows = cov.target_predictions("qwen3_1_7b", docs, 1, 4)
    assert len(rows) == len(cov.METHODS)
    for row in rows:
        assert row["training_backgrounds"] == 2
        assert row["nll_pred"] == pytest.approx(docs[4].mean() + 0.125)
