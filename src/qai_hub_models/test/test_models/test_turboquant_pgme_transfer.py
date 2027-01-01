# SPDX-License-Identifier: BSD-3-Clause
"""Unseen-background predictions and paired-document scoring for PGME-KV."""

from __future__ import annotations

import importlib
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def transfer(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("pgme_transfer")


def test_exchange_excludes_hidden_group_and_direct_pair(transfer: ModuleType) -> None:
    # Compare G2 and G6 while hiding G8. Leave all forbidden codes absent.
    a, b = 2, 32
    train = {0: np.zeros(2), a: np.array([-4, -4]), b: np.array([2, 2])}
    visible = [1, 4, 8, 16, 64]
    for p in visible:
        train[p] = np.array([p, -p])
        train[a | p] = np.array([p + 1, p + 1])
        train[b | p] = np.ones(2)
    estimates = transfer._predict_case("qwen3_4b", train, 1, 5, 7)
    # In this model, first changed layers for G7, G1, G5, G3, G4 are
    # 6, 10, 25, 29, 34. The last two groups have descending layer lists.
    order = [64, 1, 16, 4, 8]
    for count in range(6):
        expected = (-6 + sum(order[:count])) / (1 + count)
        np.testing.assert_allclose(estimates["early", count], expected)
    np.testing.assert_array_equal(estimates["single", 0], estimates["early", 0])
    np.testing.assert_array_equal(estimates["marginal", 5], estimates["early", 5])
    np.testing.assert_allclose(estimates["late", 2], (-6 + 4 + 8) / 3)
    np.testing.assert_allclose(
        estimates["harmful", 2].ravel(), [(-6 + 64 + 16) / 3, (-6 + 1 + 4) / 3]
    )
    random = [(-6 + p + q) / 3 for p, q in combinations(visible, 2)]
    np.testing.assert_allclose(estimates["random", 2], [random, random])


def test_score_each_probe_choice_before_pooling(transfer: ModuleType) -> None:
    # An averaged prediction would always favor the correct candidate.
    scores = transfer._metrics(np.array([-1.0, 5.0]), np.array([2.0]))
    assert scores == dict(accuracy=0.5, rmse=3, regret=1)
    tied = transfer._metrics(np.zeros(3), np.array([-1, 2, 0]))
    assert tied["accuracy"] == pytest.approx(2 / 3)
    assert tied["regret"] == 0


@pytest.mark.parametrize(
    ("mid", "cv_correct", "test_correct", "regret"),
    [
        ("qwen3_1_7b", 13819, 146, 0.00045134899338019247),
        ("qwen3_4b", 11760, 133, 0.0008466967804926109),
    ],
)
def test_transfer_on_original_splits(
    transfer: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    mid: str,
    cv_correct: int,
    test_correct: int,
    regret: float,
) -> None:
    source = importlib.import_module("pgme_inputs")
    monkeypatch.setattr(importlib.import_module("kvcal_metrics"), "RESAMPLES", 53)
    orders, _, _ = source.audit()
    cal, test = source.panel("calibration")[mid], source.panel("test")[mid]
    out: dict[str, list[dict]] = defaultdict(list)
    transfer.analyze(mid, cal, test, orders, out)
    assert len(out["transfer"]) == 22
    for split, correct, folds in [("cv", cv_correct, 100), ("test", test_correct, 1)]:
        summary = {
            (r["method"], r["probes"]): r
            for r in out["transfer"]
            if r["split"] == split
        }
        row = summary["early", 2]
        assert row["folds"] == folds and row["cases"] == 168
        assert row["accuracy"] == pytest.approx(correct / (168 * folds))
        assert summary["random", 2]["options"] == 10
        cases = [
            r
            for r in out[f"transfer_{split}_cases"]
            if r["method"] == "early" and r["probes"] == 2
        ]
        assert len(cases) == 168
        assert {(r["i"], r["j"], r["k"]) for r in cases} == {
            (i, j, k)
            for i, j in combinations(range(1, 9), 2)
            for k in range(1, 9)
            if k not in (i, j)
        }
        assert row["rmse"] == pytest.approx(
            np.sqrt(np.mean([r["rmse"] ** 2 for r in cases]))
        )
        if split == "cv":
            assert row["regret_lo"] is None
            continue
        assert row["regret"] == pytest.approx(regret)
        paired = {r["reference"]: r for r in out["transfer_paired"]}
        assert set(paired) == {"single", "marginal", "late", "harmful", "random"}
        for name, comparison in paired.items():
            reference = summary[name, comparison["reference_probes"]]
            assert comparison["accuracy_delta"] == pytest.approx(
                row["accuracy"] - reference["accuracy"]
            )
        # Resample document differences directly across all cases and compare
        # with the shared placement bootstrap used by the report.
        index = np.random.default_rng(42).integers(32, size=(53, 32))
        differences = []
        for r in cases:
            i, j, k = (1 << (r[key] - 1) for key in ("i", "j", "k"))
            actual = (test[i | k] - test[j | k])[index].mean(axis=1)
            pgme = r["predicted_d_mean"]
            single = (cal[i] - cal[j]).mean()
            differences.append(
                np.abs(actual)
                * ((pgme * actual < 0).astype(float) - (single * actual < 0))
            )
        np.testing.assert_allclose(
            [paired["single"]["regret_delta_lo"], paired["single"]["regret_delta_hi"]],
            np.percentile(np.mean(differences, axis=0), [2.5, 97.5]),
            atol=1e-14,
        )


def test_duplicated_holdout_document_is_rejected(transfer: ModuleType) -> None:
    orders = np.tile(np.arange(64), (100, 1))
    orders[0, -1] = orders[0, 0]
    with pytest.raises(ValueError, match="permutations"):
        transfer.analyze("qwen3_4b", {}, {}, orders, {})
