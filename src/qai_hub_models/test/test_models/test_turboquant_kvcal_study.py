# SPDX-License-Identifier: BSD-3-Clause
"""Registration, inference isolation, and document-paired uncertainty checks."""

from __future__ import annotations

import importlib
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from scipy.stats import kendalltau, pearsonr, spearmanr

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("kvcal_report")


@pytest.mark.parametrize("mid", ["qwen3_1_7b", "qwen3_4b"])
def test_registered_panel_and_unique_batches(study: ModuleType, mid: str) -> None:
    gpu = study.gpu
    manifest = study.data.OUT / "data/manifest.json"
    prior = gpu.source(mid)
    spec = gpu.protocol(prior, manifest)
    assert spec["codes"] == [c for c in range(256) if c.bit_count() <= 2]
    assert spec["reuse"] == 8 * 37
    assert len({p["config_hash"] for p in spec["configurations"].values()}) == 37
    expected = 28.875 if mid == gpu.MODELS[0] else 37.125
    assert {p["cache_bytes"] / 2**20 for p in spec["configurations"].values()} == {
        expected
    }
    jobs = gpu.batches(spec, manifest)
    assert (
        len(jobs) == 16
        and jobs[9]["split"] == "calibration"
        and jobs[10]["split"] == "test"
    )
    keys = [(c, f) for j in jobs for c in j["codes"] for f in j["documents"]]
    assert len(keys) == len(set(keys)) == 3256
    assert len(jobs[0]["documents"]) == 2
    assert all(len(j["documents"]) <= 6 for j in jobs)


def test_registered_orders(study: ModuleType) -> None:
    p = study.policy
    assert study.digest(study.data.OUT / "policy.json") == study.POLICY_SHA
    assert p.specification() == study.read(study.data.OUT / "policy.json")
    order = p.permutations()
    np.testing.assert_array_equal(
        np.sort(order, axis=1), np.tile(np.arange(64), (100, 1))
    )
    assert len({tuple(a) for a in order}) == 100
    assert len(p.trials()) == 502
    assert p.trials()[-2:] == [(-1, 64), (-2, 8)]
    for s in range(100):
        assert [n for i, n in p.trials() if i == s] == [2, 4, 8, 16, 32]


def test_bootstrap_is_paired_by_test_document(
    study: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = study.kvcal_metrics
    monkeypatch.setattr(m, "RESAMPLES", 27)
    x = np.random.default_rng(9).normal(3, 0.1, (37, 32))
    x[1] = x[0] - 0.125
    observed = m.resample(x)
    indices = np.random.default_rng(42).integers(32, size=(27, 32))
    np.testing.assert_allclose(observed[1:], x[:, indices].mean(axis=-1).T, atol=1e-14)
    np.testing.assert_allclose(observed[:, 1] - observed[:, 0], -0.125, atol=1e-14)
    assert m.comparison(observed[:, 0], observed[:, 1])[
        "ppl_improvement_pct"
    ] == pytest.approx(100 * (1 - np.exp(-0.125)))


def test_ranks_recall_and_ties(study: ModuleType) -> None:
    m = study.kvcal_metrics
    x = np.random.default_rng(801).integers(0, 14, size=(14, 37)).astype(float)
    y = np.random.default_rng(907).integers(0, 15, size=(6, 37)).astype(float)
    target = {**m.vectors(y), "order": y.argsort(axis=1, kind="stable")}
    summary, raw = m.rank_metrics(x, y, target)
    for field, fn in [
        ("pearson", pearsonr),
        ("spearman", spearmanr),
        ("kendall", kendalltau),
    ]:
        expected = [fn(a, y[0]).statistic for a in x]
        np.testing.assert_allclose(raw[field], expected, atol=1e-14)
        assert summary[field] == pytest.approx(np.mean(expected))
    for k in (1, 3, 5):
        for a, v in zip(x, raw[f"recall{k}"], strict=True):
            matched = set(a.argsort(kind="stable")[:k]) & set(target["order"][0, :k])
            assert v == pytest.approx(len(matched) / k)
    expected = np.mean(
        [spearmanr(a, b).statistic for i, a in enumerate(x) for b in x[:i]]
    )
    assert summary["between_seed_spearman"] == pytest.approx(expected)


def test_oracle_changes_do_not_change_sealed_winners(study: ModuleType) -> None:
    m = study.kvcal_metrics
    scores = np.zeros((2, 37))
    scores[0, 1] = scores[1, 2] = -0.25
    counts = np.full_like(scores, 4, dtype=int)
    target = np.tile(np.arange(37, dtype=float) + 2, (8, 1))
    for oracle in (3, 4):
        y = target.copy()
        y[:, oracle] = 1
        out = defaultdict(list)
        m.group(
            "dummy",
            "nested",
            4,
            "predict",
            "mean",
            scores,
            counts,
            np.array([0, 1]),
            y,
            {**m.vectors(y), "order": y.argsort(axis=1, kind="stable")},
            out,
        )
        row = out["summary"][0]
        assert row["oracle"] == m.CODES[oracle]
        assert row["regret"] == pytest.approx(2.5)
        assert row["test_ppl"] == pytest.approx(np.exp(3.5))
        assert [r["selected"] for r in out["seed_results"]] == [1, 2]
        assert row["optimal_rate"] == 0 and row["worse_dp_rate"] == 1
