# SPDX-License-Identifier: BSD-3-Clause
"""Check BOKS document pairing, seed averages and bootstrap intervals on CPU."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
METHODS = ("A", "B42", "B43", "B44", "C", "D", "E", "F")


@pytest.fixture
def bootstrap(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("boks_bootstrap")


def test_pair_coverage_and_ties(bootstrap: ModuleType) -> None:
    docs = {m: np.array([2.1, 1.9, 3.7]) for m in METHODS}
    rows = bootstrap.paired("model", "test", docs)
    competitors = {*METHODS, "Bmean"} - {"A", "F"}
    expected = (
        {("F", "A")} | {(m, "A") for m in competitors} | {("F", m) for m in competitors}
    )
    assert len(rows) == len(expected) == 15
    assert {(r["method"], r["reference"]) for r in rows} == expected
    assert "Bmean" not in docs
    for row in rows:
        assert row["model"] == "model" and row["split"] == "test"
        assert row["documents"] == row["ties"] == 3
        assert row["wins"] == row["losses"] == 0
        assert row["seed"] == 42 and row["resamples"] == 20000
        for metric in ("nll", "ppl"):
            for suffix in ("delta", "improvement_pct"):
                key = f"{metric}_{suffix}"
                assert row[key] == row[key + "_lo"] == row[key + "_hi"] == 0


def test_paired_document_effects(bootstrap: ModuleType) -> None:
    docs = {m: np.array([2.0, 4.0]) for m in METHODS}
    docs["F"] = np.array([1.0, 4.0])
    rows = bootstrap.paired("qwen", "test", docs)
    row = next(r for r in rows if r["method"] == "F" and r["reference"] == "A")
    # With two documents both extreme paired resamples have probability 1/4.
    assert (row["wins"], row["losses"], row["ties"]) == (1, 0, 1)
    assert row["nll_delta"] == -0.5
    assert row["nll_delta_lo"] == -1.0 and row["nll_delta_hi"] == 0.0
    assert row["nll_improvement_pct"] == pytest.approx(100 / 6)
    assert row["nll_improvement_pct_lo"] == 0 and row["nll_improvement_pct_hi"] == 50
    assert row["ppl_delta"] == pytest.approx(np.exp(2.5) - np.exp(3))
    assert row["ppl_improvement_pct"] == pytest.approx(100 * (1 - np.exp(-0.5)))
    assert row["ppl_improvement_pct_lo"] == 0
    assert row["ppl_improvement_pct_hi"] == pytest.approx(100 * (1 - np.exp(-1)))


def test_seed_ppl_average_per_draw(bootstrap: ModuleType) -> None:
    rng = np.random.default_rng(4)
    docs = {m: rng.uniform(1, 4, size=8) for m in METHODS}
    rows = bootstrap.paired("qwen", "heldout", docs)
    assert rows == bootstrap.paired("qwen", "heldout", dict(reversed(docs.items())))
    row = next(r for r in rows if r["method"] == "F" and r["reference"] == "Bmean")
    seeds = np.stack([docs[m] for m in ("B42", "B43", "B44")])
    d = docs["F"] - seeds.mean(axis=0)
    assert row["wins"] == int((d < 0).sum())
    assert row["losses"] == int((d > 0).sum())
    assert row["nll_delta"] == pytest.approx(d.mean())
    target = np.exp(docs["F"].mean())
    reference = np.exp(seeds.mean(axis=1)).mean()
    assert row["ppl_delta"] == pytest.approx(target - reference)
    assert row["ppl_improvement_pct"] == pytest.approx(100 * (1 - target / reference))
    idx = np.random.default_rng(42).choice(8, size=(20000, 8), replace=True)
    sampled = np.exp(docs["F"][idx].mean(axis=1))
    base = np.exp(seeds[:, idx].mean(axis=2)).mean(axis=0)
    for metric, data in (
        ("ppl_delta", sampled - base),
        ("ppl_improvement_pct", 100 * (1 - sampled / base)),
        ("nll_delta", d[idx].mean(axis=1)),
    ):
        actual = [row[metric + "_lo"], row[metric + "_hi"]]
        np.testing.assert_allclose(actual, np.quantile(data, [0.025, 0.975]))


def test_invalid_documents(bootstrap: ModuleType) -> None:
    docs = {m: np.ones(2) for m in METHODS}
    for invalid in (np.ones(1), np.ones((2, 1)), np.array([2.0, np.nan])):
        with pytest.raises(ValueError, match="aligned"):
            bootstrap.paired("qwen", "test", {**docs, "F": invalid})
    del docs["B44"]
    with pytest.raises(ValueError, match="NLLs"):
        bootstrap.paired("qwen", "test", docs)
