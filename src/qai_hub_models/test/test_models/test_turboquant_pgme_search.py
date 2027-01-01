# SPDX-License-Identifier: BSD-3-Clause
"""PGME search, paid observation constraints and historical replay."""

from __future__ import annotations

import importlib
from itertools import combinations
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
MID = "qwen3_4b"


@pytest.fixture
def algo(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("pgme_search")


@pytest.mark.parametrize(("count", "expected"), [(0, 0), (1, 1), (2, 3)])
def test_pgme_stops_before_pairs(algo: ModuleType, count: int, expected: int) -> None:
    cal = {i: np.full(8, 3.0 - (0 < i < 1 << count)) for i in (0, *algo.SINGLES)}
    for name in algo.MATCHED:
        (choice,) = algo.decide(MID, cal, np.arange(8), name)
        assert choice.code == expected and not choice.probes
        assert set(choice.reads) == set(cal)


def test_pgme_blind_pairs_and_frozen_docs(algo: ModuleType) -> None:
    # Tied singles prefer G1, G2, G3. G8 and G7 are first by depth.
    cal = {i: np.full(64, 2.0 if i in (1, 2, 4) else 3.0) for i in (0, *algo.SINGLES)}
    for p in [128, 64]:
        for i in (1, 2, 4):
            cal[p | i] = np.full(64, 3.0 - (i == 4))
    docs = np.arange(0, 64, 4)
    for a in cal.values():
        a[np.setdiff1d(np.arange(64), docs)] = np.nan
    (choice,) = algo.decide(MID, cal, docs, "early")
    assert choice.candidates == (1, 2, 4)
    assert choice.probes == (128, 64)
    np.testing.assert_allclose(choice.scores, [-1 / 3, -1 / 3, -1])
    assert choice.code == 5
    assert len(choice.reads) == 15 and set(choice.reads) == set(cal)
    # A direct pairing would make a different choice. PGME never reads it.
    cal[3] = np.zeros(64)
    assert algo.decide(MID, cal, docs, "early") == (choice,)


def test_pgme_ordering_and_exact_random(algo: ModuleType) -> None:
    cal = {i: np.full(8, 3.0) for i in algo.CODES}
    for i in [1, 2, 4]:
        cal[i][:] = 2.0
    cal[16][:] = 15.0
    cal[32][:] = 12.0
    docs = np.arange(8)
    random = algo.decide(MID, cal, docs, "random")
    assert len(random) == 10
    assert {p.probes for p in random} == set(combinations([8, 16, 32, 64, 128], 2))
    assert all(len(p.reads) == 15 and p.code & sum(p.probes) == 0 for p in random)
    assert algo.decide(MID, cal, docs, "harmful")[0].probes == (16, 32)
    assert algo.decide(MID, cal, docs, "late")[0].probes == (8, 16)
    assert algo.decide(MID, cal, docs, "greedy")[0].code == 1
    direct = algo.decide(MID, cal, docs, "direct")[0]
    assert (
        len(direct.reads) == 15
        and direct.code == 3
        and direct.candidates == (1, 2, 4, 8)
    )
    for n in range(6):
        (choice,) = algo.decide(MID, cal, docs, "early", count=n)
        assert len(choice.reads) == 9 + 3 * n
        assert not set(choice.reads).intersection([3, 5, 6])
    with pytest.raises(ValueError, match="Invalid calibration"):
        algo.decide(MID, cal, docs, "early", count=6)


@pytest.mark.parametrize(
    ("mid", "code", "probes", "cells"),
    [("qwen3_1_7b", 4, (), 576), ("qwen3_4b", 34, (128, 64), 960)],
)
def test_pgme_reference_selection(
    algo: ModuleType, mid: str, code: int, probes: tuple[int, ...], cells: int
) -> None:
    source = importlib.import_module("pgme_inputs")
    orders, plans, _ = source.audit()
    assert len(orders) == 100 and len(plans[mid]) == 37
    cal = source.panel("calibration")[mid]
    for method in ("early", "marginal"):
        (decision,) = algo.decide(mid, cal, np.arange(64), method)
        assert decision.code == code
        assert len(decision.reads) * 64 == (cells if method == "early" else 2368)
        assert decision.probes == (probes if method == "early" else ())
    depth = importlib.import_module("kvcal_predict")
    x = np.stack([cal[c][orders[3, :16]] for c in algo.CODES])
    scores = depth.predict(mid, list(algo.CODES), x)["depth"]
    assert (
        algo.decide(mid, cal, orders[3, :16], "depth")[0].code
        == algo.CODES[scores.argmin()]
    )


def test_pgme_identical_gate_costs(algo: ModuleType) -> None:
    rng = np.random.default_rng(42)
    for mid in ("qwen3_1_7b", "qwen3_4b"):
        for n in algo.SIZES:
            for _ in range(4):
                x = {c: rng.uniform(1.0, 4.0, size=64) for c in algo.CODES}
                docs = rng.permutation(64)[:n]
                effects = {i: (x[i][docs] - x[0][docs]).mean() for i in algo.SINGLES}
                improvements = sorted(
                    (i for i in effects if effects[i] < 0), key=effects.__getitem__
                )
                for m in algo.MATCHED:
                    for d in algo.decide(mid, x, docs, m):
                        assert len(set(d.reads)) == (
                            15 if len(improvements) >= 3 else 9
                        )
                        if m == "direct" or not d.probes:
                            continue
                        assert tuple(improvements[:3]) == d.candidates
                        combined = [
                            np.mean(
                                [
                                    (x[i | p][docs] - x[p][docs]).mean()
                                    for p in (0, *d.probes)
                                ]
                            )
                            for i in d.candidates
                        ]
                        np.testing.assert_allclose(combined, d.scores, atol=1e-14)
                        assert d.code == sum(
                            d.candidates[j] for j in np.argsort(combined)[:2]
                        )


def test_pgme_random_expectation_and_cost(algo: ModuleType) -> None:
    metrics = importlib.import_module("pgme_metrics")
    zero = algo.Decision(0, (0, 1))
    one = algo.Decision(1, (0, 1))
    cases = [{"random": (zero,) * 3 + (one,) * 7}, {"random": (one,)}]
    truth = np.tile(np.arange(37, dtype=float) / 100 + 2, (12, 1))
    observed = metrics.Results.pool(cases, "random", 8, truth)
    assert observed.cost.tolist() == [16, 16]
    np.testing.assert_allclose(observed.loss, 2.0085)
    result = metrics.describe(observed, truth, observed)
    assert result["same_choice_rate"] == pytest.approx(0.7)
    assert result["worse_dp"] == pytest.approx(0.85)
    assert result["mean_path_ppl"] == pytest.approx(
        0.15 * np.exp(2) + 0.85 * np.exp(2.01)
    )
