# SPDX-License-Identifier: BSD-3-Clause
"""Held-out exchange diagnostics on synthetic, disjoint PGME panels."""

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
def exchange(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    module = importlib.import_module("pgme2a_transfer")
    monkeypatch.setattr(module, "RESAMPLES", 127)
    return module


def test_pgme2a_hidden_and_direct_pairs_excluded(exchange: ModuleType) -> None:
    # G4, every combination with G4 and the direct G2+G6 pair are absent.
    x = {"DP": np.zeros(2), "G2": np.ones(2), "G6": np.full(2, 7.0)}
    for p, d in zip(("G7", "G8", "A", "B", "C"), range(1, 6), strict=True):
        x[p] = np.array([4.0, d])
        x[f"{p}+G2"] = np.array([d, d])
        x[f"{p}+G6"] = np.zeros(2)
    pred = exchange._predict(x, "G2", "G6")
    assert len(pred) == 18
    np.testing.assert_allclose(pred["single"], -6)
    np.testing.assert_allclose(pred["A"], -1.5)
    np.testing.assert_allclose(pred["A+B"], 1 / 3)
    np.testing.assert_allclose(pred["late"], 1)
    np.testing.assert_allclose(pred["early"], -2 / 3)
    np.testing.assert_allclose(pred["original"], -1)
    # All singleton probes tie in the first fold, G7 then G8 win.
    np.testing.assert_allclose(pred["harmful"].ravel(), [-1, 1])
    option = [(p + q - 6) / 3 for p, q in combinations(range(1, 6), 2)]
    np.testing.assert_allclose(pred["random"], [option, option])


def test_pgme2a_transfer_ties_and_option_averaging(exchange: ModuleType) -> None:
    # Predicting a tie selects the lower group ID. Score each option before averaging.
    scores = exchange._metrics(np.array([0, 4, -2]), np.array([2, 0, -3]))
    assert scores["accuracy"] == pytest.approx(2 / 3)
    assert scores["regret"] == pytest.approx(2 / 3)
    assert scores["rmse"] == pytest.approx(np.sqrt(7))


def _panels() -> tuple[dict, dict, np.ndarray]:
    rng = np.random.default_rng(36)
    groups = ("G2", "G4", "G6")
    probes = ("G7", "G8", "A", "B", "C")
    target = ("G2+G4", "G2+G6", "G4+G6")
    ids = (
        "DP",
        *groups,
        *probes,
        *target,
        *(p + "+" + i for p in probes for i in groups),
    )
    cal = {k: rng.normal(2.7, 0.015, 64) for k in ids}
    hold = {k: rng.normal(2.7, 0.015, 32) for k in target}
    tests = {"old": hold, "new": {k: 5.4 - v for k, v in hold.items()}}
    orders = np.stack([rng.permutation(64) for _ in range(100)])
    return cal, tests, orders


def test_pgme2a_transfer_cv_random_and_paired_draws(
    exchange: ModuleType, tmp_path: Path
) -> None:
    cal, tests, orders = _panels()
    out: dict[str, list[dict]] = defaultdict(list)
    exchange.analyze(cal, tests, orders, out)
    summaries = {(r["split"], r["method"]): r for r in out["transfer"]}
    assert len(summaries) == 3 * 18
    assert len(out["transfer_cases"]) == 3 * 3 * 18
    assert summaries["cv", "random"]["folds"] == 100
    assert summaries["cv", "random"]["options"] == 10
    assert summaries["old", "early"]["accuracy"] + summaries["new", "early"][
        "accuracy"
    ] == pytest.approx(1)
    # Hidden G4 gives the G2+G4 versus G4+G6 contest. Recompute every
    # CV choice from the training half and score only on the other half.
    predicted = (
        cal["G2"] - cal["G6"] + cal["A+G2"] - cal["A+G6"] + cal["B+G2"] - cal["B+G6"]
    ) / 3
    gap = cal["G2+G4"] - cal["G4+G6"]
    accuracy = np.mean(
        [
            np.sign(predicted[ix[:32]].mean()) == np.sign(gap[ix[32:]].mean())
            for ix in orders
        ]
    )
    row = next(
        r
        for r in out["transfer_cases"]
        if r["split"] == "cv" and r["method"] == "A+B" and r["hidden"] == "G4"
    )
    assert row["accuracy"] == pytest.approx(accuracy)
    for split in tests:
        a = summaries[split, "random"]
        options = [summaries[split, m] for m in exchange.PAIRS]
        for key in ("accuracy", "rmse", "regret"):
            power = 2 if key == "rmse" else 1
            assert a[key] ** power == pytest.approx(
                np.mean([o[key] ** power for o in options])
            )
        draws = np.random.default_rng(42).integers(32, size=(127, 32))
        delta = []
        for u, v in combinations(tests[split], 2):
            observed = (tests[split][u] - tests[split][v])[draws].mean(axis=1)
            i, j = (
                next(iter(set(x.split("+")) - set(y.split("+"))))
                for x, y in ((u, v), (v, u))
            )
            m = cal[i] - cal[j] + cal["B+" + i] - cal["B+" + j]
            choices = [
                (m + cal[p + "+" + i] - cal[p + "+" + j]).mean() <= 0
                for p in ("A", "C")
            ]
            penalties = [
                np.abs(observed) * ((observed <= 0) != pick) for pick in choices
            ]
            delta.append(penalties[0] - penalties[1])
        paired = next(
            r
            for r in out["transfer_paired"]
            if r["split"] == split and r["method"] == "A+B" and r["reference"] == "late"
        )
        np.testing.assert_allclose(
            [paired["regret_delta_lo"], paired["regret_delta_hi"]],
            np.percentile(np.mean(delta, axis=0), [2.5, 97.5]),
            atol=1e-14,
        )
    assert exchange.plot(tmp_path, out) == ["transfer.png"]
    assert (tmp_path / "transfer.png").read_bytes().startswith(b"\x89PNG")


def test_pgme2a_transfer_old_only_and_failure_modes(exchange: ModuleType) -> None:
    cal, tests, orders = _panels()
    out: dict[str, list[dict]] = defaultdict(list)
    exchange.analyze(cal, {"old": tests["old"]}, orders, out)
    assert {r["split"] for r in out["transfer"]} == {"cv", "old"}
    cal["A"][0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        exchange.analyze(cal, tests, orders, out)
    orders[0, 32] = orders[0, 0]
    with pytest.raises(ValueError, match="permutations"):
        exchange.analyze(cal, tests, orders, out)
