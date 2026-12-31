# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the BOKS search protocol without CUDA, model files or test answers."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def search(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("boks_search")


def _loss(code: int) -> float:
    """A quadratic response with one interaction and a 53 main-effect mask."""
    pair = (1 if code & 2 else -1) * (1 if code & 32 else -1)
    return 4 + (code ^ 53).bit_count() / 32 + pair / 8


def test_design_and_split_isolation(search: ModuleType) -> None:
    calls = []

    def score(split: str, codes: list[int], stage: str) -> dict:
        assert split in ("calibration", "validation")
        assert len(codes) == len(set(codes)) and set(codes) <= set(range(256))
        calls.append((split, stage, tuple(codes)))
        if split == "calibration":
            return {c: _loss(c) for c in codes}
        # On validation the interaction reverses, favoring the square's 11 corner.
        return {
            c: 4
            + (c ^ 55).bit_count() / 16
            - (1 if c & 2 else -1) * (1 if c & 32 else -1) / 8
            for c in codes
        }

    result = search.search(score)
    fit = result["fit"]
    order, shortlist = result["order"], result["shortlist"]
    assert order["A"] == [] and shortlist["A"] == [0]
    assert order["E"] == search.keys() and len(order["E"]) == 32
    assert fit["main"] == 53 and fit["pair"] == [1, 5]
    assert fit["square"] == [21, 53, 23, 55]
    assert order["F"] == [*order["E"], *fit["square"]]
    assert len(set(order["F"])) == 36
    assert result["design_best"] == 117
    assert shortlist["E"] == [0, 117, 53]
    assert shortlist["F"] == [0, 117, 21, 53, 23, 55]
    assert result["contrasts"]["calibration"]["actual"] == 0.5
    assert result["contrasts"]["validation"]["actual"] == -0.5
    assert result["winner"]["F"] == 55 and result["winner"]["E"] == 0
    assert 55 not in shortlist["E"]
    # Calibration always finishes before the first validation request.
    assert all(row[0] == "calibration" for row in calls[: -len(search.METHODS)])
    assert set(calls[-len(search.METHODS) :]) == {
        ("validation", "val_" + m, tuple(shortlist[m])) for m in search.METHODS
    }
    for codes in shortlist.values():
        assert 1 <= len(codes) <= 6 and codes[0] == 0

    # Poisoned test answers cannot alter the winners. Each split scores
    # just the union of selected configurations, once per configuration.
    frozen = result["winner"].copy()
    tests = []

    def heldout(split: str, codes: list[int], stage: str) -> dict:
        tests.append((split, codes, stage))
        return {c: 0.0 if c == 0 else 1000.0 for c in codes}

    search.tests(result["winner"], heldout)
    assert tests == [("test", [0, 55], "fixed"), ("heldout", [0, 55], "fixed")]
    assert frozen == result["winner"]


def test_random_budget_and_repeatability(search: ModuleType) -> None:
    def score(split: str, codes: list[int], stage: str) -> dict:
        return {c: _loss(c) for c in reversed(codes)}

    result = search.search(score)
    assert result == search.search(score)
    assert search.RANDOM == ("B42", "B43", "B44")
    assert search.SEEDS == (42, 43, 44)
    for seed in (42, 43, 44):
        expected = (
            np.random.Generator(np.random.PCG64(seed))
            .choice(np.arange(1, 256), 35, replace=False)
            .tolist()
        )
        method = f"B{seed}"
        codes = result["order"][method]
        assert codes == [0, *expected]
        assert len(set(codes)) == 36
        assert result["shortlist"][method] == [
            0,
            *sorted(expected, key=lambda c: (_loss(c), c))[:5],
        ]
        assert result["winner"][method] == min(codes, key=lambda c: (_loss(c), c))


def test_pairwise_uses_only_direct_observations(search: ModuleType) -> None:
    measurements = {k: _loss(k) for k in range(256) if k.bit_count() <= 2}
    expected = [_loss(k) for k in range(256)]
    result = search.search(lambda s, codes, stage: {k: _loss(k) for k in codes})
    assert len(result["order"]["D"]) == 37
    assert set(result["order"]["D"]) == set(measurements)
    assert result["predicted"] == expected
    assert result["winner"]["D"] == 53
    assert 53 not in measurements
    assert result["shortlist"]["D"] == [
        0,
        *sorted(range(1, 256), key=lambda k: (expected[k], k))[:5],
    ]
    with pytest.raises(ValueError, match="interpolation"):
        search.quadratic({**measurements, 7: _loss(7) + 1})


def test_greedy_fresh_neighbor_limit(search: ModuleType) -> None:
    # All swaps that switch on a new bit help equally. The search cannot
    # reach the true minimum (255) before the 36th distinct observation.
    result = search.search(
        lambda s, codes, stage: {k: 8 - k.bit_count() / 4 for k in codes}
    )
    steps = result["greedy"]
    assert [step["end"] for step in steps] == [1, 3, 7, 15, 31, 31]
    assert steps[-1]["new"] == [30, 29]
    visited = [0]
    for step in steps:
        assert all((k ^ step["start"]).bit_count() == 1 for k in step["new"])
        assert not set(visited).intersection(step["new"])
        visited.extend(step["new"])
        if step["end"] != step["start"]:
            assert step["end"].bit_count() == step["start"].bit_count() + 1
    assert len(visited) == 36 and visited == result["order"]["C"]
    assert result["winner"]["C"] == 31


def test_flat_objective_stops_and_deduplicates(search: ModuleType) -> None:
    result = search.search(lambda s, codes, stage: dict.fromkeys(reversed(codes), 3.0))
    assert set(result["winner"].values()) == {0}
    assert len(result["greedy"]) == 1 and result["greedy"][0]["end"] == 0
    assert len(result["order"]["C"]) == 9
    assert result["shortlist"]["D"] == [0, 1, 2, 3, 4, 5]
    assert result["shortlist"]["E"] == [0] and result["shortlist"]["F"] == [0, 2, 1, 3]
    assert len(result["order"]["F"]) == 34


def test_scoped_checkpoint_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Replay two precomputed CPU batches. Any attempt to run GPU work must fail."""
    monkeypatch.syspath_prepend(str(TOOLS))
    gpu = importlib.import_module("boks_gpu")

    def reject_gpu() -> None:
        pytest.fail("A complete checkpoint should not trigger GPU work")

    monkeypatch.setattr(gpu.torch.cuda, "synchronize", reject_gpu)
    docs = {"calibration": {"d0": 0, "d1": 1}, "validation": {"v0": 2, "v1": 3}}
    prior = {"calibration": {"d0": np.ones(1023), "d1": np.full(1023, 2.0)}}
    for i, (split, codes, owner) in enumerate(
        [("calibration", [5, 9], "orthogonal"), ("validation", [5], "val_F")]
    ):
        losses = np.full((len(codes), 2, 1023), i + 3.0)
        losses[0, 1] += 1
        gpu.save(
            tmp_path,
            f"batch{i:03d}",
            dict(loss=losses),
            dict(
                identity="run",
                split=split,
                documents=list(docs[split]),
                codes=codes,
                owner=owner,
                seconds=0.0,
            ),
        )

    def cached(identity: str = "run") -> Any:
        return gpu.Evaluator(tmp_path, identity, None, {}, docs, prior)

    evaluator = cached()
    assert evaluator.request("calibration", [5, 0, 9, 5], "orthogonal") == {
        5: 3.5,
        0: 1.5,
        9: 3.0,
    }
    assert evaluator.request("calibration", [9, 5], "square") == {9: 3.0, 5: 3.5}
    assert len(evaluator.records) == 1
    assert evaluator.request("validation", [5], "val_F") == {5: 4.5}
    assert len(evaluator.records) == 2
    with pytest.raises(ValueError, match="identity"):
        cached("changed").request("calibration", [5, 9], "orthogonal")
    with pytest.raises(ValueError, match="Changed GPU batch"):
        cached().request("calibration", [9, 5], "orthogonal")
