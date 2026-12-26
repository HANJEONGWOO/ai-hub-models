# SPDX-License-Identifier: BSD-3-Clause
"""Check validation-only KV budget search traces and exhaustive comparisons."""

import importlib
import math
from collections.abc import Callable
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def search(monkeypatch: pytest.MonkeyPatch) -> Callable:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("dp_sweep_search").run_search


@pytest.mark.parametrize("size", [10, 13])
def test_unimodal_budget_sweep(search: Callable, size: int) -> None:
    for optimum in range(size):
        scores = {
            f"h{i:02d}": 2 + (i - optimum) ** 2 / 100 for i in reversed(range(size))
        }
        results = search(scores)
        expected = f"h{optimum:02d}"
        assert results["exhaustive"]["visited"] == sorted(scores)
        for method, record in results.items():
            trace = [name for batch in record["rounds"] for name in batch]
            assert record["visited"] == trace
            assert record["count"] == len(set(trace)) == len(trace)
            assert record["winner"] == min(trace, key=lambda k: (scores[k], k))
            assert record["exhaustive_winner"] == expected
            if method in ("exhaustive", "coarse_to_fine", "binary"):
                assert record["winner"] == expected
                assert record["hit"]
                assert record["regret_nll"] == record["delta_ppl_pct"] == 0


def test_anchor_rounds_and_cached_binary_probes(search: Callable) -> None:
    results = search({f"h{i:02d}": 2 + (i - 2) ** 2 / 100 for i in range(10)})
    anchors = ["h00", "h05", "h09"]
    assert results["coarse_to_fine"]["rounds"] == [
        anchors,
        ["h03"],
        ["h01", "h04"],
        ["h02"],
    ]
    assert results["local"]["rounds"] == [anchors, ["h01"]]
    assert results["two_best"]["rounds"] == [anchors, ["h01", "h04", "h06"]]
    assert results["binary"]["rounds"] == [["h04", "h05"], ["h02", "h03"], ["h01"]]
    assert results["local"]["regret_nll"] == pytest.approx(0.01)
    assert results["local"]["delta_ppl_pct"] == pytest.approx(100 * math.expm1(0.01))


def test_unseen_valley_does_not_affect_search(search: Callable) -> None:
    # h04 is a hidden global minimum between two windows of poor quality.
    scores = {f"h{i:02d}": 1 + i / 10 for i in range(13)}
    before = search(scores)
    scores["h04"] = 0.5
    after = search(scores)
    for method in ("coarse_to_fine", "local", "two_best"):
        trace = after[method]["visited"]
        assert trace == before[method]["visited"]
        assert trace[:3] == ["h00", "h06", "h12"]
        assert "h04" not in trace and not after[method]["hit"]
        assert after[method]["regret_nll"] == pytest.approx(0.5)


def test_dropped_binary_incumbent_and_ties(search: Callable) -> None:
    scores = {f"h{i:02d}": 2.0 for i in reversed(range(10))}
    assert all(r["winner"] == "h00" for r in search(scores).values())
    scores["h04"] = 1.8
    # The first comparison keeps [0,4], then an equal pair drops [3,4].
    assert search(scores)["binary"]["winner"] == "h04"
    scores["h03"] = 1.8
    assert search(scores)["binary"]["winner"] == "h03"


def test_invalid_sweep(search: Callable) -> None:
    scores = {f"h{i:02d}": 2.0 for i in range(10)}
    for value in (False, None, -1, math.nan, math.inf, "1.5"):
        with pytest.raises(ValueError, match="Invalid validation NLL"):
            search({**scores, "h06": value})
    with pytest.raises(ValueError, match="complete"):
        search({**scores, "h10": 2.0})
    scores["h12"] = scores.pop("h02")
    with pytest.raises(ValueError, match="complete"):
        search(scores)
