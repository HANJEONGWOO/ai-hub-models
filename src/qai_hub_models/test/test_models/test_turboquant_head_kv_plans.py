# SPDX-License-Identifier: BSD-3-Clause
"""Check KV-head assignment, normalization and the unchanged Qwen layer controls."""

import importlib
import itertools
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def solver(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("head_kv_plans")


def historical(model: str = "qwen3_1_7b") -> dict:
    return json.loads(
        (TOOLS / "experiments/gain_kv_gpu" / model / "plans.json").read_bytes()
    )


def test_joint_head_assignment_matches_enumeration(solver: ModuleType) -> None:
    # A head may benefit from a second upgrade even when the first is costly.
    cost = np.array([[0.5, 1, 0], [2, 1, 1], [0.5, 0.4, 0.3], [0.25, 1, 1]])
    assignments = set(itertools.permutations([0, 0, 1, 2]))
    answer = solver._assign(cost)
    assert tuple(answer) in assignments
    assert sum(cost[range(4), answer]) == pytest.approx(
        min(sum(cost[range(4), a]) for a in assignments)
    )


@pytest.mark.parametrize("model", ["qwen3_1_7b", "qwen3_4b", "qwen3_8b"])
def test_head_budget_and_normalization(solver: ModuleType, model: str) -> None:
    controls = historical(model)
    n = len(controls["early"]["bits"])
    rng = np.random.default_rng(42)
    energy = rng.uniform(0.01, 5, (n, 8))
    sse = rng.random((n, 8, 3))
    plans = solver.build_plans(model, energy, sse, controls)
    for name, prev in (("early", "early"), ("fixed", "dp")):
        assert plans[name]["baseline_config_hash"] == controls[prev]["config_hash"]
        assert plans[name]["bits"] == [[pair] * 8 for pair in controls[prev]["bits"]]
    for p in plans.values():
        assert [p[t + "_heads"] for t in solver.TIERS] == [4 * n, 2 * n, 2 * n]
        assert p["key_average_bits"] == 5 and p["value_average_bits"] == 3
        assert p["allocated_cache_bytes"] == n * 8 * 1024 * 132
        selected = np.array(
            [
                [
                    sse[i, j, solver.PAIRS.index(tuple(pair))]
                    for j, pair in enumerate(layer)
                ]
                for i, layer in enumerate(p["bits"])
            ]
        )
        assert p["local_error_pct"] == pytest.approx(
            100 * np.mean(selected.sum(1) / (energy.sum(1) + 1e-12))
        )
        assert p["mean_head_error_pct"] == pytest.approx(
            100 * np.mean(selected / (energy + 1e-12))
        )
    assert (
        plans["head"]["mean_head_error_pct"]
        < plans["head_weighted"]["mean_head_error_pct"]
    )
    assert plans["head_weighted"]["local_error_pct"] < plans["head"]["local_error_pct"]
    assert len({p["config_hash"] for p in plans.values()}) == 4
    rows = solver.head_rows(energy, sse, plans)
    assert len(rows) == n * 8
    for i, r in enumerate(rows):
        assert (r["layer"], r["head"]) == divmod(i, 8)
        assert r["head_plan"] == plans["head"]["tiers"][r["layer"]][r["head"]]
        assert r["low_to_medium_pp"] == pytest.approx(r["low_pct"] - r["medium_pct"])
        assert r["medium_to_high_pp"] == pytest.approx(r["medium_pct"] - r["high_pct"])


def test_hash_depends_on_mask_and_not_method(solver: ModuleType) -> None:
    plans = solver.build_plans(
        "qwen3_1_7b", np.ones((28, 8)), np.zeros((28, 8, 3)), historical()
    )
    assert plans["head"]["bits"] == plans["head_weighted"]["bits"]
    assert plans["head"]["config_hash"] == plans["head_weighted"]["config_hash"]


def test_reject_invalid_costs_and_controls(solver: ModuleType) -> None:
    energy, sse = np.ones((28, 8)), np.ones((28, 8, 3))
    source = historical()
    for e, s in [
        (energy[1:], sse),
        (energy, sse[:, :, :2]),
        (-energy, sse),
        (energy, -sse),
        (energy, np.full_like(sse, np.nan)),
    ]:
        with pytest.raises(ValueError, match="calibration inputs"):
            solver.build_plans("qwen3_1_7b", e, s, source)
    source["early"]["allocated_cache_bytes"] += 1
    with pytest.raises(ValueError, match="CL1024"):
        solver.build_plans("qwen3_1_7b", energy, sse, source)
    source["dp"]["config_hash"] = "tampered"
    with pytest.raises(ValueError, match="historical plan"):
        solver.build_plans("qwen3_1_7b", energy, sse, source)
