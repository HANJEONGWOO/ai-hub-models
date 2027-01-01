# SPDX-License-Identifier: BSD-3-Clause
"""Phase 2-B diagnostics use frozen decisions and complete evaluation panels."""

from __future__ import annotations

import importlib
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def diagnostics(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("pgme2b_diagnostics")


@pytest.mark.parametrize("active", [True, False])
def test_regret_partitions_opportunity_cost(
    diagnostics: ModuleType, *, active: bool
) -> None:
    # The global minimum uses two groups. The best singleton is outside the
    # three-group pool. Finally G2 would improve over the selected G4.
    loss = dict.fromkeys(diagnostics.CODES, 5.0)
    loss.update({34: 1.0, 32: 2.0, 2: 3.0, 8: 4.0})
    row = diagnostics._decompose(loss, 1 | 2 | 8, 8, active)
    assert (row["best37"], row["best_k"], row["best_top3"]) == (34, 32, 2)
    assert row["regret"] == 3.0
    assert row["k_loss"] == row["candidate_loss"] == 1.0
    assert row["stop_loss"] == float(not active)
    assert row["ranking_loss"] == float(active)
    with pytest.raises(ValueError, match="outside"):
        diagnostics._decompose(loss, 1 | 2 | 8, 32, active)
    zero = diagnostics._decompose(loss, 1 | 2 | 8, 0, active)
    assert zero["k_loss"] == zero["regret"] == 4.0


def test_gate_eligibility_and_fallback(diagnostics: ModuleType) -> None:
    make = diagnostics.Decision
    paths = [
        make(0, ()),
        make(10, (), (2, 8)),
        make(34, (), (2, 8, 32), (64, 128)),
        make(10, (), (2, 8, 32), (64, 128)),
        make(10, (), (1, 2, 8), (64, 128)),
    ]
    gate = [paths[0], paths[2], *paths[2:]]
    top = np.array([42, 42, 42, 42, 11])
    k = np.array([0, 2, 2, 2, 2])
    out: dict[str, list[dict]] = defaultdict(list)
    diagnostics._candidates(32, "early", paths, top, k, gate, out)
    row = out["candidate_summary"][0]
    assert row["probe_rate"] == 3 / 5
    assert row["both_top3"] == 4 / 5
    assert row["both_candidate"] == 2 / 5
    assert row["both_given_probe"] == 2 / 3
    assert row["opportunity_given_stop"] == 1 / 2
    assert row["recovered_by_gate"] == 1
    for key in (
        "insufficient_k",
        "missing_top3",
        "lost_at_stop",
        "lost_at_ranking",
        "code34_rate",
    ):
        assert row[key] == 1 / 5
    g2 = out["candidate_frequency"][1]
    assert g2["group"] == "G2"
    assert g2["candidate_rate"] == 3 / 5
    assert g2["retained_rate"] == 4 / 5
    diagnostics._frequencies(32, "early", paths, out)
    assert out["stability"][0]["same_choice"] == 6 / 20
    diagnostics._frequencies(64, "early", paths[:1], out)
    assert out["stability"][1]["same_choice"] is None
    with pytest.raises(ValueError, match="inconsistent"):
        diagnostics._candidates(32, "early", paths, top, k + 1, gate, out)


def test_historical_candidate_diagnostics(diagnostics: ModuleType) -> None:
    source = importlib.import_module("pgme_inputs")
    search = importlib.import_module("pgme2b_search")
    cal = source.panel("calibration")["qwen3_4b"]
    old = source.panel("test")["qwen3_4b"]
    orders = source.audit()[0]
    trials = search.selections(cal, orders)
    out: dict[str, list[dict]] = defaultdict(list)
    # The partially observed test must never be used to compute 37-way regret.
    diagnostics.analyze(cal, orders, {"old": old, "new": {}}, trials, out)
    assert len(out["group_stats"]) == 201 * 8
    for row in out["group_stats"]:
        docs = np.arange(64) if row["n"] == 64 else orders[row["seed"], : row["n"]]
        diff = (cal[row["code"]] - cal[0])[docs]
        assert row["sd"] == pytest.approx(diff.std(ddof=1))
        assert row["lcb"] == pytest.approx(
            diff.mean() - diff.std(ddof=1) / np.sqrt(len(docs))
        )
    records = {(r["n"], r["method"]): r for r in out["candidate_summary"]}
    for method, rates in (
        ("early", [0.35, 0.5, 1]),
        ("gate", [0.39, 0.61, 1]),
        ("lcb", [0.63, 0.79, 1]),
    ):
        assert [records[n, method]["code34_rate"] for n in search.SIZES] == rates
    assert len(out["regret_trials"]) == 3 * (201 + 200)
    for r in out["regret_trials"]:
        assert r["regret"] == pytest.approx(
            r["k_loss"] + r["candidate_loss"] + r["stop_loss"] + r["ranking_loss"]
        )
        if r["split"] == "old":
            assert r["best37"] == 34
        else:
            assert r["split"] == "cv"
            # Compare to the unused suffix, including the 48/16 split.
            tail = orders[r["seed"], r["n"] :]
            assert r["nll"] == pytest.approx(cal[r["code"]][tail].mean())
    with pytest.raises(ValueError, match="37 placements"):
        diagnostics.analyze(
            cal, orders, {"old": {0: old[0]}}, trials, defaultdict(list)
        )
