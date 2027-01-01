# SPDX-License-Identifier: BSD-3-Clause
"""Fixed probes, sealed replay, query accounting and resampled selection."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
BASE = "HHMMHHHMHMHHMLLLLLLLLLLLLMLLLLHLLLLH"


@pytest.fixture
def algo(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("pgme2a_search")


def panel() -> dict[str, np.ndarray]:
    design = importlib.import_module("pgme2a_design")
    return {name: np.ones(64) for name in design.masks(BASE)}


def test_pgme2a_masks_and_inputs(algo: ModuleType) -> None:
    design = importlib.import_module("pgme2a_design")
    prior = importlib.import_module("pgme_inputs")
    masks = design.masks(BASE)
    source = prior.audit()[1][design.MID]
    assert len(masks) == 49 and len(design.FRESH) == 12
    assert all(masks[design.legacy(c)] == r["mask"] for c, r in source.items())
    assert all(design.kv_bytes(m) == 38928384 for m in masks.values())
    for g, indices in [("A", (4, 18, 19)), ("B", (10, 20, 21)), ("C", (30, 31, 32))]:
        assert "".join(BASE[i] for i in indices) == "HLL"
        assert "".join(masks[g][i] for i in indices) == "MMM"
        for c in ("G2", "G4", "G6"):
            assert set(indices).isdisjoint(design.LAYERS[c])
            assert masks[g + "+" + c] not in (masks[c], masks[g])
    with pytest.raises(ValueError, match="mismatched source state"):
        design.masks(BASE[:4] + "L" + BASE[5:18] + "H" + BASE[19:])


def test_pgme2a_fixed_no_gate(algo: ModuleType) -> None:
    x = panel()
    for k in algo.CANDIDATES:
        x[k] += 1.0
    x["A+G6"] -= 0.7
    x["C+G4"] -= 0.5
    for k in algo.TARGETS:
        x[k][:] = np.nan
    ab = algo.decide(x, "A+B")
    bc = algo.decide(x, "late")
    assert not set(ab.reads) & set(algo.TARGETS)
    assert np.all(ab.choice == 2) and np.all(bc.choice == 1)
    np.testing.assert_allclose(ab.scores[0], [1 / 3, 1 / 3, 0.1])
    assert np.all(algo.decide(x, "single").choice == 1)
    assert np.all(algo.decide(x, "G7").choice == 1)
    assert len(ab.reads) == 12
    assert not set(ab.probes) & set(algo.CANDIDATES)


def test_pgme2a_marginal_and_direct(algo: ModuleType) -> None:
    x = panel()
    x["G4+G6"] -= 0.4
    for k in ("direct", "marginal"):
        result = algo.decide(x, k)
        assert np.all(result.choice == 3)
        assert len(result.reads) == (3 if k == "direct" else 27)
    np.testing.assert_allclose(result.scores[0], [0, -0.05, -0.05])
    assert np.all(algo.decide(x, "original").choice == 1)


def test_pgme2a_harmful_and_random(algo: ModuleType) -> None:
    x = panel()
    for k in ("B", "C"):
        x[k][:32] += 0.1
    x["C+G6"] -= 0.15
    choices, paths = algo.run(x)
    assert len(algo.PAIRS) == 10 and len(choices) == 21
    assert {d.probes for _, d in paths["harmful"]} == {("B", "C"), ("G7", "G8")}
    assert all(len(d.reads) == 15 for _, d in paths["harmful"])
    assert np.all(choices["harmful"][:32] == 2) and np.all(choices["harmful"][32:] == 1)
    assert choices["random"].shape == (64, 10)
    assert np.all((choices["random"] == 2).sum(axis=1) == 4)


def test_pgme2a_calibration_input_only(algo: ModuleType) -> None:
    x = panel()
    x["A+G6"][8:] -= 0.5
    order = np.tile(np.arange(64), (100, 1))
    select = importlib.import_module("pgme2a_select")
    batches, rows = select.selections(x, order)
    assert len(rows) == 8020 and (batches[8]["A+B"] == 1).all()
    assert (batches[16]["A+B"] == 2).all() and batches[64]["A+B"].shape == (1, 1)
    assert all(
        len(set(r["read_keys"].split())) * r["n"] == r["evaluations"] for r in rows
    )
    assert sum(r["seed"] == -1 for r in rows) == 20


def test_pgme2a_stability(algo: ModuleType) -> None:
    metrics = importlib.import_module("pgme2a_metrics")
    x = panel()
    x["A+G6"][:32] += 0.1
    x["A+G6"][32:] -= 0.1
    idx = np.array([[0] * 64, [63] * 64])
    result = metrics.joint_choices(x, 64, idx)
    np.testing.assert_allclose(result["A+B"], [[0, 1, 0, 0], [0, 0, 1, 0]])
    np.testing.assert_allclose(
        result["random"], np.array([[0, 1, 0, 0], [0, 0.6, 0.4, 0]])
    )


def test_pgme2a_real_phase1_endpoints(algo: ModuleType) -> None:
    prior = importlib.import_module("pgme_inputs")
    cal = prior.panel("calibration")["qwen3_4b"]
    x = {algo.legacy(k): np.atleast_1d(v.mean()) for k, v in cal.items()}
    for m, j in [("original", 2), ("single", 1), ("marginal", 2), ("direct", 1)]:
        assert algo.decide(x, m).choice[0] == j
