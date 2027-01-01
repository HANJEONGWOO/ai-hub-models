# SPDX-License-Identifier: BSD-3-Clause
"""Pairing, fixed-candidate control and calibration-only PGME diagnostics."""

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
    module = importlib.import_module("pgme2a_diagnostics")
    monkeypatch.setattr(importlib.import_module("pgme_redundancy"), "RESAMPLES", 64)
    return module


def _panel() -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    rng = np.random.default_rng(271)
    x = rng.normal(0, 0.01, (3, 64))
    x -= x.mean(axis=1, keepdims=True)
    single = x + np.array([[-0.005], [-0.003], [0.002]])
    cal = {"DP": rng.uniform(2, 3, 64)}
    for k, c in enumerate(("G2", "G4", "G6")):
        cal[c] = cal["DP"] + single[k]
    for p in ("G7", "G8", "A", "B", "C"):
        cal[p] = cal["DP"] + rng.normal(0.005, 0.01, 64)
        for k, c in enumerate(("G2", "G4", "G6")):
            effect = single[k]
            if p == "A":
                effect = -x[k] + [-0.005, 0.010, -0.015][k]
            cal[p + "+" + c] = cal[p] + effect
    # Deliberately omit candidate-by-candidate calibration cells.
    old = {
        "DP": np.full(32, 2.7),
        "G2+G4": np.full(32, 2.68),
        "G2+G6": np.full(32, 2.69),
    }
    new = {"DP": old["DP"], "G2+G4": old["G2+G6"], "G2+G6": old["G2+G4"]}
    return cal, {"old": old, "new": new}


def test_pgme2a_paired_effects(diagnostics: ModuleType) -> None:
    cal, tests = _panel()
    out: dict[str, list[dict]] = defaultdict(list)
    diagnostics.analyze(cal, tests, out)
    assert len(out["probe_effects"]) == 16 * 3
    assert len(out["probe_strength"]) == 10
    assert len(out["probe_control"]) == 6
    for row in out["probe_control"]:
        k = row["candidate"]
        x = (cal["A+" + k] - cal["A"] - cal["C+" + k] + cal["C"]) / 3
        assert row["ab_minus_bc"] == pytest.approx(np.mean(x))
        assert row["ab_minus_bc_se"] == pytest.approx(np.std(x, ddof=1) / 8)
        assert row["ab_final"] == "G2+G6"
        assert row["bc_final"] == "G2+G4"
        assert row["test_ab_minus_bc"] == pytest.approx(
            0.01 if row["split"] == "old" else -0.01
        )
    r = next(
        record
        for record in out["probe_effects"]
        if record["method"] == "A" and record["candidate"] == "G4"
    )
    assert r["conditional"] == pytest.approx(0.01)
    assert r["score"] == pytest.approx(0.0035)
    assert r["base_se"] > 0
    assert r["score_se"] == pytest.approx(0)
    a = next(record for record in out["probe_strength"] if record["probe"] == "A")
    assert a["delta_sd"] == pytest.approx((cal["A"] - cal["DP"]).std(ddof=1))


def test_pgme2a_background_correlations(diagnostics: ModuleType) -> None:
    cal, tests = _panel()
    out: dict[str, list[dict]] = defaultdict(list)
    diagnostics.analyze(cal, {"old": tests["old"]}, out)
    rows = out["probe_correlations"]
    assert len(rows) == 21 * 4
    for r in rows:
        if r["left"] == "DP" and r["right"] == "A":
            assert r["mean"] == pytest.approx(-1)
            if r["contrast"] != "mean":
                assert r["right_position"] == "mixed"
        if r["left"] == "DP" and r["right"] == "C" and r["contrast"] == "G2-G6":
            assert r["right_position"] == "after"
        if r["left"] == "DP" and r["right"] == "G8" and r["contrast"] == "G2-G6":
            assert r["right_position"] == "before"
        if r["left"] == "A" and r["right"] == "B":
            assert r["mean"] == pytest.approx(-1)
    assert {row["count"] for row in out["probe_relationships"]} == {4, 5}
    assert {r["split"] for r in out["probe_strength"]} == {"old"}
    cal["G2"][1] = np.nan
    with pytest.raises(ValueError, match="calibration"):
        diagnostics.analyze(cal, tests, out)


def test_pgme2a_constant_contrasts(diagnostics: ModuleType, tmp_path: Path) -> None:
    cal, tests = _panel()
    out: dict[str, list[dict]] = defaultdict(list)
    diagnostics.analyze(dict.fromkeys(cal, np.ones(64)), tests, out)
    assert all(r["final"] == "G2+G4" for r in out["probe_effects"])
    assert all(r["mean"] is None for r in out["probe_correlations"])
    assert all(r["pearson"] is None for r in out["probe_relationships"])
    figures = diagnostics.plot(tmp_path, out)
    assert len(figures) == 2
    assert all(
        (tmp_path / name).read_bytes().startswith(b"\x89PNG") for name in figures
    )
