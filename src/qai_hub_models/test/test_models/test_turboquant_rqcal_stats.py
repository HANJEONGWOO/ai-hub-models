# SPDX-License-Identifier: BSD-3-Clause
"""Fixed-gain calibration, paired uncertainty, and held-out generalization checks."""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
CHOICE = dict(A=(0, 0), B=(-2, 2), C=(2, -2), D=(4, 0), E=(4, 2), F=(2, 2))


@pytest.fixture
def stats(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("rqcal_stats")


def _rows(mod: ModuleType, split: str) -> list[dict]:
    """Each penalty column has a different unique calibration optimum."""
    result = []
    for gain in mod.GRID:
        for i in range(32 if split == "heldout" else 8):
            s = 1 if i % 2 == 0 else -1
            g = hf = hq = 0.0
            if gain == CHOICE["C"]:
                g, hf, hq = 1 / 8 + s / 4, -s / 8, s / 8
            elif gain == CHOICE["D"]:
                g, hf, hq = 15 / 128, 0.0, s / 8
            elif gain == CHOICE["E"]:
                g, hf, hq = 14 / 128 + s / 4, s / 8, 0.0
            elif gain == CHOICE["F"]:
                g, hf, hq = 13 / 128 + s / 4, s / 8, s / 8
            if split != "calibration":
                # Force all held-out optima away from all six calibration choices.
                g = 0.5 if gain == (-4, -4) else 0.0
            penalty = (
                0.0
                if (gain == CHOICE["B"] and split == "calibration")
                or (gain == (-4, -4) and split != "calibration")
                else 1.0
            )
            result.append(
                dict(
                    model="q",
                    split=split,
                    file=f"{split}_{i:02d}",
                    alpha=gain[0],
                    beta=gain[1],
                    attention=penalty,
                    d1q=1 - g,
                    d0q=1 - g + hq,
                    d0f=1 + hf,
                    d1f=1.0,
                    nll=2 + s / 16 - (1 / 8 if gain == CHOICE["F"] else g),
                )
            )
    return result


def test_selection_and_safety(stats: ModuleType) -> None:
    cal = _rows(stats, "calibration")
    np.random.default_rng(0).shuffle(cal)
    assert stats.select(cal) == CHOICE
    with pytest.raises(ValueError, match="Unexpected"):
        stats.select(_rows(stats, "validation"))
    with pytest.raises(ValueError, match="Duplicate"):
        stats.select([*cal, cal[0]])
    with pytest.raises(ValueError, match="Missing"):
        stats.select(cal[1:])
    with pytest.raises(ValueError, match="Invalid"):
        stats.select([dict(cal[0], d1q=math.inf), *cal[1:]])
    next(r for r in cal if r["alpha"] == 0 and r["beta"] == 2)["d1f"] = 3.0
    with pytest.raises(ValueError, match="Nonzero history"):
        stats.select(cal)


def test_stable_tiebreak(stats: ModuleType) -> None:
    cal = _rows(stats, "calibration")
    for r in cal:
        r.update(d0q=1.0, d1q=1.0, d0f=1.0, d1f=1.0, attention=1.0)
    assert set(stats.select(cal).values()) == {(0, 0)}
    for r in cal:
        if r["alpha"] != 0:
            r["attention"] = 0.0
    assert stats.select(cal)["B"] == (-2, 0)


def test_full_grid_and_paired_effects(stats: ModuleType) -> None:
    rows = [r for s in stats.SPLITS for r in _rows(stats, s)]
    np.random.default_rng(0).shuffle(rows)
    out = {}
    stats.analyze("q", rows, out)
    assert len(out["candidates"]) == 100
    assert len(out["effects"]) == 25 * 56
    assert len(out["generalization"]) == 75
    assert len(out["documents"]) == 56 * 6
    assert len(out["paired"]) == 32
    assert len(out["summary"]) == 24
    for r in out["summary"]:
        assert (r["alpha"], r["beta"]) == CHOICE[r["method"]]
    c = next(
        r
        for r in out["candidates"]
        if (r["alpha"], r["beta"]) == CHOICE["C"] and r["split"] == "calibration"
    )
    assert c["hf"] == c["hq"] == c["i_rq"] == 0.0
    assert c["benefit_to_harm"] == c["harm_to_benefit"] == 4
    assert c["reversal_pct"] == 100.0
    assert c["score_C"] == 1 / 8
    assert c["score_D"] == c["score_F"] == pytest.approx(1 / 8 - 1 / 4 / math.sqrt(7))
    assert c["score_E"] == pytest.approx(1 / 8 - 1 / 8 / math.sqrt(7))
    h = next(
        r for r in out["summary"] if r["split"] == "heldout" and r["method"] == "F"
    )
    assert h["ppl"] == pytest.approx(math.exp(2 - 1 / 8))
    assert h["ppl_reduction_pct"] == pytest.approx(100 * (1 - math.exp(-1 / 8)))
    for r in out["paired"]:
        if r["split"] == "heldout" and r["variant"] == "F":
            assert r["nll_delta"] == r["nll_lower95"] == r["nll_upper95"] == -1 / 8
            assert r["nll_improved"] == r["kl_equal"] == 32
    gap = next(
        r
        for r in out["generalization"]
        if (r["alpha"], r["beta"]) == CHOICE["C"] and r["split"] == "validation"
    )
    assert gap["cal_i_rq_std"] == 1 / 4
    assert gap["g_gap"] == gap["nll_gain_gap"] == 1 / 8
    assert {r["candidates"] for r in out["correlations"]} == {10, 20, 25}
    assert stats._spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    assert stats._spearman([1.0, 2.0, 2.0], [3.0, 1.0, 1.0]) == pytest.approx(-1)
