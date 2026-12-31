# SPDX-License-Identifier: BSD-3-Clause
"""Crossed calibration grids, paired signs and whole-factor holdouts in DC-KV."""

from __future__ import annotations

import csv
import importlib
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def variance(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("dc_kv_variance")


def test_crossed_sums_and_untruncated_components(variance: ModuleType) -> None:
    # Independently centered background and document effects. Adding 100
    # changes the intercept only. Equal and opposite interactions cancel.
    x = np.array([[1.0, -1], [-1, 1]])
    r = variance._anova(x + 100)
    assert r["interaction_share"] == 1
    assert r["interaction_component"] == 4
    assert r["background_component"] == r["document_component"] == -2
    y = np.array([1.0, 2, 3])[:, None] + np.array([-5.0, 5])
    r = variance._anova(y)
    assert r["background_component"] == 1
    assert r["document_component"] == 50
    assert r["interaction_share"] == 0
    assert r["background_share"] == pytest.approx(2 / 77)
    assert r["document_share"] == pytest.approx(75 / 77)
    assert r["total_variance"] == pytest.approx(y.var())
    assert variance._anova(np.full((3, 2), 0.1))["interaction_share"] is None
    with pytest.raises(ValueError, match="two levels"):
        variance._anova(y[:1])


def test_lobo_lodo_exclude_entire_factor(variance: ModuleType) -> None:
    x = np.array([[-1.0, 1], [-2, -1], [3, -4]])
    # LOBO predicts each row from the other two rows. LODO predicts each
    # column from the only remaining column.
    v = variance._effects(x, np.array([[0, 0], [1, 1], [0, 1]]))
    lobo = np.array([[0.5, -2.5], [1, -1.5], [-1.5, 0]])
    assert v["lobo_mae"] == pytest.approx(np.abs(x - lobo).mean())
    assert v["lobo_mean_mae"] == pytest.approx(
        np.abs(x - lobo.mean(axis=1, keepdims=True)).mean()
    )
    assert v["lodo_rmse"] == pytest.approx(np.sqrt(np.mean((x[:, 0] - x[:, 1]) ** 2)))
    assert v["lodo_sign_accuracy"] == pytest.approx(1 / 3)
    assert v["sign_agreement"] == pytest.approx(1 / 3)
    assert v["background_win_rate"] == pytest.approx(2 / 3)
    assert v["retained_after_win_rate"] == pytest.approx(1 / 2)
    assert v["document_win_rate"] == pytest.approx(1 / 2)
    assert v["matched_document_sign_agreement"] == pytest.approx(1 / 3)
    assert v["delta_lo"] == pytest.approx(-1.3)
    assert v["delta_hi"] == pytest.approx(-1 / 30)
    assert v["ppl_improvement_pct"] == pytest.approx(100 * (1 - np.exp(-2 / 3)))


@pytest.mark.parametrize(
    ("mid", "count", "target", "wins", "backgrounds"),
    [("qwen3_1_7b", 851, 1, 17, 36), ("qwen3_4b", 1007, 24, 15, 21)],
)
def test_historical_grids(
    variance: ModuleType, mid: str, count: int, target: int, wins: int, backgrounds: int
) -> None:
    docs = defaultdict(list)
    with (TOOLS / "experiments/dckv_phase1/document_nll.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["model"] == mid and row["split"] == "calibration":
                docs[int(row["code"])].append(float(row["nll"]))
    scores = {code: np.array(v) for code, v in docs.items()}
    out = defaultdict(list)
    variance.analyze(mid, scores, out)
    raw = out["exchange_backgrounds"]
    assert len(raw) == count
    assert {(r["background"], r["changed"]) for r in raw} == {
        (b, c)
        for b in docs
        for c in docs
        if b & c == b and (b ^ c).bit_count() in (1, 2)
    }
    for row in raw:
        assert row["background"] | row["exchange"] == row["changed"]
        assert row["background"] & row["exchange"] == 0
        np.testing.assert_array_equal(
            [row[f"delta_{i:02d}"] for i in range(8)],
            scores[row["changed"]] - scores[row["background"]],
        )
    assert len(out["variance_decomposition"]) == len(out["exchange_effects"]) == 36
    for item in out["variance_decomposition"]:
        assert item["document_df"] == 7
        assert item["interaction_df"] == 7 * (item["backgrounds"] - 1)
        assert sum(
            item[t + "_share"] for t in ("document", "background", "interaction")
        ) == pytest.approx(1)
    (effect,) = [r for r in out["exchange_effects"] if r["exchange"] == target]
    assert effect["backgrounds"] == backgrounds
    assert effect["background_wins"] == wins
    assert effect["delta_lo"] < 0 < effect["delta_hi"]
    # A newly scored calibration placement must not enter this retrospective grid.
    with pytest.raises(ValueError, match="frozen DCKV"):
        variance.analyze(mid, dict(scores) | {216: np.ones(8)}, out)
    with pytest.raises(ValueError, match="frozen DCKV"):
        variance.analyze(mid, dict(scores) | {0: np.ones(7)}, out)
