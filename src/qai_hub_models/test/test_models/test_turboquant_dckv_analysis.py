# SPDX-License-Identifier: BSD-3-Clause
"""Offline checks for fair mask support, ranks and document alignment."""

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
def analysis(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("dckv_analysis")


def test_ties_and_rank_support(analysis: ModuleType) -> None:
    scores = {i: float(i) for i in range(25)}
    predicted = {i: -value for i, value in scores.items()}
    view = analysis._metrics(scores, predicted, set(range(13)))
    assert view["predicted_rank"] == 13 and view["actual_best_code"] == 0
    assert view["spearman"] == pytest.approx(-1.0)
    assert view["pearson"] == pytest.approx(-1.0)
    assert view["recall5"] == 0 and view["recall10"] == pytest.approx(0.7)
    tied = analysis._metrics(scores, dict.fromkeys(scores, 1.0), {2, 4})
    assert tied["predicted_rank"] == 1 and tied["recall5"] is None
    assert tied["spearman"] is None and tied["pearson"] is None


def test_consensus_projection_and_exclusions(analysis: ModuleType) -> None:
    # One two-group interaction can be isolated by consensus in this fixture.
    def value(code: int) -> float:
        x = [1 if code & (1 << i) else -1 for i in range(8)]
        return 3 + sum(s / 2 ** (i + 5) for i, s in enumerate(x)) + x[0] * x[7] / 128

    designs = analysis.design_keys()
    pred, seen = analysis._boks_surrogate({c: value(c) for c in designs})
    assert seen == set(designs) | {0, 1, 128, 129}
    assert all(pred[c] == value(c) for c in range(256))


@pytest.mark.parametrize(
    ("mid", "bases", "n", "lo", "hi"),
    [("qwen3_1_7b", 24, 77, 31, 61), ("qwen3_4b", 25, 91, 52, 76)],
)
def test_matched_legacy_only(
    analysis: ModuleType, mid: str, bases: int, n: int, lo: int, hi: int
) -> None:
    with (TOOLS / "experiments/boks_phase1/document_nll.csv").open() as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if r["model"] == mid and r["split"] == "calibration"
        ]
    codes = {int(r["code"]) for r in rows}
    docs = {
        c: np.array([float(r["nll"]) for r in rows if int(r["code"]) == c])
        for c in codes
    }
    old = {c: float(v.mean()) for c, v in docs.items()}
    mask = analysis.plan(mid)["mask"]
    out = defaultdict(list)
    analysis._ablation(mid, old, mask, out)
    analysis._volatility(mid, docs, mask, out)
    ablation = out["depth_ablation"]
    assert len({r["early_mask"] for r in ablation}) == 56
    (depth,) = [r for r in ablation if r["is_depth"]]
    assert (depth["observed_anchors"], depth["n"]) == (bases, n)
    assert depth["anchor_coverage"] == bases / 32
    for r in ablation:
        other = r["early_mask"]
        expected = {
            c
            for c in codes
            if c.bit_count() > 1
            and (c & mask) != c
            and (c & other) != c
            and (c & mask) in old
            and (c & other) in old
        }
        assert expected == set(map(int, r["matched_codes"].split()))
        assert r["depth_n"] == r["matched_n"] == len(expected)
        assert r["matched_actual_best_code"] == r["depth_actual_best_code"]
    assert all(
        (r["min_common"], r["max_common"], r["comparisons"]) == (lo, hi, 55)
        for r in out["depth_random"]
    )
    assert len(out["depth_groups"]) == 8
    assert len(out["stability"]) == 6
    for i, r in enumerate(out["depth_groups"]):
        assert r["delta_variance"] == pytest.approx(
            (docs[1 << i] - docs[0]).var(ddof=1)
        )


def test_no_fit_on_common_targets(analysis: ModuleType) -> None:
    mid = "qwen3_1_7b"
    p = analysis.plan(mid)
    docs = {c: np.full(8, 2.0 + c / 256.0) for c in range(256)}
    cal = set(p["measure"])
    old = set(docs) - (cal - analysis.PAIRS - set(analysis.design_keys()))
    # Keep the four controls observed by the reference BOKS run in the fixture.
    _, seen = analysis._boks_surrogate({c: float(v[0]) for c, v in docs.items()})
    old |= seen
    before = defaultdict(list)
    analysis.analyze(mid, docs, old, p["early"], before)
    common = old - cal - seen - analysis.PAIRS
    predictions = before["prediction_pairs"]
    for m in ("DCKV", "BOKS", "Pairwise", "Single"):
        assert {
            r["code"] for r in predictions if r["method"] == m and r["common"]
        } == common
    assert {r["code"] for r in predictions if r["method"] == "DCKV"} == set(docs) - cal
    for r in before["prediction_metrics"]:
        assert r["rmse"] == pytest.approx(0.0)
        assert r["recall5"] == 1.0 and r["recall10"] == 1.0
    docs[min(common)] += 1.0
    after = defaultdict(list)
    analysis.analyze(mid, docs, old, p["early"], after)
    assert [r["predicted"] for r in predictions] == [
        r["predicted"] for r in after["prediction_pairs"]
    ]
    assert all(r["rmse"] > 0 for r in after["prediction_metrics"])
    docs[0] = np.ones(7)
    with pytest.raises(ValueError, match="eight calibration"):
        analysis.analyze(mid, docs, old, p["early"], after)
