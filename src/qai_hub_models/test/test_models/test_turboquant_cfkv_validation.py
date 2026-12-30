# SPDX-License-Identifier: BSD-3-Clause
"""Guard separation of inference observables and token-level outcomes."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.mark.parametrize(("mid", "heads"), [("qwen3_1_7b", 16), ("qwen3_4b", 32)])
def test_frozen_references_and_feature_validation(
    monkeypatch: pytest.MonkeyPatch, mid: str, heads: int
) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    measure = importlib.import_module("cfkv_measure")
    mod = importlib.import_module("cfkv_controls")
    attn = importlib.import_module("cfkv_attention")
    _, refs = mod.archive(mid)
    test = refs["test"]
    losses = dict(test, L01=test["L11"], L10=test["L00"])
    losses.update(measure.derive(losses))
    p = np.full((1023, heads), 0.125, np.float32)
    rows = attn.aggregate(
        [
            dict(
                score_error=-p,
                abs_score_error=p,
                attention_mass=p,
                mass_delta=p,
                sensitivity=p * (1 - p),
            )
        ]
        * 8
    )
    measure.verify(mid, losses, rows, test)
    with pytest.raises(ValueError, match="feature table"):
        measure.verify(mid, losses, dict(rows, target=losses["L00"]), test)
    with pytest.raises(AssertionError):
        measure.verify(mid, losses, dict(rows, position=rows["position"] + 1), test)
    with pytest.raises(AssertionError):
        measure.verify(mid, losses, rows, dict(test, L11=test["L00"]))


def test_same_column_selected_only_on_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    report = importlib.import_module("cfkv_report")
    scores = [
        dict(model="a", split=s, feature="mass_delta", head=h, spearman=r)
        for s, v in {
            "calibration": (-0.5, 0.2),
            "validation": (0.1, 0.7),
            "test": (0.0, 1.0),
        }.items()
        for h, r in enumerate(v)
    ]
    out = {"correlations": scores, "transfer": []}
    report.transfer("a", out)
    assert [x["head"] for x in out["transfer"]] == [0, 0, 0]
    assert [x["spearman"] for x in out["transfer"]] == [-0.5, 0.1, 0.0]


def test_rank_diagnostic_with_ties(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    rank = importlib.import_module("cfkv_report").rank_diagnostic
    score = np.array([[1, 2, 3], [4, 1, 2]])
    robust = np.array([[1.0, 0.0, -1.0], [1.0, 0.0, -1.0]])
    # Positive scores 1 and 4 vs [2,3,1,2] yield 0.5 and 4.0 wins.
    assert rank(score, robust)["auc"] == 4.5 / 8
    assert rank(-score, robust)["auc"] == 3.5 / 8
    assert rank(robust, robust)["lower95"] == 1
    assert rank(np.zeros_like(score), robust)["upper95"] == 0.5
    assert rank(score, np.zeros_like(robust))["auc"] is None
