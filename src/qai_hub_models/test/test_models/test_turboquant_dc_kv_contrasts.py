# SPDX-License-Identifier: BSD-3-Clause
"""DC-KV four-way contrasts, cohort pairing and immutable scoring plan."""

from __future__ import annotations

import importlib
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


def test_exchange_interaction_and_joint_document_resampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    stats = importlib.import_module("dc_kv_contrasts")
    base = 2 + np.arange(8) / 8
    z = np.arange(-4, 4) / 32
    right = base + np.arange(7, -1, -1) / 32
    data = {0: base, 1: base + z, 4: right, 5: right + z + 1 / 16}
    out = defaultdict(list)
    stats.evaluate("m", "test", data, {c: dict(code=c) for c in data}, out)
    effect = out["interaction_effects"][0]
    assert (
        effect["interaction_mean"]
        == effect["interaction_lo"]
        == effect["interaction_hi"]
        == 1 / 16
    )
    assert effect["interaction_sd"] == 0
    assert effect["both_win_docs"] == 2
    assert not effect["both_improve"]
    assert len(out["paired"]) == 6
    pair = next(
        row for row in out["paired"] if row["reference"] == 4 and row["code"] == 5
    )
    assert pair["delta_nll"] == z.mean() + 1 / 16
    assert pair["ppl_improvement_pct"] == pytest.approx(
        100 * (1 - math.exp(z.mean() + 1 / 16))
    )
    assert pair["wins"] == 2 and pair["losses"] == 5 and pair["ties"] == 1
    a = out["summary"][0]
    assert a["ppl"] == pytest.approx(math.exp(base.mean()))
    assert (
        a["ties"] == 8
        and a["ppl_improvement_pct_lo"] == a["ppl_improvement_pct_hi"] == 0
    )


def test_shared_baseline_is_not_exchange_agreement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    stats = importlib.import_module("dc_kv_contrasts")
    x = np.tile([10.0, -10.0], 4)
    z = np.tile([1.0, 1.0, -1.0, -1.0], 2)
    stats_row = stats.covariance(x, z, -z)
    assert stats_row["config_pearson"] > 0.99
    assert stats_row["exchange_pearson"] == pytest.approx(-1)
    assert stats_row["config_cov"] == pytest.approx(
        stats_row["config_identity"] + stats_row["cross_cov"]
    )
    assert stats.covariance(x, np.zeros_like(x), z)["exchange_spearman"] is None


def test_pool_never_resamples_one_document_into_the_other_cohort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    stats = importlib.import_module("dc_kv_contrasts")
    ix = stats.draws_for(64, True)
    assert ix.shape == (20000, 64)
    assert ix[:, :32].min() == 0 and ix[:, :32].max() == 31
    assert ix[:, 32:].min() == 32 and ix[:, 32:].max() == 63
    with pytest.raises(ValueError, match="32-document"):
        stats.draws_for(8, True)


@pytest.mark.parametrize(
    ("mid", "codes"), [("qwen3_1_7b", [0, 1, 4, 5]), ("qwen3_4b", [0, 24, 192, 216])]
)
def test_fixed_scores_and_counts(
    monkeypatch: pytest.MonkeyPatch, mid: str, codes: list[int]
) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    g = importlib.import_module("dc_kv_gpu")
    calls = []

    def score(split: str, requested: list[int], owner: str) -> dict[int, float]:
        calls.append((split, requested, owner))
        return dict.fromkeys(requested, 2.0)

    g.complete(mid, score)
    assert calls == [
        (s, codes, "fixed")
        for s in ("calibration", "validation", "test", "heldout", "new")
    ]
    assert sum(g.SIZES.values()) == 88


def test_nonadditive_codes_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    stats = importlib.import_module("dc_kv_contrasts")
    for codes in [(0, 1, 4, 6), (0, 1, 3, 4), (1, 2, 4, 6)]:
        with pytest.raises(ValueError, match="panel"):
            stats.evaluate(
                "m", "test", dict.fromkeys(codes, np.ones(8)), {}, defaultdict(list)
            )
