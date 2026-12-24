# SPDX-License-Identifier: BSD-3-Clause
"""Check document pairing and reproducible KV-head quality comparisons."""

import hashlib
import importlib
import math
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def case(monkeypatch: pytest.MonkeyPatch) -> tuple:
    monkeypatch.syspath_prepend(str(TOOLS))
    compare = importlib.import_module("head_kv_compare")
    plans = {
        name: dict(local_error_pct=10 - j, mean_head_error_pct=9 - j)
        for j, name in enumerate(compare.PLANS)
    }
    docs = []
    for split in compare.SPLITS:
        for name in plans:
            for i in range(8):
                file = f"{split}_{i}"
                mean = 2 + i / 8
                if name == "head":
                    mean += (i - 5) / 32
                elif name == "head_weighted":
                    mean -= 1 / 8
                docs.append(
                    dict(
                        split=split,
                        plan=name,
                        file=file,
                        tokens_sha256=hashlib.sha256(file.encode()).hexdigest(),
                        nll_sum=mean * 1023,
                        scored_tokens=1023,
                        mean_nll=mean,
                    )
                )
    return compare.summarize, docs, plans


def test_head_paired_bootstrap(case: tuple) -> None:
    summarize, docs, plans = case
    scores, pairs = summarize(docs, plans)
    np.random.default_rng(8).shuffle(docs)
    assert summarize(docs, plans) == (scores, pairs)
    assert len(scores) == 8 and len(pairs) == 10
    assert scores[0]["mean_nll"] == 2 + 3.5 / 8
    assert scores[0]["ppl"] == pytest.approx(math.exp(2 + 3.5 / 8))
    assert scores[0]["scored_tokens"] == 8184
    row = next(r for r in pairs if r["plan"] == "head" and r["reference"] == "fixed")
    assert (row["wins"], row["ties"], row["losses"]) == (5, 1, 2)
    deltas = (np.arange(8) - 5) / 32
    boot = np.random.default_rng(42).choice(deltas, size=(20000, 8)).mean(axis=1)
    assert (row["ci_low"], row["ci_high"]) == pytest.approx(
        np.percentile(boot, [2.5, 97.5])
    )
    assert row["delta_nll"] == deltas.mean()
    assert row["delta_ppl_pct"] == pytest.approx(100 * math.expm1(deltas.mean()))
    constant = next(
        r for r in pairs if r["plan"] == "head_weighted" and r["reference"] == "early"
    )
    assert constant["ci_low"] == constant["ci_high"] == -1 / 8


def test_reject_unpaired_or_invalid_head_scores(case: tuple) -> None:
    summarize, docs, plans = case
    for message, bad in (
        ("Missing", docs[1:]),
        ("Duplicate", [*docs, docs[-1]]),
        (
            "overlapping",
            [
                *docs[:32],
                {**docs[32], "tokens_sha256": docs[0]["tokens_sha256"]},
                *docs[33:],
            ],
        ),
        ("Unpaired", [{**docs[0], "file": "other"}, *docs[1:]]),
        ("Invalid", [{**docs[0], "mean_nll": 0}, *docs[1:]]),
        ("Invalid", [{**docs[0], "nll_sum": math.nan}, *docs[1:]]),
        ("Invalid", [{**docs[0], "scored_tokens": 1022}, *docs[1:]]),
    ):
        with pytest.raises(ValueError, match=message):
            summarize(bad, plans)
