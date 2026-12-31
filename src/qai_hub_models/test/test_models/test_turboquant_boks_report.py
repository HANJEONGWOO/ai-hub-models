# SPDX-License-Identifier: BSD-3-Clause
"""Verify BOKS post-processing with a deterministic CPU-only response surface."""

from __future__ import annotations

import importlib
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


def test_boks_report(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    report = importlib.import_module("boks_report")
    search = importlib.import_module("boks_search")
    model = "qwen3_1_7b"
    masks = report.design.plans(model, "HHHHHHHHLLHLLLLLLLLLLLLLLLML")
    splits = {"calibration": 8, "validation": 8, "test": 8, "heldout": 32}
    docs = {
        s: [
            dict(
                file=f"{s}{i}",
                title=str(i),
                document_sha256="doc",
                offset=256,
                tokens_sha256="token",
            )
            for i in range(n)
        ]
        for s, n in splits.items()
    }
    mock = SimpleNamespace(
        model=model,
        docs=docs,
        masks=masks,
        origin={},
        batches=[],
        cache={
            str(c): dict(
                mask=m, config_hash=str(c), cache_bytes=report.design.kv_bytes(m)
            )
            for c, m in masks.items()
        },
        data={s: {} for s in splits},
    )

    def loss(c: int, s: str) -> np.ndarray:
        mu = (
            3.0
            + (3 if s == "heldout" else 1) * (c ^ 3).bit_count() / 32
            + int(c & 3 == 3) / 64
        )
        return np.broadcast_to(
            (mu + np.arange(splits[s])[:, None] / 128), (splits[s], 1023)
        )

    def score(s: str, codes: list[int], stage: str) -> dict[int, float]:
        d = mock.data[s]
        if not d and s != "heldout":
            d[0] = loss(0, s)
            mock.origin[s, 0] = "archive"
        fresh = [c for c in codes if c not in d]
        if fresh:
            name = str(len(mock.batches))
            mock.batches.append(
                dict(
                    split=s,
                    batch=name,
                    owner=stage,
                    seconds=len(fresh) * 2.0,
                    peak_bytes=100,
                    reserved_bytes=128,
                    masks=len(fresh),
                    forwards=len(fresh) * splits[s],
                )
            )
            for c in fresh:
                d[c] = loss(c, s)
                mock.origin[s, c] = name
        return {c: float(d[c].mean()) for c in codes}

    sel = search.search(score)
    search.tests(sel["winner"], score)
    out = defaultdict(list)
    means = report.accuracy(mock, sel, out)
    report.design_tables(mock, sel, means, out)
    report.cost(mock, sel, out)
    assert len(out["interactions"]) == 28 and len(out["space"]) == 256
    assert len(out["design_masks"]) == 32
    assert len(out["paired"]) == 30
    assert len(out["contrast_documents"]) == 16
    assert {r["actual"] for r in out["contrast"]} == {1 / 64}
    assert all(
        r["actual_lo"] == r["actual_hi"] == r["estimate"] for r in out["contrast"]
    )
    assert len(out["summary"]) == 27
    assert len(out["document_nll"]) == sum(
        r["distinct"] * splits[r["split"]] for r in out["totals"]
    )
    for row in out["totals"]:
        assert row["gpu_forwards"] == row["gpu_masks"] * splits[row["split"]]
        assert row["distinct"] <= row["requested"]
        assert row["seconds"] == 2 * row["gpu_masks"]
    for row in out["summary"]:
        if row["method"] == "B":
            continue
        assert row["k_bits"] + row["v_bits"] == pytest.approx(8)
        assert row["ppl"] == pytest.approx(
            np.exp(loss(row["code"], row["split"]).mean())
        )
    mock.batches.pop()
    with pytest.raises(ValueError, match="cost ledger"):
        report.cost(mock, sel, defaultdict(list))
