# SPDX-License-Identifier: BSD-3-Clause
"""DCKV model-free checks for held-out prediction errors and paired estimates."""

from __future__ import annotations

import importlib
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


def test_dckv_paired(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    module = importlib.import_module("dckv_report")
    vals = {m: np.arange(8) / 32 + 2 for m in module.METHODS}
    vals["I"] = vals["A"] - 0.125
    vals["B43"] = vals["A"] + 0.125
    out = defaultdict(list)
    module.paired("q", "new", vals, out)
    rows = {(x["method"], x["reference"]): x for x in out["paired"]}
    assert len(rows) == 21
    direct = rows["I", "A"]
    assert direct["wins"] == 8 and direct["ties"] == 0
    assert direct["nll_delta_lo"] == direct["nll_delta_hi"] == -0.125
    assert direct["ppl_improvement_pct"] == pytest.approx(100 * (1 - math.exp(-0.125)))
    assert rows["B", "A"]["ppl_improvement_pct"] == pytest.approx(
        100 * (1 - math.exp(0.125)) / 3
    )
    assert rows["H", "A"]["ties"] == 8


def test_anchor_errors_exclude_fit_and_loo_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    s = importlib.import_module("dckv_search")
    validation = importlib.import_module("dckv_validation")
    mid = "qwen3_1_7b"
    cal = {
        c: (2.0 if c == 0 else 2 - 1 / 4096 if c == 1 else 2.0 + c / 1024)
        for c in s.plan(mid)["measure"]
    }
    obs = {}

    def request(split: str, codes: list[int], owner: str) -> dict:
        if split == "calibration":
            return cal
        for c in codes:
            x = np.full(8, 2.5)
            if c == 0:
                x[:] = 2.0
            if c == 12:
                x[:] = 1.9375
                x[0] = 3.0
            if c == 16:
                x[:] = 2.0625
                x[0] = 1.0
            obs[c] = x
        return {c: float(obs[c].mean()) for c in codes}

    fit = s.search(mid, request)
    assert fit["winner"]["H"] == 16 and fit["extra"] == 17
    # Omitting the first document shifts the best anchor from 16 to 12.
    # Its Late probe would be 13, which no method measured.
    assert 13 not in obs
    out = defaultdict(list)
    validation.diagnose(mid, fit, cal, obs, set(), out)
    assert len(out["loo"]) == 24
    loo = next(r for r in out["loo"] if r["method"] == "I" and r["omit"] == 0)
    assert loo["adaptive_winner"] is None and loo["adaptive_match"] is None
    assert loo["extra"] == 13 and loo["fixed_winner"] == 12
    eligible = [r["code"] for r in out["recalibration_pairs"]]
    assert 17 in eligible and not set(eligible) & set(fit["anchors"])
    assert len({r["codes"] for r in out["recalibration"]}) == 1
    assert len(out["anchors"]) == 32 and sum(r["selected"] for r in out["anchors"]) == 5
