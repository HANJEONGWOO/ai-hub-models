# SPDX-License-Identifier: BSD-3-Clause
"""Protocol, data isolation and budget invariants for depth-conditioned calibration."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def d(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("dckv_search")


@pytest.mark.parametrize(
    ("mid", "order"),
    [("qwen3_1_7b", [7, 6, 5, 4, 3, 2, 1, 8]), ("qwen3_4b", [8, 7, 6, 1, 2, 5, 3, 4])],
)
def test_assignment(d: ModuleType, mid: str, order: list[int]) -> None:
    e, l = d.split(mid)
    assert [i + 1 for i in e + l] == order
    p = d.plan(mid)
    assert len(p["measure"]) == len(set(p["measure"])) == 35
    assert 0 in p["bases"]
    assert all(c & p["mask"] == c for c in p["bases"])

    def truth(c: int) -> float:
        return (
            1
            + ((c & p["mask"]) ** 2 % 31) / 512
            - sum((i + 1) / 256 for i in l if c & (1 << i))
        )

    data = {c: truth(c) for c in p["measure"]}
    fit = d.predict(mid, data)
    assert fit["predicted"] == [truth(c) for c in range(256)]
    assert fit["ranks"] == sorted(range(256), key=lambda c: (truth(c), c))
    assert len(fit["anchors"]) == len(set(fit["anchors"])) == 5
    vals = {a: truth(a) + a / 256 for a in fit["anchors"]}
    pred, extra = d.adjust(fit, vals)
    assert len(pred) == 40
    assert all(v == truth(c) + (c & p["mask"]) / 256 for c, v in pred.items())
    assert extra not in vals and extra in pred
    assert extra == min(pred.keys() - vals.keys(), key=lambda c: (pred[c], c))
    with pytest.raises(ValueError, match="35"):
        d.predict(mid, {**data, 255: 1.0})
    with pytest.raises(ValueError, match="representatives"):
        d.adjust(fit, {**vals, extra: 1.0})


@pytest.mark.parametrize("mid", ["qwen3_1_7b", "qwen3_4b"])
def test_blind_search_and_freeze(d: ModuleType, mid: str) -> None:
    calls = []

    def observe(split: str, codes: list[int], name: str) -> dict[int, float]:
        calls.append((split, codes, name))
        assert split in ("calibration", "validation")
        return dict.fromkeys(reversed(codes), 2.0)

    fit = d.search(mid, observe)
    assert [s[2] for s in calls] == ["depth", "anchor", "corrected", "flat"]
    assert [len(s[1]) for s in calls] == [35, 5, 1, 6]
    assert fit["anchors"] == fit["bases"][:5]
    assert fit["extra"] == min(
        c
        for c, v in enumerate(fit["validation"])
        if v is not None and c not in fit["anchors"]
    )
    assert fit["winner"] == {"G": 0, "H": 0, "I": 0}
    assert fit["flat"] == list(range(6))
    test_calls = []

    def scored(split: str, codes: list[int], name: str) -> dict:
        test_calls.append((split, codes))
        return {}

    d.evaluate({m: (2 if m == "I" else 0) for m in d.METHODS}, scored)
    assert test_calls == [(s, [0, 2]) for s in d.SPLITS]


def test_recalibrated_candidate_can_win(d: ModuleType) -> None:
    mid = "qwen3_1_7b"

    def observe(split: str, codes: list[int], name: str) -> dict:
        if split == "calibration":
            return {c: 2.0 - int(c == 1) * 0.125 + c / 1024 for c in codes}
        return {c: 2.0 - int(c == 4) * 0.25 - int(c == 5) * 0.5 for c in codes}

    fit = d.search(mid, observe)
    assert fit["winner"]["H"] == 4
    assert fit["extra"] == fit["winner"]["I"] == 5
    assert 5 not in fit["shortlist"]["H"]
