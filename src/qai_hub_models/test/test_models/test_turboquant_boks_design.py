# SPDX-License-Identifier: BSD-3-Clause
"""BOKS mask, alias, contrast and counterexample checks independent of CUDA."""

from __future__ import annotations

import importlib
import json
from itertools import combinations
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def boks(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("boks_design")


@pytest.mark.parametrize(
    ("mid", "cache_bytes", "complement"),
    [
        ("qwen3_1_7b", 30277632, "HHMMLLLLHHLHHHMMMMLLLLLLLLLM"),
        (
            "qwen3_4b",
            38928384,
            "HHHLHHMLMMMLHHMMMMLLLLLLLLMLLHLLLLHL",
        ),
    ],
)
def test_frozen_plans(
    boks: ModuleType, mid: str, cache_bytes: int, complement: str
) -> None:
    folder = TOOLS / "experiments/requantization_calibration_gpu" / mid
    bits = json.loads((folder / "identity.json").read_bytes())["plan"]["bits"]
    states = {(8, 4): "H", (4, 4): "M", (4, 2): "L"}
    baseline = "".join(states[tuple(pair)] for pair in bits)
    plans = boks.plans(mid, baseline)
    assert plans[0] == baseline
    assert plans[255] == complement
    assert len(set(plans.values())) == 256
    for code, mask in plans.items():
        assert boks.kv_bytes(mask) == cache_bytes
        assert mask.count("L") == 2 * mask.count("H")
        for i, (layers, base, changed) in enumerate(boks.GROUPS[mid]):
            assert "".join(mask[j] for j in layers) == (
                changed if code & (1 << i) else base
            )
    with pytest.raises(ValueError, match="starting counts"):
        boks.plans(mid, baseline[:-1])
    # Same counts but wrong original assignment for G1.
    with pytest.raises(ValueError, match="disagree"):
        boks.plans(mid, plans[1])


def test_design_geometry(boks: ModuleType) -> None:
    a, b = boks.designs()
    for design in (a, b):
        assert design.shape == (16, 8)
        np.testing.assert_array_equal(design[:8], -design[8:])
        np.testing.assert_array_equal(design.T @ design, 16 * np.eye(8))
    expected = np.array(
        [[(-1) ** ((i & j).bit_count()) for j in range(8)] for i in range(8)]
    )
    np.testing.assert_array_equal(a[:8], expected)
    np.testing.assert_array_equal(
        b[:8], expected[:, [0, 1, 2, 4, 3, 6, 7, 5]] * [-1, 1, 1, 1, 1, 1, 1, 1]
    )
    assert boks.keys() == [
        255,
        85,
        51,
        153,
        15,
        165,
        195,
        105,
        0,
        170,
        204,
        102,
        240,
        90,
        60,
        150,
        254,
        44,
        138,
        88,
        22,
        196,
        98,
        176,
        1,
        211,
        117,
        167,
        233,
        59,
        157,
        79,
    ]
    d = boks.audit()
    assert d["pair_rank"] == 14 and d["full_rank"] == 23
    assert d["unique_signatures"] == 28
    x = np.vstack([a, b])
    z = np.column_stack([x[:, i] * x[:, j] for i, j in combinations(range(8), 2)])
    np.testing.assert_array_equal(x.T @ z, np.zeros((8, 28)))
    # Half-correlation aliases persist among the 28 distinct signatures.
    np.testing.assert_array_equal(np.count_nonzero(z.T @ z, axis=0), np.full(28, 7))


def _sign(code: int, i: int) -> int:
    return 1 if code & (1 << i) else -1


@pytest.mark.parametrize(("i", "j"), list(combinations(range(8), 2)))
def test_exact_single_interaction(boks: ModuleType, i: int, j: int) -> None:
    # Dyadic inputs keep exact zeroes and make the expected signs unambiguous.
    beta = (-1) ** i / 8
    unary = [(-1) ** k * 2.0 ** (-8 - k) for k in range(8)]
    loss = {
        c: 3
        + sum(unary[k] * _sign(c, k) for k in range(8))
        + beta * _sign(c, i) * _sign(c, j)
        for c in range(256)
    }
    codes = boks.keys()
    result = boks.infer({c: loss[c] for c in codes})
    assert result == boks.infer(loss)
    assert result == json.loads(json.dumps(result))
    assert [r["delta"] for r in result["main_effects"]] == [2 * v for v in unary]
    assert result["main"] == 170
    assert result["pair"] == [i, j] and not result["fallback"]
    assert [r["b"] for r in result["interactions"] if r["b"]] == [beta]
    (chosen,) = [r for r in result["interactions"] if r["selected"]]
    assert chosen["estimate"] == 4 * beta
    square = result["square"]
    assert len(set(square)) == 4 and result["main"] in square
    for c, (si, sj) in zip(square, [(-1, -1), (-1, 1), (1, -1), (1, 1)], strict=True):
        assert _sign(c, i) == si and _sign(c, j) == sj
        assert ((result["main"] ^ c) & ~((1 << i) | (1 << j))) == 0
    direct = boks.contrast(loss, square)
    assert direct["actual"] == chosen["estimate"]
    assert direct["flip_i"] and direct["flip_j"]
    assert direct["di1"] - direct["di0"] == direct["actual"]
    assert direct["dj1"] - direct["dj0"] == direct["actual"]


def test_alias_and_fallback(boks: ModuleType) -> None:
    codes = boks.keys()
    # Terms 01 and 23 share a signature in A only. In A the stronger term
    # reverses the apparent sign of the weaker one, which must be discarded.
    loss = {
        c: 3 + _sign(c, 0) * _sign(c, 1) / 16 - _sign(c, 2) * _sign(c, 3) / 8
        for c in codes
    }
    fit = boks.infer(loss)
    row = fit["interactions"][0]
    assert row["b_a"] == -1 / 16 and row["b_b"] == 1 / 16
    assert row["b"] == 0 and not row["agree"]
    assert fit["pair"] == [2, 3]
    # A linear response makes all pair contrasts zero.
    flat = dict.fromkeys(codes, 3.1)
    zero = boks.infer(flat)
    assert zero["main"] == 0 and zero["fallback"] and zero["pair"] == [0, 1]
    unary = (2, -3, 4, -1, -2, 0, 2, 3)
    pure = boks.infer(
        {c: 3 + sum(x * _sign(c, i) / 16 for i, x in enumerate(unary)) for c in codes}
    )
    assert pure["main"] == 26 and pure["fallback"] and pure["pair"] == [3, 5]
    zero_contrast = boks.contrast({0: 3.0, 1: 3.0, 2: 3.0, 3: 4.0}, [0, 2, 1, 3])
    assert not zero_contrast["flip_i"] and not zero_contrast["flip_j"]
    with pytest.raises(ValueError, match="Missing"):
        boks.infer({0: 3.0})
    with pytest.raises(ValueError, match="non-finite"):
        boks.infer({**flat, 1: np.nan})


def test_main_sign_conflicts_and_equal_pair_ties(boks: ModuleType) -> None:
    codes = boks.keys()
    # G1 has opposite contrasts. G2 agrees but the weaker estimate comes from B.
    loss = {}
    for row, c in enumerate(codes):
        d1, d2 = (1, -3) if row < 16 else (-1, -1)
        loss[c] = 3 + (d1 * _sign(c, 0) + d2 * _sign(c, 1)) / 16
    fit = boks.infer(loss)
    g1, g2 = fit["main_effects"][:2]
    assert not g1["agree"] and g1["delta"] == 0
    assert g2["agree"] and g2["delta"] == -1 / 8 and fit["main"] == 2
    # Two pairs with distinct signatures in each design may coexist.
    tied = {
        c: 3 + (_sign(c, 0) * _sign(c, 2) + _sign(c, 0) * _sign(c, 1)) / 16
        for c in codes
    }
    first = boks.infer(tied)
    assert not first["fallback"]
    assert first["pair"] == [0, 1]
    assert first["square"] == [0, 2, 1, 3]
