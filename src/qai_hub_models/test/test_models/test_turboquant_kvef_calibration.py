# SPDX-License-Identifier: BSD-3-Clause
"""KVEF controls for calibrated buckets, grouped heads and the original Qwen graph."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def calibration(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("kvef_calibration")


def test_boundaries_and_histogram(calibration: ModuleType) -> None:
    edges = torch.tensor([0.25, 0.75])
    below = torch.nextafter(edges, torch.zeros_like(edges))
    assert calibration.bins(below).tolist() == [0, 1]
    assert calibration.bins(edges).tolist() == [1, 2]
    # Exact pairwise cosines -1, 0, 0.5, 1, plus an undefined zero vector.
    key = torch.tensor(
        [
            [1, 0, 0, 0],
            [-1, 0, 0, 0],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [1, 0, 0, 0],
            [1, 1, 1, 1],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=torch.float32,
    )
    buckets, hist = calibration.counts(key[None])
    assert buckets.tolist() == [[0, 0, 1, 2, 0]]
    assert hist.sum() == 5
    assert hist[0, [0, 20, 30, 39]].tolist() == [1, 2, 1, 1]


@pytest.mark.parametrize("groups", [2, 4])
def test_manual_gqa_weight_products(calibration: ModuleType, groups: int) -> None:
    # Head 0 uses low, medium, high, low. Head 1 reverses those pairs.
    first = torch.tensor([1.0, 0, 0, 0])
    second = torch.tensor([[0.0, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0], [-1, 0, 0, 0]])
    pairs = torch.stack((first.expand_as(second), second), 1)
    key = torch.stack((pairs, pairs.flip(0))).reshape(2, 8, 4)
    p = torch.rand(
        2 * groups, 8, 8, generator=torch.Generator().manual_seed(74)
    ).tril_()
    p = (p / p.sum(-1, keepdim=True)).half().float()
    result = calibration.statistics(p, key)
    num = torch.zeros(2, 3, dtype=torch.float64)
    den = torch.zeros_like(num)
    for h, buckets in enumerate(([0, 1, 2, 0], [0, 2, 1, 0])):
        for pair, bucket in enumerate(buckets):
            for q in range(h * groups, (h + 1) * groups):
                for t in range(8):
                    a, b = p[q, t, 2 * pair : 2 * pair + 2].tolist()
                    num[h, bucket] += a * b
                    den[h, bucket] += b**2
    assert torch.equal(result["num"], num)
    assert torch.equal(result["den"], den)
    assert result["count"].tolist() == [[2, 1, 1], [2, 1, 1]]
    with pytest.raises(ValueError, match="GQA"):
        calibration.statistics(p[:-1], key)


def test_sparse_fallback_and_zero_energy(calibration: ModuleType) -> None:
    num = np.tile([1.0, 6, 0], (8, 1))
    den = np.tile([4.0, 2, 0], (8, 1))
    count = np.full((8, 3), calibration.MIN_PAIRS, dtype=np.int64)
    count[0, 0] -= 1
    num[1] = den[1] = 0
    num[2, 1] = 1
    result = calibration.fit(dict(num=num, den=den, count=count), layer=2)
    assert result["fallback"][0].tolist() == [True, False, True]
    assert result["fallback"][1].all()
    assert result["fallback"][2].tolist() == [False, False, True]
    np.testing.assert_allclose(result["global"][:3], [1, 0, 2 / 6])
    np.testing.assert_allclose(
        result["gamma"][:3], [[1, 1, 1], [0, 0, 0], [0.25, 0.5, 2 / 6]]
    )
    assert result["gamma"].dtype == np.float32


def test_frozen_head_permutation_and_combined_documents(
    calibration: ModuleType,
) -> None:
    stats = dict(
        count=torch.tensor([128, 128, 256])[None].repeat(8, 1),
        histogram=torch.tensor([512] + [0] * 39)[None].repeat(8, 1),
        num=torch.arange(1, 25, dtype=torch.float64).reshape(8, 3),
        den=torch.full((8, 3), 25.0, dtype=torch.float64),
    )
    pooled = calibration.combine([stats] * 8)
    for key, value in stats.items():
        np.testing.assert_array_equal(pooled[key], value.numpy() * 8)
    first = calibration.fit(pooled, 4)
    same = calibration.fit(pooled, 4)
    other = calibration.fit(pooled, 5)
    order = first["permutation"]
    np.testing.assert_array_equal(first["shuffled"], same["shuffled"])
    assert (order != np.arange(3)).all()
    assert (order != other["permutation"]).any()
    np.testing.assert_array_equal(
        np.sort(first["gamma"], axis=1), np.sort(first["shuffled"], axis=1)
    )
    for head in range(8):
        np.testing.assert_array_equal(
            first["shuffled"][head], first["gamma"][head, order[head]]
        )
    with pytest.raises(ValueError, match="eight calibration"):
        calibration.combine([stats] * 7)
    stats["count"][1, 0] -= 1
    with pytest.raises(ValueError, match="Missing calibration pairs"):
        calibration.combine([stats] * 8)


@pytest.mark.parametrize("heads", [16, 32])
@pytest.mark.parametrize(("kb", "vb"), [(4, 2), (4, 4), (8, 4)])
@torch.inference_mode()
def test_feedback_zero_matches_original_attention(
    monkeypatch: pytest.MonkeyPatch, heads: int, kb: int, vb: int
) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    offline = importlib.import_module("allocation_offline_model")
    replay = importlib.import_module("kvef_replay")
    names = [f"q{h}" for h in range(heads)]
    grids = [
        [
            {
                "bw": 16,
                "dtype": "INT",
                "offset": [offset],
                "scale": [scale * (1 + h / 1000)],
            }
            for scale, offset in [(0.0005, -32768), (0.002, -55000), (1 / 65535, 0)]
        ]
        for h in range(heads)
    ]
    att = offline.Attention(3, [*names, "k", "v"], names, grids, "cpu")
    rng = torch.Generator().manual_seed(63)
    query = torch.randn(heads, 1, 1024, 128, generator=rng) / 128**0.5
    k = torch.randn(8, 1, 1024, 128, generator=rng)
    v = torch.randn(8, 1, 1024, 128, generator=rng)
    inputs = [*query.split(1), k, v]
    k8 = {3} if kb == 8 else set()
    v4 = {3} if vb == 4 else set()
    expected = torch.cat(att(inputs, k8, v4))
    tap = replay.Feedback(att, [kb, vb])
    assert torch.equal(torch.cat(tap(inputs, k8, v4)), expected)
    assert len(tap.records) == 1
    assert tap.records[0]["count"].sum(1).tolist() == [512] * 8
    tap.method = "zero"
    assert torch.equal(torch.cat(tap(inputs, k8, v4)), expected)
    assert len(tap.records) == 1
    with pytest.raises(ValueError, match="allocation"):
        tap(inputs, k8.symmetric_difference({3}), v4)
