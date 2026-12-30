# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks of query-local KV replacement against ordinary JKQ attention."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch


@pytest.fixture
def cf(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    tools = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
    monkeypatch.syspath_prepend(str(tools))
    return importlib.import_module("cfkv_attention")


@pytest.mark.parametrize("size", [128, 256])
def test_diagonal_av_splices_before_fp16_rounding(cf: ModuleType, size: int) -> None:
    rng = torch.Generator().manual_seed(52)
    # Dyadic inputs keep all products and unrounded sums exactly representable.
    p = torch.randint(2048, (2, 128, size), generator=rng).tril(size - 128) / 2048
    history = torch.randint(-31, 32, (2, size, 128), generator=rng) / 16
    own = torch.randint(-31, 32, (2, 128, 128), generator=rng) / 16
    expected = []
    for row in range(128):
        values = history.clone()
        values[:, size - 128 + row] = own[:, row]
        expected.append(p[:, row : row + 1] @ values)
    target = torch.cat(expected, 1).half().float()
    assert torch.equal(cf.diagonal_av(p, history, own), target)


def _attention(heads: int) -> Any:
    layer = importlib.import_module("allocation_offline_model").Attention
    grids = [
        [
            {"dtype": "INT", "bw": 16, "scale": [step], "offset": [zero]}
            for step, zero in ((1 / 1024, -32768), (1 / 512, -55000), (1 / 65536, 0))
        ]
        for _ in range(heads)
    ]
    return layer(0, [], [], grids, "cpu")


@pytest.mark.parametrize("heads", [16, 32])
@torch.inference_mode()
def test_cross_matches_individual_queries(cf: ModuleType, heads: int) -> None:
    # One independent intervention per KV head covers eight query positions in
    # a single call to the unchanged reference, for both GQA group sizes.
    reference = importlib.import_module("jkq_replay").attention
    base = _attention(heads)
    rng = torch.Generator().manual_seed(833)
    q = torch.randint(-2, 3, (heads, 1024, 128), generator=rng) / 8
    k, v, own_k, own_v = torch.randint(-4, 5, (4, 8, 1024, 128), generator=rng) / 8
    own_k[:, 0] = k[:, 0]
    own_v[:, 0] = v[:, 0]

    def merge(parts: list[torch.Tensor]) -> torch.Tensor:
        assert len(parts) == heads
        return torch.cat(parts, 0).squeeze(1)

    expected = merge(reference(base, q, k, v, None, 0))
    assert torch.equal(merge(cf.cross(base, q, k, v, k, v)), expected)
    actual = merge(cf.cross(base, q, k, v, own_k, own_v))

    kv = torch.arange(8)
    row = torch.tensor([1, 127, 128, 255, 256, 511, 768, 1022])
    rk, rv = k.clone(), v.clone()
    rk[kv, row], rv[kv, row] = own_k[kv, row], own_v[kv, row]
    literal = merge(reference(base, q, rk, rv, None, 0))
    selected = (torch.arange(heads), row.repeat_interleave(heads // 8))
    assert torch.equal(actual[selected], literal[selected])
    assert torch.all((actual[selected] != expected[selected]).any(-1))

    # Replacing current KV must not propagate to later queries. Altering the
    # history, in contrast, must affect only subsequent queries.
    isolated = merge(cf.cross(base, q, k, v, rk, rv))
    expected[selected] = literal[selected]
    assert torch.equal(isolated, expected)
    changed = merge(cf.cross(base, q, rk, rv, own_k, own_v))
    rows = torch.arange(1024)[None, :] <= selected[1][:, None]
    assert torch.equal(changed[rows], actual[rows])
    assert (changed[~rows] != actual[~rows]).any()


@torch.inference_mode()
def test_first_key_and_observable_features(cf: ModuleType) -> None:
    base = _attention(16)
    q = torch.zeros(16, 1024, 128)
    q[:, :, 0] = torch.tensor([0.125, 0.25]).repeat(8)[:, None]
    k = torch.zeros(8, 1024, 128)
    first = torch.zeros(8, 1, 128)
    first[:, 0, 0] = torch.arange(-4, 4)
    cache = cf.Cache(k, torch.ones_like(k), first)
    assert torch.equal(cache.keys(True)[:, :1], first)
    assert torch.equal(cache.keys(True)[:, 1:], k[:, 1:])
    assert torch.equal(cache.keys(False), torch.zeros_like(k))
    k8 = cf.Cache(k, cache.value, None)
    assert torch.equal(k8.keys(True), k8.keys(False))
    with pytest.raises(ValueError, match="K4"):
        cf.observable(base, q, k8)

    rows = cf.observable(base, q, cache)
    assert set(rows) == {
        "score_error",
        "abs_score_error",
        "attention_mass",
        "mass_delta",
        "sensitivity",
    }
    assert all(x.shape == (1023, 16) for x in rows.values())
    # Unprotected keys are all zero. Under protection only the first logit
    # changes, so its probability is exp(delta) / (position + exp(delta)).
    pos = np.array([0, 1, 3, 127, 128, 255, 256, 511, 1022])
    delta = np.repeat(np.arange(-4, 4), 2) * np.tile([0.125, 0.25], 8)
    expected = np.broadcast_to(delta, (len(pos), 16))

    def mass(score: np.ndarray) -> np.ndarray:
        p = np.exp(score) / (pos[:, None] + np.exp(score))
        grid = np.minimum(np.rint(65536 * p), 65535) / 65536
        return grid.astype(np.float16).astype(np.float32)

    a = mass(np.zeros_like(expected))
    np.testing.assert_array_equal(rows["score_error"][pos], expected)
    np.testing.assert_array_equal(rows["abs_score_error"][pos], abs(expected))
    np.testing.assert_array_equal(rows["attention_mass"][pos], a)
    np.testing.assert_array_equal(rows["mass_delta"][pos], mass(expected) - a)
    np.testing.assert_array_equal(rows["sensitivity"][pos], a * (1 - a))

    # Cut inside a 128-query block, changing both masked keys and future Q.
    pivot = 193
    q[:, pivot:, 0] *= -1
    k[:, pivot:, 0] = 10
    future = cf.observable(base, q, cache)
    for name in rows:
        np.testing.assert_array_equal(rows[name][:pivot], future[name][:pivot])
    assert not np.array_equal(rows["mass_delta"][pivot:], future["mass_delta"][pivot:])
    data = cf.aggregate([rows, future])
    np.testing.assert_array_equal(data["position"][1], np.arange(1023))
    np.testing.assert_array_equal(data["head_variance"][0, pos], expected.var(-1))
    for name in rows:
        raw = np.stack([rows[name], future[name]])
        for op in ("mean", "std", "max"):
            np.testing.assert_array_equal(data[f"{name}_{op}"], getattr(raw, op)(-1))
