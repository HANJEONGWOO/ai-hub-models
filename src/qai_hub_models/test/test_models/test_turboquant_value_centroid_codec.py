# SPDX-License-Identifier: BSD-3-Clause
"""Offline decoder controls for the fixed Qwen3-1.7B KV allocation."""

import importlib
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture
def replay(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[4] / "scripts/llm/turboquant")
    )
    return importlib.import_module("value_centroid_codec")


@pytest.mark.parametrize("bits", [2, 4])
def test_frozen_scale_and_indices(replay: ModuleType, bits: int) -> None:
    rng = torch.Generator().manual_seed(20261228)
    v = torch.randn((8, 17, 128), generator=rng)
    v[:, :3] = 0
    v[:, 1, 0] = 256
    v[:, 2, 1] = -257
    index, scale = replay.encode(v, bits)
    assert index.min() == 0 and index.max() == 2**bits - 1
    assert torch.equal(scale, scale.half().float())
    assert torch.count_nonzero(scale[:, 0]) == 0
    baseline = replay.tables(bits, "cpu")[0]
    expected = replay.codec(v, bits, 542)
    assert torch.equal(replay.decode(index, scale, baseline), expected)
    # Changing a decoder scale by exactly two would have no effect if it
    # accidentally entered the norm correction. Only the specified heads move.
    changed = baseline.repeat(8, 1)
    changed[[0, 3, 7]] *= 2
    expected[[0, 3, 7]] *= 2
    decoded = replay.decode(index, scale, changed.half())
    assert torch.equal(decoded, expected)
    assert torch.equal(replay.decode(index, scale, changed), expected)
    with pytest.raises(ValueError, match="shape"):
        replay.decode(index, scale, changed[:7])


def attention(replay: ModuleType, layer: int) -> object:
    inputs = [
        f"tq_attn_{layer}_head{kv}_q{group}_rotated"
        for kv in range(8)
        for group in range(2)
    ]
    grids = [
        [
            {"bw": 16, "dtype": "INT", "scale": [s * (1 + h / 100)], "offset": [o]}
            for s, o in ((0.0005, -32768), (0.002, -55000), (1 / 65535, 0))
        ]
        for h in range(16)
    ]
    return replay.Attention(
        layer, [*inputs, "k", "v"], [f"av{h}" for h in range(16)], grids, "cpu"
    )


@pytest.mark.parametrize(("kb", "vb"), [(4, 2), (4, 4), (8, 4)])
@torch.inference_mode()
def test_unchanged_controls_and_gqa(replay: ModuleType, kb: int, vb: int) -> None:
    rng = torch.Generator().manual_seed(20261228)
    q = torch.randn(16, 1, 1024, 128, generator=rng) / 10
    k, v = torch.randn(2, 8, 1, 1024, 128, generator=rng)
    inputs = [*q.split(1), k, v]
    layer = 4
    mask = {layer} if kb == 8 else set()
    v4_mask = {layer} if vb == 4 else set()
    reference = attention(replay, layer)
    macro = replay.ValueAttention(reference)
    macro.configure(replay.tables(6 - vb, "cpu")[0])
    with pytest.raises(ValueError, match="LUT required"):
        macro(inputs, mask, v4_mask)
    lut = replay.tables(vb, "cpu")[0]
    macro.configure(lut)
    original = torch.cat(reference(inputs, mask, v4_mask))
    assert torch.equal(torch.cat(macro(inputs, mask, v4_mask)), original)
    tuned = lut.repeat(8, 1)
    tuned[5] *= 1.125
    macro.configure(tuned)
    result = torch.cat(macro(inputs, mask, v4_mask))
    affected = (result != original).flatten(1).any(1)
    assert affected.nonzero().flatten().tolist() == [10, 11]
    assert macro.calls == 2


def test_require_complete_graph(replay: ModuleType) -> None:
    blocks = {layer: attention(replay, layer) for layer in reversed(range(28))}
    model = SimpleNamespace(stream_parts=False, parts=[SimpleNamespace(macros=blocks)])
    blocks[23].inputs[0], blocks[23].inputs[1] = (
        blocks[23].inputs[1],
        blocks[23].inputs[0],
    )
    with pytest.raises(ValueError, match="mapping"):
        replay.wrap_model(model)
    assert all(type(m) is replay.Attention for m in blocks.values())
    blocks[23] = attention(replay, 23)
    macros = replay.wrap_model(model)
    assert all(m.layer == i and m is blocks[i] for i, m in enumerate(macros))
    with pytest.raises(ValueError, match="original"):
        replay.wrap_model(model)
