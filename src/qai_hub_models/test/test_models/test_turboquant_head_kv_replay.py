# SPDX-License-Identifier: BSD-3-Clause
"""CPU parity checks for Qwen3 per-head precision in the offline NLL graph."""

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
    return importlib.import_module("head_kv_replay")


def attention(replay: ModuleType, heads: int, layer: int) -> object:
    inputs = [
        f"tq_attn_{layer}_head{kv}_q{g}_rotated"
        for kv in range(8)
        for g in range(heads // 8)
    ]
    grids = [
        [
            {
                "bw": 16,
                "dtype": "INT",
                "scale": [s * (1 + h / 100)],
                "offset": [o],
            }
            for s, o in ((0.0005, -32768), (0.002, -55000), (1 / 65535, 0))
        ]
        for h in range(heads)
    ]
    return replay.Attention(
        layer, [*inputs, "k", "v"], [f"av{h}" for h in range(heads)], grids, "cpu"
    )


def model_fixture(replay: ModuleType, heads: int) -> SimpleNamespace:
    return SimpleNamespace(
        stream_parts=False,
        parts=[
            SimpleNamespace(macros={}),
            SimpleNamespace(macros={i: attention(replay, heads, i) for i in (0, 1)}),
            SimpleNamespace(macros={i: attention(replay, heads, i) for i in (2, 3)}),
        ],
    )


@pytest.mark.parametrize("heads", [16, 32])
@torch.inference_mode()
def test_qwen_head_and_layer_precision_match(replay: ModuleType, heads: int) -> None:
    rng = torch.Generator().manual_seed(20261224)
    x = torch.randn(heads, 1, 1024, 128, generator=rng) / 10
    k, v = torch.randn(2, 8, 1, 1024, 128, generator=rng)
    inputs = [*x.split(1), k, v]
    model = model_fixture(replay, heads)
    original = model.parts[1].macros[0]
    macros = replay.wrap_model(model)
    assert macros[0] is model.parts[1].macros[0]
    assert macros[3] is model.parts[2].macros[3]
    tiers = (replay.LOW, replay.MEDIUM, replay.HIGH)
    canonical = {
        pair: original(
            inputs, {0} if pair[0] == 8 else set(), {0} if pair[1] == 4 else set()
        )
        for pair in tiers
    }
    layer_plan = [[pair] * 8 for pair in (*tiers, replay.LOW)]
    replay.set_plan(macros, layer_plan)
    for macro, row in zip(macros, layer_plan, strict=True):
        result = macro(inputs, set(), set())
        assert torch.equal(torch.cat(result), torch.cat(canonical[row[0]]))
        assert macro.calls == 1

    order = [2, 0, 1, 0, 0, 2, 0, 1]
    mixed = [[list(tiers[i]) for i in order] for _ in macros]
    replay.set_plan(macros, mixed)
    mixed[0][0][0] = 4
    expected = [canonical[tiers[order[j // (heads // 8)]]][j] for j in range(heads)]
    result = macros[0](inputs, set())
    assert torch.equal(torch.cat(result), torch.cat(expected))
    assert macros[0].calls == 2
    assert macros[0].max_abs == 0


def test_qwen_head_plan_validation(replay: ModuleType) -> None:
    model = model_fixture(replay, 16)
    macros = replay.wrap_model(model)
    with pytest.raises(ValueError, match="empty layer masks"):
        macros[0]([], set())
    valid = [
        [pair] * 8 for pair in (replay.HIGH, replay.MEDIUM, replay.LOW, replay.LOW)
    ]
    replay.set_plan(macros, valid)
    with pytest.raises(ValueError, match="empty layer masks"):
        macros[0]([], {0})
    with pytest.raises(ValueError, match="layer count"):
        replay.set_plan(macros, valid[:3])
    with pytest.raises(ValueError, match="quotas"):
        replay.set_plan(macros, [*valid[:-1], valid[0]])
    for bad in ([(8, 2)] * 8, [(4.0, 2)] * 8, valid[-1][:7]):
        with pytest.raises(ValueError, match="layer 3"):
            replay.set_plan(macros, [*valid[:-1], bad])
    assert [list(macro.bits) for macro in macros] == valid
    with pytest.raises(ValueError, match="original"):
        replay.wrap_model(model)
    model = model_fixture(replay, 16)
    model.parts[-1].macros[3].inputs[0] = "wrong_head"
    with pytest.raises(ValueError, match="GQA mapping"):
        replay.wrap_model(model)
    assert type(model.parts[1].macros[0]) is replay.Attention
