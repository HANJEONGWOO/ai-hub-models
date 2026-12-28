# SPDX-License-Identifier: BSD-3-Clause
"""Check Llama full-model attention against the calibration implementation."""

import importlib
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("heads", [24, 32])
@torch.inference_mode()
def test_llama_radius_selected_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, heads: int
) -> None:
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[4] / "scripts/llm/turboquant")
    )
    replay = importlib.import_module("llama_radius_model")
    rng = torch.Generator().manual_seed(42)
    grids = [
        {"bw": 16, "dtype": "INT", "scale": [s], "offset": [o]}
        for s, o in ((0.005, -32768), (0.0005, -32768), (0.001, -55000), (1 / 65535, 0))
    ]
    base = replay.LlamaAttention(
        4,
        [str(i) for i in range(heads + 2)],
        [str(i) for i in range(heads)],
        [grids] * heads,
        "cpu",
        divisor=128**0.5,
        mask_min=-50.0,
        graph=tmp_path,
    )
    q, k, v = [torch.randn(n, 1024, 128, generator=rng) for n in (heads, 8, 8)]
    inputs = [*q.unsqueeze(1).split(1), k.transpose(1, 2).unsqueeze(1), v.unsqueeze(1)]
    expected = base.local_av(replay.rounded(q), k, v)
    selected = replay.SelectedAttention(base, check=False)
    for pair in ((8, 4), (4, 4), (4, 2), (8, 2)):
        k8 = {4} if pair[0] == 8 else {5}
        v4 = {4} if pair[1] == 4 else {5}
        actual = torch.cat(selected(inputs, k8, v4), 0).squeeze(1)
        assert selected.state == pair
        assert torch.equal(expected[pair], actual)
        if pair[1] == 2:
            # Empty V4 masks trigger the two-argument call in Part.__call__.
            static = torch.cat(selected(inputs, k8), 0).squeeze(1)
            assert selected.state == pair
            assert torch.equal(expected[pair], static)
    assert selected.calls == 6
