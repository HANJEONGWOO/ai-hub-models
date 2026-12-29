# SPDX-License-Identifier: BSD-3-Clause
"""Check the output boundary, score pooling and fixed-budget DP without model weights."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


def sample(monkeypatch: pytest.MonkeyPatch) -> tuple:
    monkeypatch.syspath_prepend(str(TOOLS))
    ops = importlib.import_module("projection_path")
    p = ops.Part.__new__(ops.Part)
    w = "model.model.layers.0.self_attn.o_proj_conv.weight"
    p.nodes = [
        ("Cast", ["head0"], ["a"], {"to": 1}),
        ("Cast", ["head1"], ["b"], {"to": 1}),
        ("Concat", ["a", "b"], ["whole"], {"axis": 3}),
        ("Transpose", ["whole"], ["features"], {"perm": [0, 3, 1, 2]}),
        ("Conv", ["features", w], ["projected"], {}),
        ("Transpose", ["projected"], ["to_hidden"], {"perm": [0, 3, 2, 1]}),
        (
            "Squeeze",
            ["to_hidden", "axis"],
            ["pre_add"],
            {"constant_inputs": [np.array([2])]},
        ),
        ("Add", ["pre_add", "residual"], ["after"], {}),
    ]
    p.device = "cpu"
    p.constants = {w: torch.zeros((2, 256, 1, 1)), "axis": torch.tensor([2])}
    p.constants[w][0, 0] = 1
    p.constants[w][0, 128] = -1
    p.constants[w][1, 128] = 1
    p.grids = {n[2][0]: torch.nn.Identity() for n in p.nodes}
    p.grids["pre_add"] = torch.round
    p.streamed_weights = {w}
    macro = SimpleNamespace(layer=0, outputs=["head0", "head1"])
    return ops, p, macro, w


def test_real_projection_order_and_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    ops, p, macro, w = sample(monkeypatch)
    path = ops.Projection(p, macro)
    heads = [torch.full((1, 1, 3, 128), v) for v in (1.1, 0.8)]
    # The signs cancel across heads before applying the pre-residual A16 boundary.
    expected = torch.tensor([[[0.0, 1.0]]]).expand(1, 3, 2)
    assert torch.equal(path.project(heads), expected)
    assert path.out == "pre_add" and path.sub.constants == {}
    # Use the resident version of the tensor after replacing it in the owner.
    p.constants[w] = torch.zeros_like(p.constants[w])
    p.streamed_weights.clear()
    assert not path.project(heads).count_nonzero()


def test_reject_wrong_head_order_and_partial_encodings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ops, p, macro, _ = sample(monkeypatch)
    macro.outputs.reverse()
    with pytest.raises(ValueError, match="Query head order"):
        ops.Projection(p, macro)
    macro.outputs.reverse()
    del p.grids["projected"]
    with pytest.raises(ValueError, match="Missing A16"):
        ops.Projection(p, macro)


def test_pooled_scores_and_feasible_plans(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    mod = importlib.import_module("projection_plans")
    data = np.ones((8, 28, 4))
    data[0, :, 0] = 100
    actual = mod.relative_error(data)
    np.testing.assert_allclose(actual, 8 / (107 + 1e-12), atol=0, rtol=1e-15)
    count = 0
    for n in (28, 36, 36, 28, 32):
        plans = mod.assign(np.random.default_rng(n).random((n, 3)))
        assert plans["h00"]["bits"] == [[4, 4]] * n
        for i, p in enumerate(plans.values()):
            assert [p["bits"].count(list(pair)) for pair in mod.STATES] == [
                2 * i,
                n - 3 * i,
                i,
            ]
            assert p["cache_bytes"] == n * 8 * 132 * 1024
        count += len(plans)
    assert count == 57
    data[0, 1, 3] = float("nan")
    with pytest.raises(ValueError, match="statistics"):
        mod.relative_error(data)
