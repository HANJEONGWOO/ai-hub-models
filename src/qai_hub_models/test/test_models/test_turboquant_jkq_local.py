# SPDX-License-Identifier: BSD-3-Clause
"""CPU controls for the JKQ FP16-KV trajectory and its per-head diagnostics."""

import importlib
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def local(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("jkq_local")


def _macro(graph: str, heads: int) -> Any:
    grids = [
        [
            {"bw": 16, "dtype": "INT", "scale": [s * (1 + h / 1000)], "offset": [o]}
            for s, o in (
                (0.0005, -32768),
                (0.0001, -32768),
                (0.002, -55000),
                (1 / 65535, 0),
            )
        ]
        for h in range(heads)
    ]
    labels = [f"av{i}" for i in range(heads)]
    inputs = [f"q{i}" for i in range(heads)] + ["k", "v"]
    args = (1, inputs, labels)
    divisor = float(np.float32(128**0.5))
    if graph == "llama":
        llama = importlib.import_module("llama_kv_attention")
        return llama.LlamaAttention(
            *args, grids, "cpu", divisor=divisor, mask_min=-50.0, graph=Path(".")
        )
    if graph == "scaled":
        scaled = importlib.import_module("scaling_kv_attention")
        base = scaled.ScaledAttention(*args, [g[1:] for g in grids], "cpu")
        base.divisor, base.heads, base.kv_heads = divisor, heads, 8
        base.check_control = False
    else:
        small = importlib.import_module("relative_kv_attention")
        base = small.FourStateAttention(*args, [g[1:] for g in grids], "cpu")
    base.calls = 0
    return base


def test_relative_key_errors_and_masked_kl(local: ModuleType) -> None:
    rng = torch.Generator().manual_seed(31)
    target = torch.randn(8, 5, 3, generator=rng)
    candidate = target + torch.randn(8, 5, 3, generator=rng) + 7
    actual = local._key_errors(candidate, target)
    i, j = torch.triu_indices(5, 5, 1)
    diff = (candidate[:, i] - candidate[:, j]) - (target[:, i] - target[:, j])
    torch.testing.assert_close(actual["difference_mse"], diff.square().mean((1, 2)))
    torch.testing.assert_close(
        actual["residual_mse"], (candidate - target).var(1, unbiased=False).mean(-1)
    )
    assert (actual["key_mse"] > actual["residual_mse"]).all()

    # Irrelevant future weights and different row sums cannot affect causal KL.
    p = local._normalize(torch.tensor([[0.2, 0.8], [0.1, 0.1]]).repeat(16, 1, 1))
    q = local._normalize(torch.tensor([[0.1, 0.1], [0.3, 0.1]]).repeat(16, 1, 1))
    assert not p[:, 0, 1].any()
    kl = local._kl(p, p.clamp_min(local.EPS).log(), q)
    torch.testing.assert_close(kl, torch.full((8,), np.log(4 / 3) / 4))
    missing = local._normalize(torch.zeros_like(p))
    assert torch.isfinite(local._kl(p, p.clamp_min(local.EPS).log(), missing)).all()


@torch.inference_mode()
def test_calibration_and_unchanged_k8(local: ModuleType) -> None:
    base = _macro("small", 16)
    layer = local.Local(base, [4, 2], True)
    rng = torch.Generator().manual_seed(35)
    q = torch.zeros(16, 1, 1024, 128)
    v = torch.randn(8, 1, 1024, 128, generator=rng).half()
    errors, energies, means = [], [], []
    with pytest.raises(ValueError, match="eight JKQ"):
        layer.finish()
    for doc in range(8):
        k = (torch.randn(8, 1024, 128, generator=rng) * (doc + 1)).half()
        inputs = [*q.split(1), k.transpose(1, 2).unsqueeze(1), v]
        layer(inputs, set())
        key = local.rounded(k.float() @ local.rotation(42, "cpu").T)
        errors.append((key - local.codec(k, 4, 42)).square().sum((1, 2)))
        energies.append(key.square().sum((1, 2)))
        means.append(key.mean(1))
    params = layer.finish()
    assert layer.calls == 8
    assert not layer.metrics
    # With Q=0 the valid attention is uniform on each causal row.
    a = 1 / torch.arange(1, 1025)
    weights = (a * (1 - a)).flip(0).cumsum(0).flip(0) / 1024
    torch.testing.assert_close(params["weights"], weights.expand(8, -1))
    torch.testing.assert_close(params["kappa"], sum(errors) / sum(energies))
    assert torch.equal(params["mean"], torch.stack(means).mean(0).half())

    k8 = local.Local(base, [8, 4], True)
    with pytest.raises(ValueError, match="Placement changed"):
        k8(inputs, set(), {1})
    k8.mode = "test"
    out = torch.cat(k8(inputs, {1}, {1})).squeeze(1)
    ref = base.reference_av(
        q.squeeze(1),
        k.float().repeat_interleave(2, 0),
        v.squeeze(1).float().repeat_interleave(2, 0),
    )
    assert torch.equal(out, ref)
    assert k8.finish() == {}
    assert not k8.metrics


@torch.inference_mode()
def test_clipping_and_prefix_are_causal(local: ModuleType) -> None:
    layer = local.Local(_macro("small", 16), [4, 2], True)
    q = torch.ones(16, 1024, 128)
    k = torch.zeros(8, 1024, 128)
    v = torch.ones_like(q)
    v[:, ::2] = -1
    plain = layer._candidate(q, k, v, None)
    # Force opposite saturations on alternating keys, including future keys.
    k[:, ::2] = -1
    k[:, 1::2] = 1
    trial = layer._candidate(q, k, v, None, 4, plain.first_rows(4))
    for x, y in zip(plain, trial, strict=True):
        assert torch.equal(x[:, :4], y[:, :4])
        assert not torch.equal(x[:, 4:], y[:, 4:])
    assert torch.equal(trial.clipped[:, 4:], torch.arange(5, 1025).expand(16, -1))


@pytest.mark.parametrize(
    ("graph", "heads"), [("small", 16), ("scaled", 32), ("llama", 24)]
)
@torch.inference_mode()
def test_same_input_metrics(
    local: ModuleType, graph: str, heads: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Limit repeated full-context CPU replays to a representative joint variant.
    monkeypatch.setattr(local, "METHODS", ("baseline", "jkq2"))
    base = _macro(graph, heads)
    layer = local.Local(base, [4, 4], graph != "llama")
    rng = torch.Generator().manual_seed(42)
    q = torch.randn(heads, 1, 1024, 128, generator=rng)
    if graph == "small":
        q /= 128**0.5
    k = torch.randn(8, 1, 128, 1024, generator=rng).half()
    v = torch.randn(8, 1, 1024, 128, generator=rng).half()
    inputs = [*q.split(1), k, v]
    expected = torch.cat(base(inputs, set(), {1}))
    assert torch.equal(torch.cat(layer(inputs, set(), {1})), expected)
    layer.params = dict(weights=torch.ones(8, 1024), kappa=torch.full((8,), 0.01))
    layer.mode = "test"
    assert torch.equal(torch.cat(layer(inputs, set(), {1})), expected)
    (metrics,) = layer.metrics
    assert set(metrics) == {"baseline", "jkq2", "rotated", "shift_only"}
    for row in metrics.values():
        assert all(t.shape == (8,) and torch.isfinite(t).all() for t in row.values())
        assert (row["mass2"] <= row["mass4"]).all()
        assert (row["mass4"] <= row["mass8"]).all()
        assert (row["clip_rate"] > 0).all()
    assert not metrics["rotated"]["key_mse"].any()
    assert (metrics["shift_only"]["shift_sse"] > 0).all()
    assert torch.equal(metrics["jkq2"]["shift_rms"], metrics["shift_only"]["shift_rms"])
    options = importlib.import_module("select_mixed_layers").OPTIONS
    energy, sse = base.statistics[[0, 1 + options.index((4, 4))]]
    baseline = metrics["baseline"]
    torch.testing.assert_close(baseline["sse"].sum(), sse.float(), rtol=1e-6, atol=0)
    torch.testing.assert_close(
        baseline["energy"].sum(), energy.float(), rtol=1e-6, atol=0
    )
