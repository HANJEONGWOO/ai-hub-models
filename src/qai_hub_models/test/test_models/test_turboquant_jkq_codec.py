# SPDX-License-Identifier: BSD-3-Clause
"""Controls for the offline, request-local K4 cache experiments."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import pytest
import torch

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def jkq(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("jkq_codec")


def test_shift_invariance() -> None:
    gen = torch.Generator().manual_seed(123)
    q = torch.randn(8, 4, 128, 128, generator=gen) / 128**0.5
    k = torch.randn(8, 1, 128, 128, generator=gen)
    shift = torch.randn(8, 1, 1, 128, generator=gen)
    mask = torch.full((128, 128), float("-inf")).triu(1)
    ref = torch.softmax(q @ k.mT + mask, -1)
    test = torch.softmax(q @ (k - shift).mT + mask, -1)
    torch.testing.assert_close(test, ref, rtol=0, atol=2e-6)


@torch.inference_mode()
def test_recorded_scales_and_causality(jkq: ModuleType) -> None:
    rng = torch.Generator().manual_seed(24)
    x = torch.randn(8, 32, 128, generator=rng)
    x[0] = 0
    x[1] *= 1000
    p = {
        "weights": torch.rand(8, 32, generator=rng) / 32,
        "mean": jkq.rotate(x).mean(1).half(),
        "kappa": torch.full((8,), 0.01),
    }
    baseline, old, scale = jkq.k4(x)
    assert torch.equal(baseline, jkq.codec(x, 4, 42))
    assert torch.equal(baseline, jkq.encode(x, "zero", p).key)
    for method in jkq.METHODS:
        output = jkq.encode(x, method, p)
        assert output.key.shape == x.shape and torch.isfinite(output.key).all()
        assert output.shift.dtype == torch.float16
        m = jkq.prefix_size(method)
        if method.startswith(("oracle", "pu8_")):
            assert torch.equal(output.key[:, m:], baseline[:, m:])
        elif output.prefix:
            assert output.prefix == m
            args, indices, _, _ = jkq.joint_inputs(x, method, p)
            assert torch.equal(args[1], scale[:, :m]) and torch.equal(
                indices, old[:, :m]
            )
            prefix = output.key[:, :m]
            lut = jkq.tables(4, "cpu")[0]
            possible = jkq.rounded(lut * scale[:, :m, None, None])
            assert (prefix[..., None] == possible).any(-1).all()
            perturbed = x.clone()
            perturbed[:, m:] *= 3
            other = jkq.encode(perturbed, method, p)
            assert torch.equal(output.shift, other.shift)
            assert torch.equal(prefix, other.key[:, :m])
            if method in ("fixed", "first"):
                assert torch.equal(prefix, baseline[:, :m])
            if method == "joint_only":
                assert not output.shift.any()
                assert torch.equal(prefix, jkq.encode(x, "jkq2", p).key[:, :2])
                assert torch.equal(output.key[:, 2:], baseline[:, 2:])
    with pytest.raises(ValueError, match="Unknown"):
        jkq.encode(x, "not_a_method", p)


@pytest.mark.parametrize("m", [2, 3])
@torch.inference_mode()
def test_real_scale_sweep_check(jkq: ModuleType, m: int) -> None:
    controls = importlib.import_module("jkq_controls")
    rng = torch.Generator().manual_seed(12)
    key = torch.randn(2, 6, 128, generator=rng)
    params = {
        "weights": torch.rand(2, 6, generator=rng) / 6,
        "kappa": torch.full((2,), 0.01),
    }
    result = controls.sweep_check({4: key}, {4: params}, m)
    assert result["coordinates"] == 256
    assert result["max_abs_cost"] == 0
    assert result["different_indices"] == result["different_shifts"] == 0
