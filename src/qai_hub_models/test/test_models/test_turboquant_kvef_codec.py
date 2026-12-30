# SPDX-License-Identifier: BSD-3-Clause
"""Checks for paired Value feedback, causal independence and cache ABI."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from qai_hub_models.models.templates.llm.turboquant.packing import pack_indices

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def kvef(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("kvef_codec")


@pytest.fixture
def sample() -> tuple[torch.Tensor, torch.Tensor, dict]:
    gen = torch.Generator().manual_seed(5007)
    v = torch.randn(8, 128, 128, generator=gen)
    k = torch.randn(8, 128, 128, generator=gen)
    k[:, 1::6] = k[:, ::6]
    k[:, 3::6] += 0.5 * k[:, 2::6]
    v[:, :2] = 0
    v[2, 126:] *= 500
    gamma = torch.rand(8, 3, generator=gen)
    return v, k, {"gamma": gamma, "global": gamma.mean(1), "shuffled": gamma.roll(1, 1)}


def test_bins_and_lut(kvef: ModuleType) -> None:
    boundaries = torch.tensor([0.25, 0.75])
    left = torch.nextafter(boundaries, torch.zeros_like(boundaries))
    right = torch.nextafter(boundaries, torch.ones_like(boundaries))
    assert kvef.bins(torch.stack([left, boundaries, right])).tolist() == [
        [0, 1],
        [1, 2],
        [1, 2],
    ]
    keys = (
        torch.tensor(
            [[[0, 0], [0, 0], [1, 0], [-1, 0], [3, 0], [3, 4], [2, 3], [2, 3]]]
        )
        .half()
        .expand(2, -1, -1)
    )
    cosine = kvef.cosines(keys)
    assert cosine.dtype == torch.float32
    torch.testing.assert_close(cosine, torch.tensor([[0, -1, 0.6, 1.0]]).expand(2, -1))
    gamma = torch.tensor([[0.1, 0.3, 0.9], [0.4, 0.8, 1.0]])
    params = {"gamma": gamma, "global": gamma.mean(1), "shuffled": gamma.flip(1)}
    for mode, expected in (
        ("all", gamma[:, [0, 0, 1, 2]]),
        ("negative", -gamma[:, [0, 0, 1, 2]]),
        ("shuffled", gamma[:, [2, 2, 1, 0]]),
        ("global", gamma.mean(1, keepdim=True).expand(-1, 4)),
        ("unit", torch.ones_like(cosine)),
        ("zero", torch.zeros_like(cosine)),
    ):
        assert torch.equal(kvef.coefficients(keys, mode, params), expected)


@pytest.mark.parametrize("bits", [2, 4])
def test_cache_and_zero(kvef: ModuleType, sample: tuple, bits: int) -> None:
    v, k, p = sample
    baseline = kvef.codec(v, bits, 542)
    raw = importlib.import_module("value_centroid_codec")
    index, scale = raw.encode(v, bits)
    data = pack_indices(index.numpy(), bits)
    for method in (*kvef.METHODS, "zero"):
        out = kvef.encode(v, bits, k, method, p)
        packed, stored = kvef.encode_packed(v, bits, k, method, p)
        assert packed.dtype == torch.uint8 and packed.shape == (8, 128, 16 * bits)
        assert stored.dtype == torch.float16 and stored.shape == (8, 128, 1)
        assert torch.equal(out, kvef.decode_packed(packed, stored, bits))
        assert torch.equal(out[:, ::2], baseline[:, ::2])
        np.testing.assert_array_equal(packed[:, ::2].numpy(), data[:, ::2])
        assert torch.equal(stored[:, ::2], scale[:, ::2].half())
        if method in ("baseline", "zero", f"v{6 - bits}"):
            assert torch.equal(out, baseline)
            np.testing.assert_array_equal(packed.numpy(), data)
            assert torch.equal(stored, scale.half())
    zeros = dict(p, gamma=torch.zeros_like(p["gamma"]))
    assert torch.equal(kvef.encode(v, bits, k, "all", zeros), baseline)


@pytest.mark.parametrize("bits", [2, 4])
def test_feedback_and_guard(kvef: ModuleType, sample: tuple, bits: int) -> None:
    v, k, p = sample
    independent = kvef.codec(v, bits, 542)
    inverse = kvef.rotation(542, "cpu")
    source = kvef.rounded(v)
    error = source[:, ::2] - kvef.rounded(independent[:, ::2] @ inverse)
    gamma = kvef.coefficients(k, "all", p)[..., None]
    for method, g in (
        ("unit", 1),
        ("negative", -gamma),
        ("all", gamma),
        (f"v{bits}", gamma),
    ):
        second = kvef.codec(source[:, 1::2] + g * error, bits, 542)
        encoded = kvef.encode(v, bits, k, method, p)
        assert torch.equal(encoded[:, 1::2], second)
    guarded = kvef.encode(v, bits, k, "guarded", p)

    def objective(decoded: torch.Tensor) -> torch.Tensor:
        residual = source[:, 1::2] - kvef.rounded(decoded[:, 1::2] @ inverse)
        return residual.square().sum(-1) + 2 * gamma[..., 0] * (error * residual).sum(
            -1
        )

    ref, trial = objective(independent), objective(encoded)
    assert (trial > ref).any() and (trial < ref).any()
    assert torch.equal(objective(guarded), torch.minimum(trial, ref))
    # A pair of all-zero Values has an identical cost for both candidates.
    assert torch.equal(guarded[:, 1], independent[:, 1])


@pytest.mark.parametrize("bits", [2, 4])
def test_isolated_pairs_and_request_reset(
    kvef: ModuleType, sample: tuple, bits: int
) -> None:
    v, k, p = sample
    changed_v, changed_k = v.clone(), k.clone()
    changed_v[:, 65] *= -1
    changed_k[:, 65] *= -1
    for method in ("all", "guarded", "shuffled"):
        ref = kvef.encode(v, bits, k, method, p)
        other = kvef.encode(changed_v, bits, changed_k, method, p)
        assert torch.equal(ref[:, :65], other[:, :65])
        assert torch.equal(ref[:, 66:], other[:, 66:])
        assert not torch.equal(ref[:, 65], other[:, 65])
        assert torch.equal(ref, kvef.encode(v, bits, k, method, p))


def test_reject_bad_inputs(kvef: ModuleType, sample: tuple) -> None:
    v, k, p = sample
    with pytest.raises(ValueError, match="even token count"):
        kvef.cosines(k[:, :127])
    with pytest.raises(ValueError, match="V2/V4"):
        kvef.encode(v, 3, k, "all", p)
    with pytest.raises(ValueError, match="Unknown"):
        kvef.encode(v, 2, k, "unknown", p)
    with pytest.raises(ValueError, match="packed"):
        kvef.decode_packed(v, k, 2)


@torch.inference_mode()
def test_packed_benchmark_audit(kvef: ModuleType, sample: tuple) -> None:
    cost = importlib.import_module("kvef_cost")
    v, k, p = sample
    v, k = v.repeat(1, 8, 1), k.repeat(1, 8, 1)
    samples = {0: (v, kvef.codec(k, 4, 42), 2), 1: (v, kvef.codec(k, 8, 42, True), 4)}
    payload, errors = cost._audit(samples, {0: p, 1: p})
    assert payload == 8 * 1024 * (32 + 2 + 64 + 2)
    assert errors == dict.fromkeys(kvef.METHODS, 0.0)
    with pytest.raises(ValueError, match="Missing"):
        cost.benchmark(samples, {0: p})
