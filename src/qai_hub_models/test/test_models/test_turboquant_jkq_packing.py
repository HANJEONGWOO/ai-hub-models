# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for the offline packed K4 encoder benchmark."""

import importlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from qai_hub_models.models.templates.llm.turboquant.packing import pack_indices


@pytest.fixture
def packing(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    tools = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
    monkeypatch.syspath_prepend(str(tools))
    return importlib.import_module("jkq_packing")


@pytest.mark.parametrize("method", ["baseline", "jkq2", "jkq4", "jkq8"])
@torch.inference_mode()
def test_matches_cache_and_scoring_path(packing: ModuleType, method: str) -> None:
    codec = importlib.import_module("jkq_codec")
    rng = torch.Generator().manual_seed(976)
    key = torch.randn(4, 32, 128, generator=rng)
    key[0] = 0
    key[1] *= 1000
    weights = torch.rand(4, 32, generator=rng) / 32
    weights[2] = 0  # Nontrivial key with a zero shift.
    params = {"weights": weights, "kappa": torch.full((4,), 0.01)}
    packed = packing.encode_packed(key, method, params)
    assert packed.data.shape == (4, 32, 64)
    assert packed.data.dtype == torch.uint8
    assert packed.scales.shape == (4, 32, 1)
    assert packed.scales.dtype == torch.float16
    assert packed.data.is_contiguous() and packed.scales.is_contiguous()

    expected = codec.encode(key, method, params, diagnostics=False)
    assert torch.equal(packing.decode(packed), expected.key)
    _, indices, scales = codec.k4(key)
    if method == "baseline":
        assert packed.shift is None
    else:
        m = codec.prefix_size(method)
        assert packed.shift.dtype == torch.float16
        assert torch.equal(packed.shift, expected.shift)
        assert not packed.shift[2].any()
        assert packed.shift[3].any()
        assert torch.equal(packed.scales[:, :m, 0], scales[:, :m])
        args, _, _, rotated = codec.joint_inputs(key, method, params)
        prefix, _ = codec.solve(*args)
        indices[:, :m] = prefix
        # Obtain suffix indices from the original codec including its zero
        # shift fallback, then pack the expected result using the CPU ABI.
        tail = rotated[:, m:] - expected.shift.float()[:, None]
        _, after, new_scales = codec.k4(tail, rotated=True)
        for h in range(key.shape[0]):
            if expected.shift[h].any():
                indices[h, m:] = after[h]
                scales[h, m:] = new_scales[h]
    np.testing.assert_array_equal(packed.data.numpy(), pack_indices(indices.numpy(), 4))
    assert torch.equal(packed.scales[..., 0].float(), scales)


def test_verify_and_reject_unsupported_inputs(packing: ModuleType) -> None:
    key = torch.ones(2, 16, 128)
    assert packing._verify({3: key}, {3: {}}, "baseline") == 0
    with pytest.raises(ValueError, match="Unsupported"):
        packing.encode_packed(key, "oracle2", {})
    with pytest.raises(ValueError, match="CUDA"):
        packing.benchmark({3: key}, {3: {}})
