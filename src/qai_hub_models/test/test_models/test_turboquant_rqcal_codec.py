# SPDX-License-Identifier: BSD-3-Clause
"""CPU controls for gain-only Value decoding and observable K/V cache fields."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from qai_hub_models.models.templates.llm.turboquant import structured_k8
from qai_hub_models.models.templates.llm.turboquant.packing import (
    pack_indices,
    unpack_indices,
)


@pytest.fixture
def rq(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    tools = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
    monkeypatch.syspath_prepend(str(tools))
    return importlib.import_module("rqcal_codec")


@pytest.mark.parametrize(("bits", "seed"), [(2, 542), (4, 542), (4, 42), (8, 42)])
@torch.inference_mode()
def test_zero_gain_and_cache_format(rq: ModuleType, bits: int, seed: int) -> None:
    engine = importlib.import_module("allocation_offline_model")
    rng = torch.Generator().manual_seed(200)
    x = torch.randn(8, 1024, 128, generator=rng)
    x[0, 0] = 0
    x[1] *= 1000
    index, scale = rq.fields(x, bits, seed)
    assert index.dtype == torch.long and index.shape == x.shape
    assert scale.shape == (*x.shape[:-1], 1)
    assert torch.equal(scale, scale.half().float())
    expected = engine.codec(x, bits, seed, structured=bits == 8)
    assert torch.equal(rq.decode(index, scale, bits), expected)
    codes = index.numpy()
    data = pack_indices(codes, bits)
    assert data.shape == (8, 1024, bits * 16)
    decoded = unpack_indices(data, bits, 128)
    np.testing.assert_array_equal(decoded, codes)
    assert torch.equal(
        rq.decode(torch.from_numpy(decoded), scale.half(), bits), expected
    )

    # Each encoded vector is independent, including across AR and tile boundaries.
    x[:, 255:] *= -2
    changed, new_scale = rq.fields(x, bits, seed)
    assert torch.equal(index[:, :255], changed[:, :255])
    assert torch.equal(scale[:, :255], new_scale[:, :255])
    assert not torch.equal(index[:, 255:], changed[:, 255:])
    assert not torch.equal(scale[:, 255:], new_scale[:, 255:])
    expected_fp = (x.half().float() @ engine.rotation(seed, "cpu").T).half().float()
    assert torch.equal(rq.fp(x, seed), expected_fp)


@pytest.mark.parametrize("bits", [2, 4])
def test_value_gain_keeps_encoder_fields_and_rounds_lut_first(
    rq: ModuleType, bits: int
) -> None:
    engine = importlib.import_module("allocation_offline_model")
    x = torch.randn(8, 9, 128, generator=torch.Generator().manual_seed(341))
    index, scale = rq.fields(x, bits, 542)
    before = engine.tables(bits, "cpu")[0].clone()
    independent = engine.codec(x, bits, 542)
    for gain in (-4, -2, 0, 2, 4):
        table = rq.lut(bits, gain, "cpu")
        assert table.dtype == torch.float16
        assert torch.equal(table, -table.flip(0))
        expected = (before * (1 + gain / 100)).half()
        assert torch.equal(table, expected)
        actual = rq.decode(index, scale, bits, gain)
        assert torch.equal(actual, (expected.float()[index] * scale).half().float())
        if gain:
            assert not torch.equal(actual, independent)
            # Multiplying the already decoded result has a different rounding path.
            assert not torch.equal(
                actual, (independent * (1 + gain / 100)).half().float()
            )
    old_index, old_scale = rq.fields(x, bits, 542)
    assert torch.equal(before, engine.tables(bits, "cpu")[0])
    assert torch.equal(index, old_index) and torch.equal(scale, old_scale)


def test_pu_native_codes_and_arithmetic(rq: ModuleType) -> None:
    # Exhaust representable FP16 coordinates in the feasible normalized range.
    grid = np.arange(65536, dtype=np.uint16).view(np.float16)
    grid = grid[np.isfinite(grid) & (np.abs(grid) <= 2)]
    expected = structured_k8.indices(grid, fp16=True)
    actual = rq._pu_indices(torch.tensor(grid, dtype=torch.float32))
    np.testing.assert_array_equal(actual.numpy(), expected)
    table = rq.lut(8, 0, "cpu")
    np.testing.assert_array_equal(table.numpy(), structured_k8.codebook())
    assert torch.equal(rq._pu_indices(table.float()), torch.arange(256))


def test_bad_gain_or_fields(rq: ModuleType) -> None:
    for bits, gain in ((8, 2), (4, 3), (6, 0)):
        with pytest.raises(ValueError, match="Expected"):
            rq.lut(bits, gain, "cpu")
    for bits, seed in ((8, 542), (2, 42), (4, 43)):
        with pytest.raises(ValueError, match="Expected"):
            rq.fields(torch.zeros(1, 1, 128), bits, seed)
    with pytest.raises(ValueError, match="Expected"):
        rq.decode(torch.zeros((1, 1, 128), dtype=torch.long), torch.ones(1), 4)
