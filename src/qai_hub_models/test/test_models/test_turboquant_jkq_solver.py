# SPDX-License-Identifier: BSD-3-Clause
"""Joint K4 index and shift checks against exhaustive discrete oracles."""

import importlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

from qai_hub_models.models.templates.llm.turboquant.reference import load_codebook

Solver = Callable[..., tuple[torch.Tensor, torch.Tensor]]


@pytest.fixture
def solve(monkeypatch: pytest.MonkeyPatch) -> Solver:
    tools = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
    monkeypatch.syspath_prepend(str(tools))
    return importlib.import_module("jkq_solver").solve


@pytest.fixture
def lut() -> torch.Tensor:
    return torch.tensor(load_codebook(4, 128), dtype=torch.float16).float()


@pytest.mark.parametrize("m", [2, 3])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sweep_matches_all_index_tuples(
    solve: Solver, lut: torch.Tensor, m: int, device: str
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = torch.Generator().manual_seed(20261230 + m)
    keys = torch.randn(4, m, 32, generator=rng).half().float()
    scales = (torch.rand(4, m, generator=rng) * 20).half().float()
    weights = torch.rand(4, m, generator=rng)
    weights[0] = 1
    weights[1, 0] = 0
    penalty = torch.tensor([0.0, 0.001, 0.01, 1.0])
    args = [x.to(device) for x in (keys, scales, weights, penalty, lut)]
    expected = solve(*args, algorithm="brute")
    actual = solve(*args, algorithm="sweep")
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


@pytest.mark.parametrize("m", [2, 3, 4, 8])
def test_global_minimum_over_every_fp16_shift(
    solve: Solver, lut: torch.Tensor, m: int
) -> None:
    # Independently enumerate every finite half. For a given shift each
    # token can take its own best code, even for m=8 (16**8 index tuples).
    halves = np.arange(65536, dtype=np.uint16).view(np.float16)
    grid = halves[np.isfinite(halves)].astype(np.float64)
    rng = torch.Generator().manual_seed(122 + m)
    keys = torch.randn(2, m, 2, generator=rng).half().float()
    scales = (torch.rand(2, m, generator=rng) * 18).half().float()
    weights = torch.rand(2, m, generator=rng)
    penalty = torch.tensor([0.002, 0.0])
    indices, shifts = solve(keys, scales, weights, penalty, lut)
    assert indices.shape == keys.shape and indices.dtype == torch.long
    assert shifts.shape == (2, 2) and shifts.dtype == torch.float16
    decoded = (scales.numpy()[..., None] * lut.numpy()).astype(np.float16)
    for h, d in np.ndindex(shifts.shape):
        shift = float(shifts[h, d])
        actual = float(penalty[h]) * shift**2
        costs = float(penalty[h]) * grid**2
        for t in range(m):
            errors = float(keys[h, t, d]) - decoded[h, t].astype(np.float64)
            index = int(indices[h, t, d])
            assert index == np.abs(errors - shift).argmin()
            actual += float(weights[h, t]) * (errors[index] - shift) ** 2
            costs += float(weights[h, t]) * np.square(errors[:, None] - grid).min(0)
        assert actual == pytest.approx(costs.min(), rel=1e-13, abs=0)


@pytest.mark.parametrize("algorithm", ["brute", "sweep"])
def test_collapsed_codes_and_midpoints(
    solve: Solver, lut: torch.Tensor, algorithm: str
) -> None:
    # Row 0's center is just above an FP16 midpoint but FP32 rounds to
    # the midpoint itself. Row 1 has no objective. Row 2 has coincident
    # boundaries and two equally good symmetric solutions.
    keys = torch.tensor([[[1.0], [1 + 2**-10]], [[1.0], [1.0]], [[0.0], [0.0]]])
    scales = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    weights = torch.tensor([[1.0, 1 + 2**-13], [0.0, 0.0], [1.0, 1.0]])
    penalty = torch.tensor([0.0, 0.0, 2.0])
    index, shift = solve(keys, scales, weights, penalty, lut, algorithm=algorithm)
    assert index.squeeze(-1).tolist() == [[0, 0], [0, 0], [7, 7]]
    assert shift.flatten().tolist() == [1 + 2**-10, 0.0, float(lut[8]) / 2]


def test_reject_wrong_shapes_and_oversized_search(
    solve: Solver, lut: torch.Tensor
) -> None:
    keys = torch.zeros(1, 8, 128)
    scales = weights = torch.ones(1, 8)
    penalty = torch.ones(1)
    with pytest.raises(ValueError, match="brute"):
        solve(keys, scales, weights, penalty, lut, algorithm="brute")
    with pytest.raises(ValueError, match="scales"):
        solve(keys, scales[..., None], weights, penalty, lut)
    with pytest.raises(ValueError, match="codebook"):
        solve(keys, scales, weights, penalty, lut[:4])
