# SPDX-License-Identifier: BSD-3-Clause
"""Controls for local KVEF measurements and the exact error decomposition."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def metrics(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("kvef_metrics")


def test_decomposition_explicit_all_distinct_pairs(metrics: ModuleType) -> None:
    rng = torch.Generator().manual_seed(67)
    p = torch.rand(3, 4, 6, 6, generator=rng).tril()
    p = (p / p.sum(-1, keepdim=True)).flatten(1, 2)
    e = torch.randn(3, 6, 5, generator=rng)
    stats = metrics.decompose(p, e, *metrics.moments(p))
    # Each term retains the query and channel axes until summation.
    terms = p[..., None] * e[:, None]
    i, j = torch.triu_indices(6, 6, offset=1)
    all_cross = 2 * (terms[:, :, i] * terms[:, :, j]).sum(2)
    direct_cross = 2 * (terms[:, :, ::2] * terms[:, :, 1::2]).sum(2)
    expected = {
        "value_mse": e.square().mean((1, 2)),
        "value_only_mse": terms.sum(2).square().mean((1, 2)),
        "individual": terms.square().sum(2).mean((1, 2)),
        "interaction": all_cross.mean((1, 2)),
        "paired_interaction": direct_cross.mean((1, 2)),
        "error_cosine": torch.cosine_similarity(e[:, ::2], e[:, 1::2], dim=2).mean(1),
    }
    for key, value in expected.items():
        torch.testing.assert_close(stats[key], value)


def test_cancellation_zero_norm_and_positive_cross_terms(metrics: ModuleType) -> None:
    p = torch.full((3, 1, 2), 0.5)
    e = torch.tensor([[1.0, -1.0], [1.0, 1.0], [0.0, 1.0]])[..., None]
    stats = metrics.decompose(p, e, *metrics.moments(p))
    assert stats["value_only_mse"].tolist() == [0.0, 1.0, 0.25]
    assert stats["error_cosine"].tolist() == [-1.0, 1.0, 0.0]
    assert stats["interaction"].tolist() == [-0.5, 0.5, 0.0]
    assert torch.equal(stats["interaction"], stats["paired_interaction"])


@pytest.mark.parametrize(("bits", "heads"), [(2, 16), (4, 32)])
@torch.inference_mode()
def test_local_and_fixed_a_reference(
    metrics: ModuleType, monkeypatch: pytest.MonkeyPatch, bits: int, heads: int
) -> None:
    # Recompute the two unique placements in one layer. Keep GQA and AR128.
    monkeypatch.setattr(metrics, "METHODS", ("baseline", "v2", "v4", "all"))
    rng = torch.Generator().manual_seed(53)
    p = torch.rand(heads, 1024, 1024, generator=rng).tril_()
    p.div_(p.sum(-1, keepdim=True))
    v = metrics.rounded(torch.randn(8, 1024, 128, generator=rng))
    k = torch.randn(8, 1024, 128, generator=rng)
    inv = metrics.rotation(542, "cpu")
    target = metrics.tiled_output(p, metrics.rounded(v @ inv.T), inv)
    params = {"gamma": torch.full((8, 3), 0.8)}
    scores = metrics.compute(
        SimpleNamespace(device="cpu"), p, target, v, bits, k, params
    )
    for name, row in scores.items():
        assert all(t.shape == (8,) and torch.isfinite(t).all() for t in row.values())
        assert torch.equal(row["fixed_a_mse"], row["output_mse"])
        torch.testing.assert_close(
            row["output_energy"], target.square().reshape(8, -1).sum(1)
        )
        val = metrics.encode(v, bits, k, name, params)
        err = v - metrics.rounded(val @ inv)
        weighted = p @ err.repeat_interleave(heads // 8, 0)
        torch.testing.assert_close(
            row["value_only_mse"], weighted.square().reshape(8, -1).mean(1)
        )
        torch.testing.assert_close(row["value_mse"], err.square().mean((1, 2)))
    for b in (2, 4):
        ref = scores["all" if bits == b else "baseline"]
        for field, value in scores[f"v{b}"].items():
            assert torch.equal(value, ref[field])
    with pytest.raises(ValueError, match="CL1024"):
        metrics.compute(SimpleNamespace(device="cpu"), p, target, v, 3, k, params)
