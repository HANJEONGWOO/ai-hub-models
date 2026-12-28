# SPDX-License-Identifier: BSD-3-Clause
"""Check decoder fitting against explicit, per-query attention calculations."""

import importlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch


@pytest.fixture
def fit(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[4] / "scripts/llm/turboquant")
    )
    return importlib.import_module("value_centroid_fit")


@pytest.mark.parametrize("n", [2, 8])
def test_gqa_moments_and_fits(fit: ModuleType, n: int) -> None:
    # Two KV heads, two queries per group. Cover both signs of every code.
    rng = np.random.default_rng(271)
    index = np.stack([rng.permutation(16).reshape(4, 4) % (2 * n) for _ in range(2)])
    scale = np.array([[1, 2, 1, 0.5], [8, 4, 6, 9]])[:, :, None]
    prob = np.tril(rng.uniform(0.1, 1.0, (4, 4, 4)))
    prob /= prob.sum(axis=-1, keepdims=True)
    # A non-symmetric rounded rotation catches applying the transpose and
    # treating the inverse as exactly orthogonal when forming the Gram matrix.
    inverse = np.linalg.qr(rng.normal(size=(4, 4)))[0].astype(np.float16).astype(float)

    # Explicitly decode the entire LUT for each unit vector, then evaluate
    # each query separately. This does not use the fitter's index mapping.
    design = np.empty((4, 4, 4, n))
    for j, unit in enumerate(np.eye(n)):
        lut = np.concatenate((-unit[::-1], unit))
        for q in range(4):
            h = q // 2
            values = lut[index[h]] * scale[h]
            design[q, :, :, j] = prob[q] @ values @ inverse
    # Different ideal centroids for each query require pooling within a
    # group. Unequal head scales make averaging the fitted LUTs incorrect.
    params = np.array([0.01, 0.011, 0.02, 0.021])[:, None] * np.arange(1, n + 1)
    ref = np.einsum("qtij,qj->qti", design, params)
    stats = fit.moments(
        torch.from_numpy(prob),
        torch.from_numpy(index),
        torch.from_numpy(scale),
        torch.from_numpy(ref),
        torch.from_numpy(inverse),
        n,
    ).numpy()
    assert stats.shape == (2, n + 1, n + 1)
    assert stats.dtype == np.float64
    layer, heads = fit.fitted_luts(stats)
    assert layer.dtype == heads.dtype == np.float16
    for h, selector in enumerate((slice(0, 2), slice(2, 4), slice(None))):
        x = design[selector].reshape(-1, n)
        y = ref[selector].ravel()
        if h < 2:
            xy = np.column_stack((x, y))
            np.testing.assert_allclose(stats[h], xy.T @ xy, atol=1e-12, rtol=1e-12)
        # For this fixture the ordering constraints are inactive.
        a, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        assert rank == n and a[0] > 0 and np.all(np.diff(a) > 0)
        expected = np.concatenate((-a[::-1], a)).astype(np.float16)
        np.testing.assert_array_equal(heads[h] if h < 2 else layer, expected)
    assert not np.allclose(layer, heads.mean(axis=0))


def test_frozen_h09_and_disjoint_documents(fit: ModuleType) -> None:
    plan, windows = fit.inputs()
    assert plan["plan_id"] == "h09"
    assert plan["k8_layers"] == [*range(8), 10]
    assert plan["v4_layers"] == [*range(8), 10, 26]
    assert plan["allocated_cache_bytes"] == 30_277_632
    assert set(windows) == {"calibration", "test"}
    assert all(len(group) == 8 for group in windows.values())
    docs = [doc for group in windows.values() for doc in group]
    assert all(d["tokens"] == 1024 and d["scored_tokens"] == 1023 for d in docs)
    for key in ("document_sha256", "tokens_sha256", "canonical_title"):
        assert len({d[key] for d in docs}) == 16
