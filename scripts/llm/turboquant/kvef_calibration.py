# SPDX-License-Identifier: BSD-3-Clause
"""Fit gamma from the frozen quantized-K, independent-V W4A16 trajectory."""

from __future__ import annotations

import numpy as np
import torch
from kvef_codec import bins, cosines

MIN_PAIRS = 32
EPS = 1e-12
SEED = 42
EDGES = np.linspace(-1, 1, 41)


def counts(key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Adjacent pairs never cross the AR128 or document boundary."""
    x = cosines(key)
    edges = torch.as_tensor(EDGES[1:-1], dtype=x.dtype, device=x.device)
    index = torch.bucketize(x, edges, right=True)
    hist = torch.zeros(x.shape[0], 40, dtype=torch.long, device=x.device)
    hist.scatter_add_(1, index, torch.ones_like(index))
    return bins(x), hist


def statistics(prob: torch.Tensor, key: torch.Tensor) -> dict:
    """Pool products over all GQA queries and positions before taking any ratio."""
    heads, length, _ = key.shape
    if prob.shape[0] % heads or prob.shape[1:] != (length, length):
        raise ValueError("Incorrect GQA layout")
    p = prob.float().reshape(heads, -1, length)
    pi, pj = p[..., ::2], p[..., 1::2]
    # Weights are decoded FP16 probabilities. Their products are exact in FP32.
    numerator = (pi * pj).sum(1, dtype=torch.float64)
    denominator = pj.square().sum(1, dtype=torch.float64)
    labels, hist = counts(key)
    group = labels[:, :, None] == torch.arange(3, device=key.device)
    return dict(
        count=group.sum(1),
        histogram=hist,
        num=(group * numerator[:, :, None]).sum(1),
        den=(group * denominator[:, :, None]).sum(1),
    )


def fit(stats: dict[str, np.ndarray], layer: int) -> dict:
    """Use pooled head statistics for sparse or zero-energy buckets."""
    num, den, count = (stats[k] for k in ("num", "den", "count"))
    if num.shape != (8, 3) or den.shape != num.shape or count.shape != num.shape:
        raise ValueError("Expected eight KV heads and three buckets")
    if any(not np.isfinite(s).all() or (s < 0).any() for s in (num, den, count)):
        raise ValueError("Invalid calibration data")
    overall = np.clip(num.sum(1) / (den.sum(1) + EPS), 0, 1)
    fallback = (count < MIN_PAIRS) | (den <= EPS)
    gamma = np.where(
        fallback, overall[:, None], np.clip(num / (den + EPS), 0, 1)
    ).astype(np.float32)
    # Sample a nonidentity permutation with no fixed points for each head.
    # This permutes the frozen LUT, never later tokens in a request.
    rng = np.random.default_rng([SEED, layer])
    order = (np.arange(3)[None, :] + rng.integers(1, 3, (8, 1))) % 3
    return dict(
        gamma=gamma,
        fallback=fallback,
        shuffled=np.take_along_axis(gamma, order, axis=1),
        permutation=order,
        **{"global": overall.astype(np.float32)},
    )


def combine(records: list[dict]) -> dict:
    if len(records) != 8:
        raise ValueError("Expected eight calibration documents")
    arrays = {
        k: torch.stack([r[k] for r in records]).sum(0).cpu().numpy() for k in records[0]
    }
    if any((arrays[k].sum(1) != 4096).any() for k in ("histogram", "count")):
        raise ValueError("Missing calibration pairs")
    return arrays
