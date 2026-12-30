# SPDX-License-Identifier: BSD-3-Clause
"""Local KVEF errors at fixed W4A16 inputs. Each statistic is per KV head."""

from __future__ import annotations

import torch
from allocation_offline_model import rotation, rounded
from kvef_codec import METHODS, encode, residual
from local_kv_attention_scores import ReferenceAttention
from placement_centroid_attention import tiled_output


def moments(weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean a_i^2 and 2 a_i a_j over queries, keeping only adjacent paired j=i+1."""
    diagonal = weights.square().mean(1)
    paired = 2 * (weights[..., ::2] * weights[..., 1::2]).mean(1)
    return diagonal, paired


def decompose(
    weights: torch.Tensor,
    error: torch.Tensor,
    diagonal: torch.Tensor,
    paired: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compare FP32 errors in original V coordinates at identical attention weights.

    weights is [kv, query_heads_per_kv * query_positions, key_positions].
    The sum over all distinct pairs follows by subtraction without a T x T
    error Gram matrix. The direct feedback pairs form a subset of this sum.
    """
    norms2 = error.square().sum(-1)
    dot = (error[:, ::2] * error[:, 1::2]).sum(-1)
    denom = norms2[:, ::2].sqrt() * norms2[:, 1::2].sqrt()
    cosine = torch.where(denom > 0, dot / denom.clamp_min(1e-30), 0.0)
    dim = error.shape[-1]
    total = (weights @ error).square().mean((1, 2))
    individual = (diagonal * norms2).sum(-1) / dim
    return {
        "value_mse": norms2.mean(-1) / dim,
        "error_cosine": cosine.mean(-1),
        "value_only_mse": total,
        "individual": individual,
        "interaction": total - individual,
        "paired_interaction": (paired * dot).sum(-1) / dim,
    }


@torch.inference_mode()
def compute(
    base: ReferenceAttention,
    probs: torch.Tensor,
    ref: torch.Tensor,
    v: torch.Tensor,
    vbits: int,
    decoded_k: torch.Tensor,
    params: dict,
) -> dict[str, dict[str, torch.Tensor]]:
    """Keep K and W4A16 probabilities unchanged for every V comparison.

    Compare the actual tiled output against the FP16-KV reference and against
    the same quantized K with rotated FP16 V. Separately measure the algebraic
    decomposition without the tile and inverse-rotation rounding effects.
    """
    heads, length, dim = v.shape
    queries = probs.shape[0]
    if (
        (heads, length, dim) != (8, 1024, 128)
        or decoded_k.shape != v.shape
        or vbits not in (2, 4)
        or queries not in (16, 24, 32)
        or probs.shape != (queries, length, length)
        or ref.shape != (queries, length, dim)
    ):
        raise ValueError("Expected V2/V4 and CL1024 Qwen GQA tensors")
    weights = probs.float().reshape(heads, -1, length)
    diagonal, paired = moments(weights)
    inverse = rotation(542, base.device)
    exact_v = rounded(rounded(v) @ inverse.T)
    fixed_a_ref = tiled_output(probs, exact_v, inverse)
    energy = ref.square().reshape(heads, -1).sum(1)
    n = ref.numel() // heads
    # At one layer v2/v4 is exactly one of the baseline and all treatments.
    unique = {}
    for name in METHODS:
        if name in ("v2", "v4"):
            continue
        value = encode(v, vbits, decoded_k, name, params)
        output = tiled_output(probs, value, inverse)
        sse = (output - ref).square().reshape(heads, -1).sum(1)
        unique[name] = {
            **decompose(weights, residual(v, value), diagonal, paired),
            "output_mse": sse / n,
            "output_sse": sse,
            "output_energy": energy,
            "fixed_a_mse": (output - fixed_a_ref).square().reshape(heads, -1).mean(1),
        }
    unique["v2"] = unique["all" if vbits == 2 else "baseline"]
    unique["v4"] = unique["all" if vbits == 4 else "baseline"]
    return {name: unique[name] for name in METHODS}
