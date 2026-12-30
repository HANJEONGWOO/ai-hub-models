# SPDX-License-Identifier: BSD-3-Clause
"""Offline K4 encoder timing from post-RoPE keys through packed cache bytes."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from allocation_offline_model import rotation, rounded, tables
from jkq_codec import PRIMARY, correction, encode, k4, prefix_size, rotate
from jkq_solver import solve

from qai_hub_models.models.templates.llm.turboquant.packing import pack_indices

METHODS = ("baseline", *PRIMARY)


class Packed(NamedTuple):
    data: torch.Tensor
    scales: torch.Tensor
    shift: torch.Tensor | None


def _fields(x: torch.Tensor, *, rotated: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror jkq_codec.k4 up to scale storage, omitting the decoder lookup."""
    x = rounded(x)
    maximum = x.abs().amax(-1, keepdim=True)
    pre = torch.where(maximum > 256, 1 / 256, 1.0)
    post = torch.where(maximum > 256, 256.0, 1.0)
    maxpre = rounded(maximum * pre)
    scaled = rounded(rounded(x * pre) / torch.where(maxpre > 0, maxpre, 1.0))
    length = correction(scaled)
    unit = rounded(scaled / torch.where(length > 0, length, 1.0))
    norm = rounded(rounded(maxpre * length) * post)
    y = unit if rotated else rounded(unit @ rotation(42, str(x.device)).T)
    _, enc, bounds = tables(4, str(x.device))
    indices = torch.bucketize(y.contiguous(), bounds, right=False)
    c = correction(enc[indices])
    scales = (norm / torch.where(c > 0, c, 1.0)).half()
    return indices.byte(), scales


def encode_packed(k: torch.Tensor, method: str, params: dict) -> Packed:
    """Emit 64 MSB-first K4 bytes and one FP16 effective scale per token/head."""
    if method not in METHODS:
        raise ValueError(f"Unsupported packed K4 method {method}")
    # Preserve the full GEMM shape so boundary decisions and original prefix
    # scales match the scoring run. Only prefix rows enter the joint solver.
    indices, scales = _fields(k, rotated=False)
    shift = None
    if method != "baseline":
        m = prefix_size(method)
        key = rotate(k)
        weights = params["weights"]
        penalty = params["kappa"] * weights[:, m:].sum(1)
        prefix, shift = solve(
            key[:, :m],
            scales[:, :m, 0],
            weights[:, :m],
            penalty,
            tables(4, str(k.device))[0],
        )
        indices[:, :m] = prefix
        tail = rounded(key[:, m:] - shift.float()[:, None])
        new_indices, new_scales = _fields(tail, rotated=True)
        # A zero-shift head retains the original ordering of FP16 operations.
        active = shift.ne(0).any(-1)[:, None, None]
        indices[:, m:] = torch.where(active, new_indices, indices[:, m:])
        scales[:, m:] = torch.where(active, new_scales, scales[:, m:])
    data = (indices[..., ::2] << 4) | indices[..., 1::2]
    return Packed(data, scales, shift)


def decode(cache: Packed) -> torch.Tensor:
    """Decode only stored indices and scales, with the original K4 LUT."""
    data = cache.data
    idx = torch.stack((data >> 4, data & 15), -1).flatten(-2).long()
    lut = tables(4, str(data.device))[0]
    return rounded(lut[idx] * cache.scales.float())


def _verify(samples: dict, params: dict, method: str) -> float:
    """Repeat outside the timed region so earlier layers' buffers need not persist."""
    errors = []
    for i, k in samples.items():
        packed = encode_packed(k, method, params[i])
        if method == "baseline" and not errors:
            # Check the device bit order against the existing host cache ABI.
            indices = k4(k)[1][:1, :16].cpu().numpy()
            np.testing.assert_array_equal(
                packed.data[:1, :16].cpu().numpy(), pack_indices(indices, 4)
            )
        ref = encode(k, method, params[i], diagnostics=False)
        errors.append((decode(packed) - ref.key).abs().amax())
        if packed.shift is not None:
            errors.append((packed.shift - ref.shift).abs().amax())
    maximum = float(torch.stack(errors).amax())
    if maximum != 0:
        raise ValueError(f"Packed {method} differs from scoring replay by {maximum}")
    return maximum


@torch.inference_mode()
def benchmark(samples: dict[int, torch.Tensor], params: dict) -> dict[str, dict]:
    """Measure one CL1024 request across all K4 layers after a one-layer warmup."""
    if not samples or any(
        not k.is_cuda or k.shape != (8, 1024, 128) or k.dtype != torch.float32
        for k in samples.values()
    ):
        raise ValueError("Expected CUDA float32 K4 samples [8, 1024, 128]")
    first = next(iter(samples))
    results = {}
    for method in METHODS:
        encode_packed(samples[first], method, params[first])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for i, k in samples.items():
            encode_packed(k, method, params[i])
        end.record()
        end.synchronize()
        results[method] = dict(
            packed_ms=start.elapsed_time(end),
            transient_bytes=torch.cuda.max_memory_allocated() - allocated,
            max_abs=_verify(samples, params, method),
        )
    return results
