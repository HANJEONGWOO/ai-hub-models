# SPDX-License-Identifier: BSD-3-Clause
"""Time one packed V pass over a captured CL1024 document, then audit the bytes."""

from __future__ import annotations

import math

import torch
from kvef_codec import METHODS, decode_packed, encode, encode_packed

Samples = dict[int, tuple[torch.Tensor, torch.Tensor, int]]


def _audit(samples: Samples, params: dict) -> tuple[int, dict[str, float]]:
    """Audit on the same captured inputs, entirely outside of the timed interval."""
    errors: dict[str, list[torch.Tensor]] = {m: [] for m in METHODS}
    payload = 0
    checks = []
    for i, (v, key, bits) in samples.items():
        p = params[i]
        base, scale = encode_packed(v, bits, key, "baseline", p)
        payload += base.nbytes + scale.nbytes
        zero, zero_scale = encode_packed(v, bits, key, "zero", p)
        checks.extend([(zero == base).all(), (zero_scale == scale).all()])
        # Change the final (odd) input token of every AR128 block. Its own
        # encoded value may change. All other bytes and scales must stay fixed.
        other_v, other_k = v.clone(), key.clone()
        other_v[:, 127::128].neg_()
        other_k[:, 127::128].neg_()
        for name in METHODS:
            data, norm = encode_packed(v, bits, key, name, p)
            expected = encode(v, bits, key, name, p)
            actual = decode_packed(data, norm, bits)
            errors[name].append((actual - expected).abs().amax())
            checks.extend(
                [
                    (data[:, ::2] == base[:, ::2]).all(),
                    (norm[:, ::2] == scale[:, ::2]).all(),
                ]
            )
            perturbed = encode_packed(other_v, bits, other_k, name, p)
            for a, b in zip((data, norm), perturbed, strict=True):
                same = (a == b).reshape(8, 8, 128, -1)
                checks.append(same[:, :, :127].all())
    if not torch.stack(checks).all():
        raise ValueError("KVEF zero-feedback, first-token or AR128 causal check failed")
    maxima = {name: float(torch.stack(values).max()) for name, values in errors.items()}
    if any(x != 0 for x in maxima.values()):
        raise ValueError(f"Packed V differs from scoring decoder: {maxima}")
    return payload, maxima


@torch.inference_mode()
def benchmark(samples: Samples, params: dict) -> dict[str, dict]:
    """Measure CUDA event latency and live scratch for each complete input.

    Input Keys are already decoded. The measured work starts at the V encoder
    and ends after packing its indices and FP16 scales, including any internal
    decodes needed for feedback. The downstream decoder and AV are excluded.
    """
    if not samples or set(samples) != set(params):
        raise ValueError("Missing captured K/V inputs or feedback parameters")
    warm = {}
    for i, (v, key, bits) in samples.items():
        if (
            v.shape != (8, 1024, 128)
            or not v.is_cuda
            or v.dtype != torch.float32
            or key.shape != v.shape
            or key.device != v.device
            or key.dtype != v.dtype
            or bits not in (2, 4)
        ):
            raise ValueError(
                "Expected CUDA float32 V and decoded K [8,1024,128] for V2 or V4"
            )
        warm.setdefault(bits, i)
    results = {}
    for name in METHODS:
        # Warm up both precisions, even for methods enabled only on one of them.
        for i in warm.values():
            v, key, bits = samples[i]
            encode_packed(v, bits, key, name, params[i])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        live = torch.cuda.memory_allocated()
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for i, (v, key, bits) in samples.items():
            # Drop each result as in layer-at-a-time replay. The full cache
            # payload is counted separately from the per-layer allocator peak.
            encode_packed(v, bits, key, name, params[i])
        stop.record()
        stop.synchronize()
        ms = start.elapsed_time(stop)
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError("Invalid CUDA event timing")
        results[name] = dict(
            encoder_ms=ms, transient_bytes=torch.cuda.max_memory_allocated() - live
        )
    payload, maxima = _audit(samples, params)
    for name in METHODS:
        results[name].update(packed_v_bytes=payload, max_abs=maxima[name])
    return results
