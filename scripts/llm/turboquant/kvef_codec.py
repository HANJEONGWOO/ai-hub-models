# SPDX-License-Identifier: BSD-3-Clause
"""Offline causal error feedback for the existing V2/V4 cache and decoder."""

from __future__ import annotations

import torch
from allocation_offline_model import codec, rotation, rounded, tables
from value_centroid_codec import encode as _independent_fields

METHODS = (
    "baseline",
    "unit",
    "global",
    "v2",
    "v4",
    "all",
    "shuffled",
    "negative",
    "guarded",
)


def cosines(decoded_k: torch.Tensor) -> torch.Tensor:
    """One cosine per adjacent, non-overlapping pair of decoded, rotated Keys."""
    if decoded_k.ndim != 3 or decoded_k.shape[1] % 2:
        raise ValueError("Expected Keys [KV heads, even token count, head dimension]")
    k = decoded_k.float()
    first, second = k[:, ::2], k[:, 1::2]
    norms = torch.linalg.vector_norm(k, dim=-1)
    denominator = norms[:, ::2] * norms[:, 1::2]
    return ((first * second).sum(-1) / (denominator + 1e-12)).clamp(-1, 1)


def bins(cos: torch.Tensor) -> torch.Tensor:
    """Assign exact 0.25 to Medium and exact 0.75 to High."""
    return (cos >= 0.25).long() + (cos >= 0.75).long()


def coefficients(decoded_k: torch.Tensor, method: str, params: dict) -> torch.Tensor:
    """Return the active layer's signed feedback coefficient for each KV head/pair."""
    shape = (decoded_k.shape[0], decoded_k.shape[1] // 2)
    if method in ("baseline", "zero", "unit"):
        return decoded_k.new_full(shape, float(method == "unit"), dtype=torch.float32)
    if method == "global":
        return params["global"].float()[:, None].expand(shape)
    if method not in METHODS:
        raise ValueError(f"Unknown KVEF method {method}")
    lut = params["shuffled" if method == "shuffled" else "gamma"]
    gamma = lut.float().gather(1, bins(cosines(decoded_k)))
    return -gamma if method == "negative" else gamma


def residual(v: torch.Tensor, decoded: torch.Tensor) -> torch.Tensor:
    """Compute error in original V coordinates, using FP16-rounded reconstructions."""
    return rounded(v) - rounded(decoded.float() @ rotation(542, str(v.device)))


def _decode(index: torch.Tensor, scale: torch.Tensor, bits: int) -> torch.Tensor:
    lut = tables(bits, str(index.device))[0]
    return rounded(lut[index] * scale.float())


def _fields(
    v: torch.Tensor, vbits: int, decoded_k: torch.Tensor, method: str, params: dict
) -> tuple[torch.Tensor, torch.Tensor]:
    """Retain the baseline fields except on second tokens that receive feedback."""
    if (
        vbits not in (2, 4)
        or v.ndim != 3
        or v.shape != decoded_k.shape
        or v.shape[1] % 2
        or v.shape[2] != 128
    ):
        raise ValueError(
            "Expected V2/V4 and matching [KV heads, even token count, 128]"
        )
    # Retain the full input GEMM geometry of the existing encoder. This also
    # provides a bit-exact fallback when a bucket's coefficient is zero.
    idx, scale = _independent_fields(v, vbits)
    if (
        method == "baseline"
        or (method == "v2" and vbits != 2)
        or (method == "v4" and vbits != 4)
    ):
        return idx, scale
    gamma = coefficients(decoded_k, method, params)[..., None]
    first = _decode(idx[:, ::2], scale[:, ::2], vbits)
    error = residual(v[:, ::2], first)
    second = rounded(v[:, 1::2])
    # Each pair depends only on itself. An AR128 block has 64 parallel updates.
    candidate, norm = _independent_fields(second + gamma * error, vbits)
    accept = gamma != 0
    if method == "guarded":
        original = _decode(idx[:, 1::2], scale[:, 1::2], vbits)
        proposed = _decode(candidate, norm, vbits)

        def cost(x: torch.Tensor) -> torch.Tensor:
            delta = residual(second, x)
            return ((delta + 2 * gamma * error) * delta).sum(-1, keepdim=True)

        accept = accept & (cost(proposed) < cost(original))
    # Select the entire code and its effective scale together, never individual
    # coordinates. A tie always keeps the original second token.
    idx[:, 1::2] = torch.where(accept, candidate, idx[:, 1::2])
    scale[:, 1::2] = torch.where(accept, norm, scale[:, 1::2])
    return idx, scale


def encode(
    v: torch.Tensor, vbits: int, decoded_k: torch.Tensor, method: str, params: dict
) -> torch.Tensor:
    """Return the reconstructed V in the original decoder's rotated coordinates."""
    if method == "baseline" and vbits in (2, 4):
        return codec(v, vbits, 542)
    index, scale = _fields(v, vbits, decoded_k, method, params)
    return _decode(index, scale, vbits)


def encode_packed(
    v: torch.Tensor, vbits: int, decoded_k: torch.Tensor, method: str, params: dict
) -> tuple[torch.Tensor, torch.Tensor]:
    """Store MSB-first cache bytes and one FP16 effective scale per vector."""
    idx, scale = _fields(v, vbits, decoded_k, method, params)
    code = idx.byte()
    if vbits == 4:
        data = (code[..., ::2] << 4) | code[..., 1::2]
    else:
        data = (
            (code[..., ::4] << 6)
            | (code[..., 1::4] << 4)
            | (code[..., 2::4] << 2)
            | code[..., 3::4]
        )
    return data, scale.half()


def decode_packed(data: torch.Tensor, scale: torch.Tensor, vbits: int) -> torch.Tensor:
    if (
        vbits not in (2, 4)
        or data.ndim != 3
        or data.shape[-1] != 16 * vbits
        or data.dtype != torch.uint8
        or scale.shape != (*data.shape[:2], 1)
        or scale.dtype != torch.float16
    ):
        raise ValueError("Expected packed V2/V4 bytes and one FP16 scale per vector")
    shifts = torch.arange(8 - vbits, -1, -vbits, device=data.device, dtype=torch.long)
    index = ((data[..., None] >> shifts) & ((1 << vbits) - 1)).flatten(-2)
    return _decode(index, scale, vbits)
