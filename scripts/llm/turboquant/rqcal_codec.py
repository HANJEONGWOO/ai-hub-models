# SPDX-License-Identifier: BSD-3-Clause
"""Expose frozen Qwen KV fields and apply a layer gain only to the decoder LUT."""

from __future__ import annotations

from functools import cache

import numpy as np
import torch
from allocation_offline_model import rotation, rounded, tables
from jkq_codec import correction, k4
from value_centroid_codec import encode as encode_value

from qai_hub_models.models.templates.llm.turboquant.structured_k8 import (
    codebook,
    coefficients,
    region_boundary,
)

GAINS = (-4, -2, 0, 2, 4)


def fp(raw: torch.Tensor, seed: int) -> torch.Tensor:
    """FP16 history in the rotated frame used by the quantized QK and AV."""
    return rounded(rounded(raw) @ rotation(seed, str(raw.device)).T)


@cache
def lut(bits: int, gain: int, device: str) -> torch.Tensor:
    """Shared, read-only FP16 decoder table. Gains are integer percentages."""
    if bits == 8 and gain == 0:
        return torch.tensor(codebook(), dtype=torch.float16, device=device)
    if bits not in (2, 4) or gain not in GAINS:
        raise ValueError("Expected a V2/V4 gain from the grid, or unmodified PU-K8")
    return (tables(bits, device)[0] * (1 + gain / 100)).half()


@cache
def _parameters(device: str) -> torch.Tensor:
    return torch.tensor(
        coefficients().astype(np.float16).astype(np.float32), device=device
    )


def _pu_indices(y: torch.Tensor) -> torch.Tensor:
    """Match PU-K8's FP16 arithmetic and ascending byte codes on both signs."""
    params = _parameters(str(y.device))
    magnitude = y.abs()
    region = (magnitude > float(np.float16(region_boundary()))).long()
    offset, step = params[2 * region], params[2 * region + 1]
    local = torch.floor(
        rounded(rounded(rounded(magnitude - offset) * rounded(1 / step)) + 0.5)
    )
    j = 64 * region + local.clamp(0, 63).long()
    return torch.where(y >= 0, 128 + j, 127 - j)


def fields(
    raw: torch.Tensor, bits: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Original integer indices and FP16-rounded scale, before decoder gain."""
    if seed == 542:
        return encode_value(raw, bits)
    if seed != 42 or bits not in (4, 8):
        raise ValueError("Expected K4/PU-K8 with seed 42, or V2/V4 with seed 542")
    if bits == 4:
        _, index, scale = k4(raw)
        return index, scale.unsqueeze(-1)

    # The scoring codec returns decoded K only. Expose its pre-decode PU-K8
    # fields, keeping the full input shape and every FP16 rounding boundary.
    x = rounded(raw)
    maximum = x.abs().amax(-1, keepdim=True)
    pre = torch.where(maximum > 256, 1 / 256, 1.0)
    post = torch.where(maximum > 256, 256.0, 1.0)
    maxpre = rounded(maximum * pre)
    scaled = rounded(rounded(x * pre) / torch.where(maxpre > 0, maxpre, 1.0))
    length = correction(scaled)
    unit = rounded(scaled / torch.where(length > 0, length, 1.0))
    norm = rounded(rounded(maxpre * length) * post)
    index = _pu_indices(fp(unit, seed))
    c = correction(lut(8, 0, str(x.device)).float()[index])
    return index, rounded(norm / torch.where(c > 0, c, 1.0))


def decode(
    index: torch.Tensor, scale: torch.Tensor, bits: int, gain: int = 0
) -> torch.Tensor:
    """Decode fixed codes and effective scales in the rotated frame."""
    if scale.shape != (*index.shape[:-1], 1):
        raise ValueError("Expected one effective scale per vector")
    table = lut(bits, gain, str(index.device))
    return rounded(table.float()[index.long()] * scale.float())
