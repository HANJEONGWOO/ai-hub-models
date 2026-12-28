# SPDX-License-Identifier: BSD-3-Clause
"""Offline V-only decoder LUT substitution for Qwen3-1.7B, CL1024."""

from __future__ import annotations

import torch
from allocation_offline_model import Attention, Model, codec, rotation, rounded, tables
from local_kv_attention_scores import ReferenceAttention


def encode(v: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose the original Lloyd-Max indices and scale before V decoding.

    Mirror the FP16 boundaries in allocation_offline_model.codec. In particular,
    norm correction always uses the encoder table and never a fitted LUT.
    """
    if bits not in (2, 4):
        raise ValueError("Expected V2 or V4")
    x = rounded(v)
    maximum = x.abs().amax(-1, keepdim=True)
    pre, post = (
        torch.where(maximum > 256, 1 / 256, 1.0),
        torch.where(maximum > 256, 256.0, 1.0),
    )
    maxpre = rounded(maximum * pre)
    scaled = rounded(rounded(x * pre) / torch.where(maxpre > 0, maxpre, 1.0))
    length = rounded(
        torch.sqrt(rounded(rounded(scaled * scaled).sum(-1, keepdim=True)))
    )
    unit = rounded(scaled / torch.where(length > 0, length, 1.0))
    norm = rounded(rounded(maxpre * length) * post)
    y = rounded(unit @ rotation(542, str(x.device)).T)
    _, enc, boundaries = tables(bits, str(x.device))
    index = torch.bucketize(y.contiguous(), boundaries, right=False)
    encoder = enc[index]
    correction = rounded(
        torch.sqrt(rounded(rounded(encoder * encoder).sum(-1, keepdim=True)))
    )
    scale = rounded(norm / torch.where(correction > 0, correction, 1.0))
    return index, scale


def decode(index: torch.Tensor, scale: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Apply a shared or per-KV-head FP16 codebook and round the scaled product."""
    if (
        index.ndim != 3
        or scale.shape != (*index.shape[:2], 1)
        or lut.ndim not in (1, 2)
        or lut.shape[-1] not in (4, 16)
        or (lut.ndim == 2 and lut.shape[0] != index.shape[0])
    ):
        raise ValueError("Unexpected V indices, scale or centroid shape")
    table = rounded(lut)
    if table.ndim == 1:
        selected = table[index]
    else:
        selected = table.gather(1, index.flatten(1)).view_as(index)
    return rounded(selected * scale)


def apply_lut(
    macro: ReferenceAttention, q: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> torch.Tensor:
    """Run the original GQA, AR128 causal mask, tiled AV and inverse V rotation."""
    if (
        q.shape != (16, 1024, 128)
        or key.shape != (8, 1024, 128)
        or value.shape != key.shape
    ):
        raise ValueError("Expected Qwen3-1.7B CL1024 QKV")
    key = key.repeat_interleave(2, 0)
    value = value.repeat_interleave(2, 0)
    chunks = []
    for start in range(0, 1024, 128):
        end = start + 128
        pad = 1024 - end
        prob = macro.probabilities(q, key, start, end)
        total = None
        for off in range(0, 1024, 256):
            first, last = max(0, off - pad), max(0, off + 256 - pad)
            partial = (
                rounded(prob[:, :, pad + first : pad + last] @ value[:, first:last])
                if first < last
                else torch.zeros_like(q[:, start:end])
            )
            total = partial if total is None else rounded(total + partial)
        chunks.append(rounded(total @ rotation(542, macro.device)))
    return torch.cat(chunks, dim=1)


class ValueAttention(ReferenceAttention):
    """Replace only V reconstruction in a frozen W4A16 allocation replay."""

    def __init__(self, base: Attention) -> None:
        self.reference = base
        self.layer, self.device = base.layer, base.device
        self.inputs, self.outputs, self.grids = base.inputs, base.outputs, base.grids
        expected = [
            f"tq_attn_{self.layer}_head{h}_q{g}_rotated"
            for h in range(8)
            for g in range(2)
        ]
        if self.inputs[:-2] != expected or len(self.outputs) != 16:
            raise ValueError(f"Unexpected GQA mapping at layer {self.layer}")
        self.calls = 0
        self.lut: torch.Tensor | None = None

    def configure(self, lut: torch.Tensor) -> None:
        if lut.shape not in ((4,), (16,), (8, 4), (8, 16)):
            raise ValueError("Expected a layer or eight KV-head LUTs")
        self.lut = lut.to(device=self.device, dtype=torch.float16)

    def __call__(
        self,
        values: list[torch.Tensor],
        layers: set[int],
        v4_layers: set[int] | None = None,
    ) -> list[torch.Tensor]:
        vb = 4 if v4_layers is not None and self.layer in v4_layers else 2
        if self.lut is None or self.lut.shape[-1] != 1 << vb:
            raise ValueError(f"V{vb} LUT required for layer {self.layer}")
        # The exported NLL graph has already scaled and rotated its queries.
        q = torch.cat(values[:-2], 0).squeeze(1)
        k, v = values[-2].squeeze(1), values[-1].squeeze(1)
        k8 = self.layer in layers
        key = codec(k, 8 if k8 else 4, 42, structured=k8)
        index, scale = encode(v, vb)
        result = apply_lut(self, q, key, decode(index, scale, self.lut))
        self.calls += 1
        return list(result.unsqueeze(1).split(1, 0))


def wrap_model(model: Model) -> list[ValueAttention]:
    """Validate the NLL replay before installing the 28 V-only wrappers."""
    blocks = [
        (part, i, base) for part in model.parts for i, base in part.macros.items()
    ]
    if (
        model.stream_parts
        or sorted(i for _, i, _ in blocks) != list(range(28))
        or any(type(base) is not Attention or i != base.layer for _, i, base in blocks)
    ):
        raise ValueError("Expected the original resident Qwen3-1.7B NLL graph")
    wrappers = [ValueAttention(base) for _, _, base in blocks]
    for (part, i, _), macro in zip(blocks, wrappers, strict=True):
        part.macros[i] = macro
    return sorted(wrappers, key=lambda m: m.layer)
