# SPDX-License-Identifier: BSD-3-Clause
"""Offline Qwen3 W4A16 replay with a frozen K/V precision per GQA group."""

from __future__ import annotations

from collections import Counter

import torch
from allocation_offline_model import Attention, Model, codec, rotation, rounded
from local_kv_attention_scores import ReferenceAttention

LOW, MEDIUM, HIGH = (4, 2), (4, 4), (8, 4)
KV_HEADS = 8
Pair = tuple[int, int]
Row = tuple[Pair, ...]


class HeadAttention(ReferenceAttention):
    """Select codecs before expanding KV heads, keeping all query heads in order."""

    def __init__(self, base: Attention) -> None:
        self.reference = base
        self.layer, self.device = base.layer, base.device
        self.inputs, self.outputs, self.grids = base.inputs, base.outputs, base.grids
        heads = len(self.outputs)
        self.group = heads // KV_HEADS
        expected = [
            f"tq_attn_{self.layer}_head{h}_q{g}_rotated"
            for h in range(KV_HEADS)
            for g in range(self.group)
        ]
        if (
            heads not in (16, 32)
            or self.inputs[:-2] != expected
            or len(self.grids) != 3
            or any(t.shape != (heads, 1, 1) for grid in self.grids for t in grid)
        ):
            raise ValueError(f"Unexpected Qwen3 GQA mapping at layer {self.layer}")
        self.calls = 0
        self.bits: Row = ()
        self.max_abs: float | None = None

    def configure(self, bits: Row, check: bool) -> None:
        if bits == self.bits and check == self.check:
            return
        self.bits = bits
        self.check = check
        self.max_abs = None
        # CUDA masks are constant for every token and document in this plan.
        self.widths = torch.tensor(bits, device=self.device).view(KV_HEADS, 2, 1, 1)
        self.kinds = tuple(sorted(set(bits)))

    def _reconstruct(self, x: torch.Tensor, column: int) -> torch.Tensor:
        # Evaluate each needed width on all eight heads to preserve the original
        # FP16 rounding and matmul shapes. Only the selected head values enter QK/AV.
        seed = (42, 542)[column]
        widths = sorted({pair[column] for pair in self.kinds})
        first = codec(x, widths[0], seed, structured=widths[0] == 8)
        if len(widths) == 1:
            return first
        second = codec(x, widths[1], seed, structured=widths[1] == 8)
        return torch.where(self.widths[:, column] == widths[0], first, second)

    def _verify(self, values: list[torch.Tensor], output: torch.Tensor) -> None:
        # Every query head has an independent calibrated grid until o_proj.
        # The selected result must equal the original full-width run per group.
        expected = {
            (k, v): self.reference(
                values,
                {self.layer} if k == 8 else set(),
                {self.layer} if v == 4 else set(),
            )
            for k, v in self.kinds
        }
        canonical = torch.cat(
            [expected[self.bits[j // self.group]][j] for j in range(len(self.outputs))]
        )
        self.max_abs = float((output - canonical).abs().max())
        if self.max_abs != 0:
            raise ValueError(f"Mismatch at layer {self.layer}: {self.max_abs}")

    def __call__(
        self,
        values: list[torch.Tensor],
        layers: set[int],
        v4_layers: set[int] | None = None,
    ) -> list[torch.Tensor]:
        if not self.bits or layers or v4_layers:
            raise ValueError("Select one head plan and pass empty layer masks")
        # The exported TQ graph has already scaled and rotated Q. The reference
        # calibration path takes pre-rotation queries, so do not call local_av here.
        q = torch.cat(values[:-2], dim=0).squeeze(1)
        k, v = values[-2].squeeze(1), values[-1].squeeze(1)
        if (
            q.shape != (len(self.outputs), 1024, 128)
            or k.shape != (KV_HEADS, 1024, 128)
            or k.shape != v.shape
        ):
            raise ValueError(f"Unexpected CL1024 QKV shape at layer {self.layer}")
        key = self._reconstruct(k, 0).repeat_interleave(self.group, 0)
        val = self._reconstruct(v, 1).repeat_interleave(self.group, 0)
        chunks = []
        for start in range(0, 1024, 128):
            end = start + 128
            pad = 1024 - end
            prob = self.probabilities(q, key, start, end)
            total = None
            for off in range(0, 1024, 256):
                first, last = max(0, off - pad), max(0, off + 256 - pad)
                partial = (
                    rounded(prob[:, :, pad + first : pad + last] @ val[:, first:last])
                    if first < last
                    else torch.zeros_like(q[:, start:end])
                )
                total = partial if total is None else rounded(total + partial)
            chunks.append(rounded(total @ rotation(542, self.device)))
        result = torch.cat(chunks, dim=1).unsqueeze(1)
        if self.check and self.max_abs is None:
            self._verify(values, result)
        self.calls += 1
        return list(result.split(1, 0))


def wrap_model(model: Model) -> list[HeadAttention]:
    """Install only on an already loaded, stationary Qwen3 allocation replay."""
    if model.stream_parts:
        raise ValueError("Load all Qwen3 replay parts before installing head masks")
    blocks = [
        (part, i, base) for part in model.parts for i, base in part.macros.items()
    ]
    if sorted(i for _, i, _ in blocks) != list(range(len(blocks))) or not blocks:
        raise ValueError("Missing or duplicated attention layers")
    if any(type(base) is not Attention or i != base.layer for _, i, base in blocks):
        raise ValueError("Expected original Qwen3 allocation attention blocks")
    wrapped = [HeadAttention(base) for _, _, base in blocks]
    for (part, i, _), macro in zip(blocks, wrapped, strict=True):
        part.macros[i] = macro
    return sorted(wrapped, key=lambda m: m.layer)


def set_plan(macros: list[HeadAttention], bits: list) -> None:
    """Check every head and the global K5/V3 quotas before replacing any mask."""
    if len(bits) != len(macros) or not macros:
        raise ValueError("Head plan layer count mismatch")
    rows = []
    for layer, row in enumerate(bits):
        if (
            macros[layer].layer != layer
            or len(row) != KV_HEADS
            or any(
                len(pair) != 2
                or any(type(b) is not int for b in pair)
                or tuple(pair) not in (LOW, MEDIUM, HIGH)
                for pair in row
            )
        ):
            raise ValueError(f"Invalid K/V head plan at layer {layer}")
        rows.append(tuple((k, v) for k, v in row))
    q = len(macros) * KV_HEADS // 4
    if Counter(pair for row in rows for pair in row) != {
        LOW: 2 * q,
        MEDIUM: q,
        HIGH: q,
    }:
        raise ValueError("Expected K5/V3 head quotas of 25% High, 25% Medium, 50% Low")
    taps = {0, len(macros) // 2, len(macros) - 1}
    mixed = next((i for i, row in enumerate(rows) if len(set(row)) > 1), None)
    if mixed is not None:
        taps.add(mixed)
    for i, macro in enumerate(macros):
        macro.configure(rows[i], i in taps)
