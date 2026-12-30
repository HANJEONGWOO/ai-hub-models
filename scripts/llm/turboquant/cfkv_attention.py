# SPDX-License-Identifier: BSD-3-Clause
"""Counterfactual attention on the Qwen W4A16 scoring graph, before o_proj."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import torch
from allocation_offline_model import codec, rotation, rounded
from jkq_codec import rotate
from jkq_replay import attention
from local_kv_attention_scores import ReferenceAttention


class Cache(NamedTuple):
    """Decoded, rotated history with both representations of column zero."""

    key: torch.Tensor
    value: torch.Tensor
    first: torch.Tensor | None

    def keys(self, protect: bool) -> torch.Tensor:
        if not protect or self.first is None:
            return self.key
        return torch.cat((self.first, self.key[:, 1:]), 1)


def diagonal_av(
    p: torch.Tensor, history: torch.Tensor, current: torch.Tensor
) -> torch.Tensor:
    """Last AV tile. The causal diagonal is the final nonzero term of each row."""
    off = p.clone()
    diagonal = off.diagonal(offset=p.shape[-1] - p.shape[-2], dim1=1, dim2=2)
    weight = diagonal.clone().unsqueeze(-1)
    diagonal.zero_()
    # Combine the two contributions in FP32 before the original tile rounding.
    return rounded((off @ history) + weight * current)


def cross(
    base: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    own_k: torch.Tensor,
    own_v: torch.Tensor,
) -> list[torch.Tensor]:
    """Each query sees only the history it was assigned plus its own current K/V.

    Column zero in both K arguments already follows the action, not the history.
    No previous row from either current tensor can contribute to this row.
    """
    groups = q.shape[0] // k.shape[0]
    if (
        not groups
        or groups * len(k) != len(q)
        or k.shape != own_k.shape
        or v.shape != k.shape
        or v.shape != own_v.shape
        or q.shape[1:] != (1024, 128)
        or q.shape[1:] != k.shape[1:]
    ):
        raise ValueError("Invalid CL1024 GQA layout")
    key, value, own_key, own_value = (
        x.repeat_interleave(groups, 0) for x in (k, v, own_k, own_v)
    )
    out = []
    indices = torch.arange(1024, device=q.device)
    for start in range(0, 1024, 128):
        end = start + 128
        pad = 1024 - end
        query = q[:, start:end]
        scores = query @ key[:, :end].mT
        # A second GEMM keeps the dot-product accumulation order. Retain its
        # diagonal only, even within a single AR128 call.
        own_scores = query @ own_key[:, :end].mT
        scores.diagonal(start, 1, 2).copy_(own_scores.diagonal(start, 1, 2))
        scores = base.affine(rounded(scores), 0)
        mask = torch.where(indices[None, :end] <= indices[start:end, None], 0.0, -100.0)
        masked = base.affine(scores + mask, 1)
        if pad:
            prefix = masked.new_full((*masked.shape[:2], pad), -100.0)
            masked = torch.cat((base.affine(prefix, 1), masked), -1)
        p = rounded(base.affine(torch.softmax(masked, -1), 2))
        total = None
        for edge in (256, 512, 768, 1024):
            a, b = max(0, edge - 256 - pad), max(0, edge - pad)
            if edge == 1024:
                tile = diagonal_av(
                    p[:, :, pad + a : pad + b], value[:, a:b], own_value[:, start:end]
                )
            elif a < b:
                tile = rounded(p[:, :, pad + a : pad + b] @ value[:, a:b])
            else:
                tile = torch.zeros_like(query)
            total = tile if total is None else rounded(total + tile)
        out.append(rounded(total @ rotation(542, base.device)))
    return list(torch.cat(out, 1).unsqueeze(1).split(1, 0))


def observable(base: Any, q: torch.Tensor, cache: Cache) -> dict[str, np.ndarray]:
    """Pre-affine scaled score changes and post-grid causal probabilities at first K4."""
    if cache.first is None:
        raise ValueError("Expected a K4 layer")
    groups = len(q) // len(cache.key)
    pairs = []
    for protect in (False, True):
        key = cache.keys(protect).repeat_interleave(groups, 0)
        scores, probs = [], []
        for start in range(0, 1024, 128):
            end = start + 128
            score = rounded(q[:, start:end] @ key[:, :end].mT)
            scores.append(score[:, :, 0].clone())
            prob = ReferenceAttention.probabilities(base, q, key, start, end)
            probs.append(prob[:, :, 1024 - end].clone())
        pairs.append((torch.cat(scores, 1), torch.cat(probs, 1)))
    (s0, p0), (s1, p1) = pairs
    delta = s1 - s0
    # No targets, token identities, future queries or outcomes enter this table.
    return {
        name: x.mT[:-1].contiguous().cpu().numpy()
        for name, x in dict(
            score_error=delta,
            abs_score_error=delta.abs(),
            attention_mass=p0,
            mass_delta=p1 - p0,
            sensitivity=p0 * (1 - p0),
        ).items()
    }


def aggregate(rows: list[dict]) -> dict:
    raw = {key: np.stack([d[key] for d in rows]) for key in rows[0]}
    result = dict(raw)
    for name, x in raw.items():
        for op in ("mean", "std", "max"):
            result[f"{name}_{op}"] = getattr(x, op)(axis=-1)
    result["head_variance"] = raw["score_error"].var(axis=-1)
    result["position"] = np.broadcast_to(
        np.arange(1023, dtype=np.int32), (len(rows), 1023)
    )
    return result


class Intervention:
    """One layer, one document. The caller never shares histories across documents."""

    def __init__(self, base: Any, bits: list[int]) -> None:
        self.base = base
        self.kb, self.vb = bits
        self.action = False
        self.history: Cache | None = None
        self.cache: Cache | None = None
        self.capture = False
        self.features: dict | None = None

    def __call__(
        self, values: list[torch.Tensor], k8: set, v4: set | None = None
    ) -> list[torch.Tensor]:
        if (self.base.layer in k8) != (self.kb == 8) or (
            self.base.layer in (v4 or set())
        ) != (self.vb == 4):
            raise ValueError("Changed DP placement")
        q = torch.cat(values[:-2], 0).squeeze(1).float()
        raw = values[-2].squeeze(1).float()
        k = codec(raw, self.kb, 42, structured=self.kb == 8)
        v = codec(values[-1].squeeze(1).float(), self.vb, 542)
        # Preserve the full rotation GEMM used by JKQ oracle1.
        fp = rotate(raw)[:, :1].clone() if self.kb == 4 else None
        now = Cache(k, v, fp)
        if self.capture:
            self.features = observable(self.base, q, now)
        if self.history is None:
            self.cache = now
            return attention(self.base, q, now.keys(self.action), v, None, 0)
        return cross(
            self.base,
            q,
            self.history.keys(self.action),
            self.history.value,
            now.keys(self.action),
            v,
        )
