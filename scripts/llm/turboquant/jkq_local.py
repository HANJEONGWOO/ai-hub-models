# SPDX-License-Identifier: BSD-3-Clause
"""Calibrate JKQ and compare decoded keys on the same W4A16 FP16-KV trajectory."""

from __future__ import annotations

from copy import copy
from typing import NamedTuple

import numpy as np
import torch
from allocation_offline_model import codec, rotation, rounded
from jkq_codec import METHODS, encode
from local_kv_attention_scores import ReferenceAttention
from placement_centroid_attention import probabilities, tiled_output

LOCAL_METHODS = (*METHODS, "rotated", "shift_only")
EPS = 1e-12


def _normalize(p: torch.Tensor) -> torch.Tensor:
    """Normalize only valid positions. Floor both KL inputs identically."""
    p.clamp_min_(EPS).tril_()
    return p.div_(p.sum(-1, keepdim=True))


def _kl(p: torch.Tensor, log_p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Mean KL per KV head. Consume normalized q as scratch space."""
    # Entries outside the triangle have zero p and must have finite log terms.
    terms = q.clamp_min_(EPS).log_().sub_(log_p).mul_(p)
    return (-terms.sum(-1).reshape(8, -1).mean(1)).clamp_min_(0)


def _key_errors(key: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    """Measure the key in storage coordinates, without adding the shift back."""
    error = key - target
    n = error.shape[1]
    residual = (error - error.mean(1, keepdim=True)).square_().mean((1, 2))
    # Average over all distinct pairs via sum_{i<j} ||e_i-e_j||² = n sum_i ||e_i-mean(e)||².
    return dict(
        key_mse=error.square_().mean((1, 2)),
        difference_mse=residual * (2 * n / (n - 1)),
        residual_mse=residual,
    )


def _squared_sum(x: torch.Tensor) -> torch.Tensor:
    return x.square().reshape(8, -1).sum(1)


def _reference_av(p: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Reuse the unmodified probabilities before computing any diagnostics."""
    return torch.cat(
        [
            rounded(p[:, end - 128 : end, :end] @ values[:, :end])
            for end in range(128, 1025, 128)
        ],
        1,
    )


class _Attention(NamedTuple):
    p: torch.Tensor
    clipped: torch.Tensor
    out: torch.Tensor

    def first_rows(self, n: int) -> _Attention:
        return _Attention(*(x[:, :n].clone() for x in self))


class Local:
    """Propagate the reference at every layer and measure changes only at K4 layers."""

    def __init__(self, base: ReferenceAttention, bits: list[int], qwen: bool) -> None:
        self.base = base
        self.layer = base.layer
        self.heads = len(base.outputs)
        self.kb, self.vb = bits
        self.qwen = qwen
        self.mode = "calibration"
        self.calls = 0
        self.params: dict[str, torch.Tensor] = {}
        self.metrics: list[dict[str, dict[str, torch.Tensor]]] = []
        self._calibration: list[tuple[torch.Tensor, ...]] = []

    def finish(self) -> dict[str, torch.Tensor]:
        if self.kb == 4:
            if len(self._calibration) != 8:
                raise ValueError("Expected eight JKQ calibration windows")
            weights, error, energy, means = (
                torch.stack(rows) for rows in zip(*self._calibration, strict=True)
            )
            self.params = dict(
                weights=weights.mean(0),
                kappa=error.sum(0) / (energy.sum(0) + EPS),
                mean=means.mean(0).half(),
            )
        return self.params

    def _candidate(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        values: torch.Tensor,
        inverse: torch.Tensor | None,
        prefix: int = 0,
        initial: _Attention | None = None,
    ) -> _Attention:
        # Observe products at the input of the original QK affine without
        # changing that macro or replaying its matmul a second time.
        tap = copy(self.base)
        raw_stage = 0 if self.qwen else 3
        scale, offset = self.base.grids[raw_stage]
        lower, upper = scale * offset, scale * (offset + 65535)
        counts = []

        def affine(x: torch.Tensor, stage: int) -> torch.Tensor:
            if stage == raw_stage:
                # Before padding, each 128-query block ends on the last key.
                clipped = (x < lower) | (x > upper)
                clipped.tril_(x.shape[2] - x.shape[1])
                counts.append(clipped.sum(-1, dtype=torch.float32))
            return self.base.affine(x, stage)

        tap.affine = affine
        p = probabilities(tap, query, key)
        clipped = torch.cat(counts, 1)
        out = (
            _reference_av(p, values)
            if inverse is None
            else tiled_output(p, values, inverse)
        )
        result = _Attention(_normalize(p), clipped, out)
        if prefix:
            if initial is None or initial.out.shape[1] < prefix:
                raise ValueError("Missing causal prefix outputs")
            for x, original in zip(result, initial, strict=True):
                x[:, :prefix] = original[:, :prefix]
        return result

    def _measure(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rotated: torch.Tensor,
        ref: torch.Tensor,
        p: torch.Tensor,
    ) -> dict[str, dict[str, torch.Tensor]]:
        groups = self.heads // 8
        inverse = rotation(542, self.base.device)
        values = codec(v, self.vb, 542)
        energy = _squared_sum(ref)
        per_head = ref.numel() // 8
        pairs = groups * 1024 * 1025 // 2
        mass = {
            f"mass{n}": p[:, :, :n].sum(-1).reshape(8, -1).mean(1) for n in (2, 4, 8)
        }
        log_p = p.clamp_min(EPS).log_()
        zero = energy.new_zeros(8)

        def compare(
            key: torch.Tensor,
            shift: torch.Tensor,
            candidate: _Attention,
            norm_delta: torch.Tensor = zero,
            index_change: torch.Tensor = zero,
        ) -> dict[str, torch.Tensor]:
            sse = _squared_sum(candidate.out - ref)
            return dict(
                **_key_errors(key, rotated),
                **mass,
                kl=_kl(p, log_p, candidate.p),
                sse=sse,
                energy=energy,
                mse=sse / per_head,
                relative_mse=sse / (energy + EPS),
                clip_rate=candidate.clipped.reshape(8, -1).sum(1) / pairs,
                shift_rms=shift.float().square().mean(1).sqrt(),
                norm_delta=norm_delta,
                index_change=index_change,
                shift_kl=zero,
                shift_sse=zero,
                shift_energy=zero,
                shift_max_abs=zero,
            )

        results = {}
        initial = None
        for name in METHODS:
            enc = encode(k, name, self.params)
            trial = self._candidate(q, enc.key, values, inverse, enc.prefix, initial)
            if name == "baseline":
                initial = trial.first_rows(8)
            if name == "jkq2":
                shift, prefix = enc.shift, enc.prefix
            results[name] = compare(
                enc.key, enc.shift, trial, enc.norm_delta, enc.index_change
            )
            del trial, enc

        # Isolate the shift in W4A16 with identical rotated FP16 keys, queries
        # and uncompressed V. The first m outputs use the unshifted control.
        fp_values = v.repeat_interleave(groups, 0)
        plain = self._candidate(q, rotated, fp_values, None)
        shifted_key = rounded(rotated - shift[:, None].float())
        shifted = self._candidate(q, shifted_key, fp_values, None, prefix, plain)
        delta = shifted.out - plain.out
        shift_kl = _kl(plain.p, plain.p.clamp_min(EPS).log_(), shifted.p.clone())
        results["rotated"] = compare(rotated, torch.zeros_like(shift), plain)
        results["shift_only"] = compare(shifted_key, shift, shifted)
        results["shift_only"].update(
            shift_kl=shift_kl,
            shift_sse=_squared_sum(delta),
            shift_energy=_squared_sum(plain.out),
            shift_max_abs=delta.abs().reshape(8, -1).amax(1),
        )
        return results

    def __call__(
        self, tensors: list[torch.Tensor], k8: set[int], v4: set[int] | None = None
    ) -> list[torch.Tensor]:
        state = (8 if self.layer in k8 else 4, 4 if v4 and self.layer in v4 else 2)
        if state != (self.kb, self.vb):
            raise ValueError("Placement changed during JKQ replay")
        q = torch.cat(tensors[:-2], 0).squeeze(1).float()
        k = tensors[-2].squeeze(1).transpose(1, 2).float()
        v = tensors[-1].squeeze(1).float()
        if (
            q.shape != (self.heads, 1024, 128)
            or k.shape != (8, 1024, 128)
            or v.shape != k.shape
            or self.heads not in (16, 24, 32)
        ):
            raise ValueError(f"Unexpected QKV geometry in layer {self.layer}")
        groups = self.heads // 8
        # Qwen 1.7B already supplies scaled queries. Larger Qwen graphs move
        # the division from K to Q for TQ. Llama divides the raw QK products.
        divide = self.qwen and hasattr(self.base, "divisor")
        q_ref = q if self.qwen and not divide else rounded(q)
        kr = rounded(k / float(np.float16(self.base.divisor))) if divide else k
        vr = v.repeat_interleave(groups, 0)
        self.calls += 1
        if self.kb == 8:
            ref = self.base.reference_av(q_ref, kr.repeat_interleave(groups, 0), vr)
        else:
            p = probabilities(self.base, q_ref, kr)
            ref = _reference_av(p, vr)
            _normalize(p)
            matrix = rotation(42, self.base.device).T
            rotated = rounded(rounded(k) @ matrix)
            if self.mode == "calibration":
                if len(self._calibration) >= 8:
                    raise ValueError("Unexpected extra JKQ calibration window")
                sensitivity = (p * (1 - p)).reshape(8, -1, 1024).mean(1)
                self._calibration.append(
                    (
                        sensitivity,
                        _squared_sum(rotated - codec(k, 4, 42)),
                        _squared_sum(rotated),
                        rotated.mean(1),
                    )
                )
            elif self.mode == "test" and self.params:
                scaled = rounded(q / self.base.divisor) if divide else q_ref
                qr = rounded(scaled @ matrix)
                self.metrics.append(self._measure(qr, k, v, rotated, ref, p))
            else:
                raise ValueError("Expected calibration or test with frozen parameters")
        return list(ref.unsqueeze(1).split(1, 0))
