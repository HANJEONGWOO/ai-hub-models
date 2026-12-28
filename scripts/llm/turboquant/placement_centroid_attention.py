# SPDX-License-Identifier: BSD-3-Clause
"""Fit and replay only the V decoder tables of the selected layer configuration."""

from __future__ import annotations

import numpy as np
import torch
from allocation_offline_model import codec, rotation, rounded, tables
from local_kv_attention_scores import ReferenceAttention
from value_centroid_codec import decode, encode
from value_centroid_fit import fitted_luts, moments

METHODS = ("baseline", "layer", "head")


def probabilities(
    macro: ReferenceAttention, query: torch.Tensor, key: torch.Tensor
) -> torch.Tensor:
    """Preserve the model's own calibrated QK, scaled scores, mask and softmax."""
    qh, length, dim = query.shape
    groups = qh // key.shape[0]
    if (length, dim) != (1024, 128) or qh % key.shape[0] or groups not in (2, 3, 4):
        raise ValueError("Unexpected GQA/CL1024 geometry")
    keys = key.repeat_interleave(groups, 0)
    prob = query.new_zeros((qh, length, length))
    for end in range(128, length + 1, 128):
        block = macro.probabilities(query, keys, end - 128, end)
        prob[:, end - 128 : end, :end] = block[:, :, length - end :]
    return prob


def tiled_output(
    prob: torch.Tensor, v: torch.Tensor, inverse: torch.Tensor
) -> torch.Tensor:
    """Restore the left-padded AR128 tile boundaries and all FP16 AV roundings."""
    qh, length, _ = prob.shape
    values = v.repeat_interleave(qh // v.shape[0], 0)
    chunks = []
    for end in range(128, length + 1, 128):
        total = None
        pad = length - end
        for off in range(0, length, 256):
            start, stop = max(0, off - pad), max(0, off + 256 - pad)
            if start == stop:
                continue
            partial = rounded(
                prob[:, end - 128 : end, start:stop] @ values[:, start:stop]
            )
            total = partial if total is None else rounded(total + partial)
        chunks.append(rounded(total @ inverse))
    return torch.cat(chunks, 1)


class DecoderExperiment:
    """Reference propagation for fit/local error, quantized propagation for NLL."""

    def __init__(self, base: ReferenceAttention, bits: list[int], qwen: bool) -> None:
        self.base = base
        self.layer = base.layer
        self.kb, self.vb = bits
        self.qwen = qwen
        self.heads = len(base.outputs)
        self.mode = "baseline"
        self.calls = 0
        self.stats = []
        self.gram = None
        self.luts = {"baseline": tables(self.vb, base.device)[0].half()}

    def solve(self) -> dict:
        layer, head = fitted_luts(self.gram.cpu().numpy())
        self.luts.update(
            layer=torch.from_numpy(layer).to(self.base.device),
            head=torch.from_numpy(head).to(self.base.device),
        )
        result = {"bits": [self.kb, self.vb]}
        for name, lut in self.luts.items():
            array = lut.cpu().numpy()
            shape = (8, 1 << self.vb) if name == "head" else (1 << self.vb,)
            if (
                array.shape != shape
                or array.dtype != np.float16
                or not np.isfinite(array).all()
                or not np.array_equal(array, -array[..., ::-1])
                or not (np.diff(array) > 0).all()
            ):
                raise ValueError(f"Invalid {name} V table in layer {self.layer}")
            result[name] = array.tolist()
        return result

    def __call__(
        self, tensors: list[torch.Tensor], k8: set[int], v4: set[int] | None = None
    ) -> list[torch.Tensor]:
        state = (8 if self.layer in k8 else 4, 4 if v4 and self.layer in v4 else 2)
        if state != (self.kb, self.vb):
            raise ValueError("Placement changed during V fitting")
        local = self.mode in ("fit", "local")
        q = torch.cat(tensors[:-2], 0).squeeze(1).float()
        k = tensors[-2].squeeze(1)
        if not self.qwen or local:
            k = k.transpose(1, 2)
        k = k.float()
        v = tensors[-1].squeeze(1).float()
        if (
            q.shape != (self.heads, 1024, 128)
            or k.shape != (8, 1024, 128)
            or v.shape != k.shape
        ):
            raise ValueError("Invalid layer input")
        groups = self.heads // 8
        if local:
            kref = rounded(k / float(np.float16(self.base.divisor))) if self.qwen else k
            ref = self.base.reference_av(
                rounded(q),
                kref.repeat_interleave(groups, 0),
                v.repeat_interleave(groups, 0),
            )
        # The original Qwen NLL graph provides rotated Q and token-major K.
        # Its FP16-KV graph supplies pre-Div Q for local measurements only.
        if self.qwen and not local:
            qr = q
        else:
            q = rounded(q / self.base.divisor) if self.qwen else rounded(q)
            qr = rounded(q @ rotation(42, self.base.device).T)
        key = codec(k, self.kb, 42, structured=self.kb == 8)
        prob = probabilities(self.base, qr, key)
        inverse = rotation(542, self.base.device)
        index, scale = encode(v, self.vb)

        def apply(name: str) -> torch.Tensor:
            return tiled_output(prob, decode(index, scale, self.luts[name]), inverse)

        if local:
            if self.mode == "fit":
                gram = moments(prob, index, scale, ref, inverse, 1 << (self.vb - 1))
                self.gram = gram if self.gram is None else self.gram + gram
            methods = METHODS if self.mode == "local" else METHODS[:1]
            delta = (
                (decode(index, scale, self.luts["baseline"]) - codec(v, self.vb, 542))
                .abs()
                .max()
            )
            target = ref.double()
            self.stats.append(
                torch.stack(
                    [
                        delta,
                        target.square().sum(),
                        *(
                            (apply(name).double() - target).square().sum()
                            for name in methods
                        ),
                    ]
                )
            )
            out = ref
        else:
            out = apply(self.mode)
        self.calls += 1
        return list(out.unsqueeze(1).split(1, 0))
