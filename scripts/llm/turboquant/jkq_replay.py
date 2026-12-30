# SPDX-License-Identifier: BSD-3-Clause
"""Replay a frozen DP+CTF allocation with request-local K4 prefix variants."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from allocation_offline_model import codec, rotation, rounded
from dp_sweep_replay import resident
from jkq_codec import JOINT, METHODS, encode, joint_inputs
from jkq_solver import solve
from local_kv_attention_scores import ReferenceAttention
from tree_replay import fragments, stage_weights


def attention(
    base: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial: torch.Tensor | None,
    prefix: int,
) -> list[torch.Tensor]:
    """Match the original padded AR128 QK and four sequential Tile256 AV sums."""
    groups = q.shape[0] // 8
    key = k.repeat_interleave(groups, 0)
    value = v.repeat_interleave(groups, 0)
    if hasattr(base, "probabilities"):
        prob = base.probabilities
    else:
        prob = ReferenceAttention.probabilities.__get__(base)
    out = []
    for start in range(0, 1024, 128):
        end = start + 128
        pad = 1024 - end
        p = prob(q, key, start, end)
        if not start and prefix:
            # Original prefix queries never see the re-encoded keys, even inside AR128.
            original = prob(q, initial.repeat_interleave(groups, 0), 0, 128)
            p[:, :prefix] = original[:, :prefix]
        total = None
        for edge in range(256, 1025, 256):
            a, b = max(0, edge - 256 - pad), max(0, edge - pad)
            tile = (
                rounded(p[:, :, pad + a : pad + b] @ value[:, a:b])
                if a < b
                else torch.zeros_like(q[:, start:end])
            )
            total = tile if total is None else rounded(total + tile)
        out.append(rounded(total @ rotation(542, base.device)))
    return list(torch.cat(out, 1).unsqueeze(1).split(1, 0))


class Replay:
    def __init__(
        self, original: Any, layer: int, params: dict, qwen: bool, vbits: int
    ) -> None:
        self.original = original
        self.base = original if qwen else original.base
        self.qwen = qwen
        self.layer = layer
        self.params = params
        self.vbits = vbits
        self.method = "baseline"
        self.sample = None

    def __call__(
        self, values: list[torch.Tensor], k8: set[int], v4: set[int] | None = None
    ) -> list[torch.Tensor]:
        if self.layer in k8 or self.vbits != (4 if v4 and self.layer in v4 else 2):
            raise ValueError("K/V placement changed")
        key = values[-2].squeeze(1)
        key = (key if self.qwen else key.transpose(1, 2)).float()
        if self.method == "baseline":
            if self.sample is None:
                self.sample = key.clone()
            return self.original(values, k8, v4)
        q = torch.cat(values[:-2], 0).squeeze(1).float()
        if not self.qwen:
            q = rounded(rounded(q) @ rotation(42, self.base.device).T)
        v = codec(values[-1].squeeze(1).float(), self.vbits, 542)
        result = encode(key, self.method, self.params, diagnostics=False)
        initial = result.initial
        return attention(self.base, q, result.key, v, initial, result.prefix)


@torch.inference_mode()
def score(
    model: Any,
    plan: dict,
    docs: dict,
    params: dict,
    qwen: bool,
    *,
    verify_zero: bool = False,
) -> tuple[dict, dict]:
    """One document at a time per method. The only shared state is upstream of K4."""
    stage_weights(model)
    blocks, head = fragments(model)
    k8 = set(plan["k8_layers"])
    v4 = set(plan["v4_layers"])
    methods = (*METHODS, "zero") if verify_zero else METHODS
    ids = {
        f: torch.as_tensor(d, dtype=torch.long, device="cuda") for f, d in docs.items()
    }
    common = {
        "position_ids_cos": model.rope[0][None, None],
        "position_ids_sin": model.rope[1][None, None],
    }
    emb = model.parts[0]
    states = {
        (m, f): x
        for f, t in ids.items()
        for x in [emb({"input_ids": t[None]}, set())[emb.outputs[0]]]
        for m in methods
    }
    samples = {}
    begin = time.monotonic()
    for i, b in enumerate(blocks):
        (source,) = b.inputs - common.keys()
        if i not in k8:
            wrapper = Replay(b.macros[i], i, params[i], qwen, 4 if i in v4 else 2)
            b.macros[i] = wrapper
        with resident(b):
            if b.streamed_weights:
                raise ValueError("Insufficient space for one layer")
            for m in methods:
                if i not in k8:
                    wrapper.method = m
                for f in docs:
                    x = states[m, f]
                    states[m, f] = b({source: x, **common}, k8, v4)[b.outputs[0]]
            if i not in k8:
                samples[i] = wrapper.sample
            torch.cuda.synchronize()
        if i == 0 or (i + 1) % 4 == 0:
            print(
                "scoring layer",
                i + 1,
                len(blocks),
                round(time.monotonic() - begin, 1),
                flush=True,
            )
    (source,) = head.inputs
    result = {}
    with resident(head):
        for m in methods:
            result[m] = []
            for f, t in ids.items():
                y = head({source: states.pop((m, f))}, set())[head.outputs[0]].reshape(
                    1024, -1
                )[:-1]
                result[m].append(
                    F.cross_entropy(y, t[1:], reduction="none").cpu().numpy()
                )
                del y
            result[m] = np.stack(result[m])
            if not np.isfinite(result[m]).all():
                raise ValueError(f"Nonfinite logits for {m}")
    return result, samples


@torch.inference_mode()
def benchmark(samples: dict, params: dict) -> dict:
    """CUDA events for one real CL1024 request, no file I/O or local diagnostics."""
    if not samples:
        raise ValueError("No K4 samples")

    def profile(fn: Callable) -> tuple[float, int]:
        # Prime all kernels on one head group, then measure all K4 layers together.
        fn(next(iter(samples)))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for i in samples:
            fn(i)
        end.record()
        end.synchronize()
        return start.elapsed_time(end), torch.cuda.max_memory_allocated() - allocated

    output = {}
    for name in METHODS:
        total, extra = profile(
            lambda i, name=name: encode(samples[i], name, params[i], diagnostics=False)
        )
        solver_ms = 0.0
        if name in JOINT:
            args = {i: joint_inputs(k, name, params[i])[0] for i, k in samples.items()}
            solver_ms, _ = profile(lambda i, args=args: solve(*args[i]))
            del args
        output[name] = dict(codec_ms=total, solver_ms=solver_ms, transient_bytes=extra)
    return output
