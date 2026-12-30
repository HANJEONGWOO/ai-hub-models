# SPDX-License-Identifier: BSD-3-Clause
"""Prefix sharing at transformer layer boundaries for exact W4A16 GPU replay."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Iterator
from copy import copy
from functools import partial
from unittest.mock import patch

import allocation_offline_model as offline
import numpy as np
import torch
import torch.nn.functional as F
from dp_sweep_replay import resident

from qai_hub_models.models.templates.llm.turboquant.structured_k8 import coefficients


def _fragment(part: offline.Part, start: int, stop: int, output: str) -> offline.Part:
    """Reuse Part's node operations and grids without requantizing internal edges."""
    sub = copy(part)
    sub.nodes = part.nodes[start:stop]
    sub.macros = {
        a["layer"]: part.macros[a["layer"]]
        for op, _, _, a in sub.nodes
        if op == "OfflineAttention"
    }
    sub.outputs = [output]
    sub.uses = Counter(x for _, ins, _, _ in sub.nodes for x in ins)
    produced = {x for _, _, outs, _ in sub.nodes for x in outs}
    required = sub.uses.keys() - produced
    sub.constants = {x: part.constants[x] for x in required & part.constants.keys()}
    sub.streamed_weights = set(sub.constants) & part.streamed_weights
    sub.inputs = required - sub.constants.keys()
    sub.grids = {
        x: g
        for x, g in part.grids.items()
        if x in produced or (x in sub.inputs and x in part.inputs)
    }
    sub.uses[output] += 1
    return sub


@torch.inference_mode()
def eager(model: offline.Model, ids: np.ndarray, mask: str) -> np.ndarray:
    """Direct unpartitioned control including each token loss."""
    t = torch.as_tensor(ids, dtype=torch.long, device=model.device)
    x = {
        "input_ids": t[None],
        "position_ids_cos": model.rope[0][None, None],
        "position_ids_sin": model.rope[1][None, None],
    }
    for p in model.parts:
        with resident(p) if p.macros else torch.inference_mode():
            x.update(
                p(
                    x,
                    {i for i, c in enumerate(mask) if c == "H"},
                    {i for i, c in enumerate(mask) if c != "L"},
                )
            )
    logits = x[p.outputs[0]].reshape(1024, -1)[:-1]
    return F.cross_entropy(logits, t[1:], reduction="none").cpu().numpy()


def _capture(
    block: offline.Part,
    common: dict,
    name: str,
    example: torch.Tensor,
    tier: str,
    params: torch.Tensor,
) -> tuple:
    """Record unchanged kernels with static inputs and a resident PU-K8 parameter tensor."""
    layer = next(iter(block.macros))
    x = torch.empty_like(example)
    values = {**common, name: x}
    k8 = {layer} if tier == "H" else set()
    v4 = {layer} if tier != "L" else set()
    graph = torch.cuda.CUDAGraph()
    # The original codec creates this tiny constant from NumPy if not supplied.
    # Capture cannot copy from the host, so use its structured_params argument.
    module = type(block.macros[layer]).__module__
    with (
        patch(module + ".codec", partial(offline.codec, structured_params=params)),
        torch.cuda.graph(graph),
    ):
        y = block(values, k8, v4)[block.outputs[0]]
    return x, graph, y


def _forward_layer(
    block: offline.Part,
    common: dict,
    prev: dict,
    keys: list,
    depth: int,
    params: torch.Tensor,
) -> dict:
    (name,) = block.inputs - common.keys()
    groups = {}
    for mask, f in keys:
        groups.setdefault((mask[:depth], f), set()).add(mask[depth])
    active = {c for tiers in groups.values() for c in tiers}
    graphs = {
        tier: _capture(block, common, name, next(iter(prev.values())), tier, params)
        for tier in sorted(active)
    }
    result = {}
    for key, tiers in groups.items():
        state = prev.pop(key)
        for tier in sorted(tiers):
            x, g, y = graphs[tier]
            x.copy_(state)
            g.replay()
            result[key[0] + tier, key[1]] = y.clone()
    torch.cuda.synchronize()
    return result


def fragments(model: offline.Model) -> tuple[list[offline.Part], offline.Part]:
    """Split only at the second residual Add following each OfflineAttention."""
    common = {"position_ids_cos", "position_ids_sin"}
    blocks = []
    (prev,) = model.parts[0].outputs
    for p in model.parts[1:]:
        start = 0
        count = 0
        for j, (op, inputs, outputs, attrs) in enumerate(p.nodes):
            if op == "OfflineAttention":
                if count or attrs["layer"] != len(blocks):
                    raise ValueError("Layer ordering changed")
                count = 2
            if count and op == "Add" and not any(x in p.constants for x in inputs):
                count -= 1
                if count == 0:
                    sub = _fragment(p, start, j + 1, outputs[0])
                    if sub.inputs - common != {prev}:
                        raise ValueError(
                            f"Broken residual boundary {prev} {sub.inputs}"
                        )
                    blocks.append(sub)
                    start = j + 1
                    prev = outputs[0]
        if p is model.parts[-1]:
            head = _fragment(p, start, len(p.nodes), p.outputs[0])
            if head.inputs != {prev} or head.macros:
                raise ValueError("Unexpected logits head")
        elif start != len(p.nodes) or prev != p.outputs[0]:
            raise ValueError("Part does not end on layer boundary")
    if len(blocks) != sum(len(p.macros) for p in model.parts):
        raise ValueError("Incomplete replay")
    return blocks, head


@torch.inference_mode()
def sweep(
    model: offline.Model, docs: dict, keys: list
) -> Iterator[tuple[tuple[str, str], np.ndarray]]:
    blocks, head = fragments(model)
    n = len(blocks)
    if len(set(keys)) != len(keys) or any(
        len(m) != n or not set(m) <= set("LMH") or f not in docs for m, f in keys
    ):
        raise ValueError("Invalid mask requests")
    stream = torch.cuda.Stream()
    ids = {
        f: torch.as_tensor(d, dtype=torch.long, device="cuda") for f, d in docs.items()
    }
    params = torch.tensor(
        coefficients().astype(np.float16).astype(np.float32), device="cuda"
    )
    common = {
        "position_ids_cos": model.rope[0][None, None],
        "position_ids_sin": model.rope[1][None, None],
    }
    emb = model.parts[0]
    states = {
        ("", f): emb({"input_ids": ids[f][None]}, set())[emb.outputs[0]]
        for f in sorted({f for _, f in keys})
    }
    start = time.monotonic()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i, block in enumerate(blocks):
            with resident(block):
                if block.streamed_weights:
                    raise ValueError("Insufficient CUDA memory for layer")
                states = _forward_layer(block, common, states, keys, i, params)
            if i == 0 or i == n - 1 or (i + 1) % 4 == 0:
                print(
                    f"layer {i + 1}/{n}, {len(states)}/{len(keys)} prefixes, {time.monotonic() - start:.2f}s",
                    flush=True,
                )
    torch.cuda.current_stream().wait_stream(stream)
    (x,) = head.inputs
    with resident(head):
        if head.streamed_weights:
            raise ValueError("Insufficient CUDA memory for logits")
        for key in keys:
            logits = head({x: states.pop(key)}, set())[head.outputs[0]].reshape(
                1024, -1
            )[:-1]
            losses = F.cross_entropy(logits, ids[key[1]][1:], reduction="none")
            yield key, losses.cpu().numpy()
            del logits, losses


def stage_weights(model: offline.Model) -> None:
    """Keep only the current layer resident, with no dtype or grid changes."""
    for part in model.parts:
        for name, tensor in list(part.constants.items()):
            if (
                tensor.device.type == "cuda"
                and tensor.numel() >= 10000
                and tensor.is_floating_point()
            ):
                part.constants[name] = tensor.cpu()
                part.streamed_weights.add(name)
    torch.cuda.empty_cache()
