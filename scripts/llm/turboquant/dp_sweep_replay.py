# SPDX-License-Identifier: BSD-3-Clause
"""Execute the original Qwen offline graph in part-major order for a budget grid."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from allocation_offline_model import Model, Part


@contextmanager
def resident(part: Part) -> Iterator[None]:
    """Copy only one graph part's streamed weight tensors. Preserve their exact dtype."""
    host = {}
    streamed = part.streamed_weights
    try:
        part.streamed_weights = streamed.copy()
        # Reserve space for activations, logits and the live input/output frontier.
        budget = max(0, torch.cuda.mem_get_info()[0] - 6 * 2**30)
        for name in sorted(streamed, key=lambda k: (-part.constants[k].numel(), k)):
            tensor = part.constants[name]
            if tensor.nbytes <= budget:
                host[name] = tensor
                part.constants[name] = tensor.to(part.device)
                part.streamed_weights.remove(name)
                budget -= tensor.nbytes
        yield
    finally:
        part.constants.update(host)
        part.streamed_weights = streamed
        torch.cuda.empty_cache()


def prefix_groups(keys: list[tuple[str, str]], plans: dict, depth: int) -> dict:
    """Merge identical document prefixes only while every upstream K/V pair agrees."""
    groups = {}
    for key in keys:
        plan, file = key
        prefix = tuple(tuple(b) for b in plans[plan]["bits"][:depth])
        groups.setdefault((file, prefix), []).append(key)
    return groups


@torch.inference_mode()
def replay(
    model: Model,
    plans: dict,
    tokens: dict[str, np.ndarray],
    keys: list[tuple[str, str]],
) -> Iterator[tuple[tuple[str, str], dict]]:
    """One document per forward, without changing the shape of any model operator."""
    if not keys:
        return
    n = len(next(iter(plans.values()))["bits"])
    if model.stream_parts or [
        i for part in model.parts for i in sorted(part.macros)
    ] != list(range(n)):
        raise ValueError("Expected stationary parts covering every layer in order")
    device = model.device
    ids = {
        f: torch.as_tensor(t, dtype=torch.long, device=device)[None]
        for f, t in tokens.items()
    }
    common = {
        "position_ids_cos": model.rope[0][None, None],
        "position_ids_sin": model.rope[1][None, None],
    }
    states = {key: {"input_ids": ids[key[1]]} for key in keys}
    depth = 0
    for index, part in enumerate(model.parts):
        start = time.monotonic()
        last = index == len(model.parts) - 1
        depth += len(part.macros)
        groups = prefix_groups(keys, plans, depth)
        print(
            f"part {index + 1}/{len(model.parts)}, {len(groups)} distinct executions, {len(keys)} plan/doc requests",
            flush=True,
        )
        next_states = {}
        # Keep the tiny lookup graph's original host embedding gather.
        with resident(part) if part.macros else torch.inference_mode():
            for j, group in enumerate(groups.values(), 1):
                name, file = group[0]
                plan = plans[name]
                incoming = {**common, **states[group[0]]}
                if not set(part.inputs) <= incoming.keys():
                    raise ValueError(
                        f"Unexpected cross-part inputs {set(part.inputs) - incoming.keys()}"
                    )
                values = part(incoming, set(plan["k8_layers"]), set(plan["v4_layers"]))
                if not last:
                    for key in group:
                        next_states[key] = values
                else:
                    logits = values[part.outputs[0]].reshape(1024, -1)[:-1]
                    losses = F.cross_entropy(logits, ids[file][0, 1:], reduction="none")
                    if losses.shape != (1023,) or not torch.isfinite(losses).all():
                        raise ValueError("Invalid next-token scores")
                    total = float(losses.double().sum())
                    for key in group:
                        yield (
                            key,
                            dict(
                                scored_tokens=1023, nll_sum=total, mean_nll=total / 1023
                            ),
                        )
                    del logits, losses
                for key in group:
                    del states[key]
                del incoming, values
                if j % 16 == 0:
                    print(
                        f"part {index + 1} {j}/{len(groups)} {time.monotonic() - start:.1f}s",
                        flush=True,
                    )
        states = next_states
        torch.cuda.synchronize()
        print(f"part {index + 1} complete {time.monotonic() - start:.1f}s", flush=True)
