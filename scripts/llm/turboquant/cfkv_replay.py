# SPDX-License-Identifier: BSD-3-Clause
"""Teacher-forced replay, keeping the two decoded histories local to a layer."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from cfkv_attention import Intervention, aggregate
from cfkv_stats import PATHS, derive
from dp_sweep_replay import resident
from jkq_replay import Replay
from tree_replay import fragments, stage_weights

# Independent controls use a full-shape forward with only one query replaced at
# each layer. Two AR boundaries, a tile boundary and the last scored query.
PROBES = (0, 127, 128, 255, 256, 1022)
MUTATE = 191
HISTORIES = ("L00", "L11")
CROSSES = ("L01", "L10")


def token_view(x: torch.Tensor) -> torch.Tensor:
    (axis,) = [i for i, n in enumerate(x.shape) if n == 1024]
    return x.movedim(axis, 0)


def require_same(x: torch.Tensor, y: torch.Tensor, what: str) -> None:
    if not torch.equal(x, y):
        raise ValueError(
            f"{what} differs in {int((x != y).sum())} values, max error {float((x - y).abs().max())}"
        )


def individual(
    block: Any,
    base: Any,
    layer: int,
    forward: Any,
    previous: torch.Tensor,
    literal: dict,
    path: str,
    kb: int,
    vb: int,
    batched: torch.Tensor,
) -> None:
    """Use the old JKQ operation with a single modified row, no diagonal code."""
    if kb == 4 and path == "L01":
        wrapper = Replay(base, layer, {}, True, vb)
        wrapper.method = "oracle1"
        block.macros[layer] = wrapper
    else:
        block.macros[layer] = base
    for t in PROBES:
        x = previous.clone()
        if (path, t) in literal:
            token_view(x)[t].copy_(literal[path, t])
        own = token_view(forward(x))[t].clone()
        require_same(
            own, token_view(batched)[t], f"{path} single query {t}, layer {layer}"
        )
        literal[path, t] = own


@torch.inference_mode()
def replay(model: Any, plan: dict, docs: dict, *, verify: bool = False) -> tuple:
    begin = time.monotonic()
    stage_weights(model)
    blocks, head = fragments(model)
    k8, v4 = set(plan["k8_layers"]), set(plan["v4_layers"])
    first = next(i for i, bits in enumerate(plan["bits"]) if bits[0] == 4)
    if len(blocks) != len(plan["bits"]) or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Invalid replay shape or TF32 settings")
    ids = {
        name: torch.as_tensor(tokens, device="cuda", dtype=torch.long)
        for name, tokens in docs.items()
    }
    probe = next(iter(docs))
    changed = "mutated_suffix"
    if verify:
        altered = ids[probe].clone()
        altered[MUTATE:] = altered[MUTATE:].flip(0)
        if altered[MUTATE] == ids[probe][MUTATE]:
            altered[MUTATE] = (altered[MUTATE] + 1) % 1000
        ids[changed] = altered
    common = {
        "position_ids_cos": model.rope[0][None, None],
        "position_ids_sin": model.rope[1][None, None],
    }
    emb = model.parts[0]
    states = {}
    features = {}
    self_states = {}
    literal = {}
    for name, t in ids.items():
        initial = emb({"input_ids": t[None]}, set())[emb.outputs[0]]
        states[name] = dict.fromkeys(PATHS, initial)
        if verify and name == probe:
            self_states = dict.fromkeys(HISTORIES, initial)
    for i, b in enumerate(blocks):
        (source,) = b.inputs - common.keys()
        base = b.macros[i]
        kb, vb = plan["bits"][i]

        def forward(x: torch.Tensor, b: Any = b, source: str = source) -> torch.Tensor:
            return b({source: x, **common}, k8, v4)[b.outputs[0]]

        with resident(b):
            if b.streamed_weights:
                raise ValueError("Insufficient memory for one resident layer")
            for name, old in states.items():
                check = verify and name == probe
                this = {}
                tap = Intervention(base, plan["bits"][i])
                # For each history produce its normal trajectory, then consume
                # its immutable cache immediately, including after PU-K8 layers.
                for action, (hist, path) in enumerate(
                    zip(HISTORIES, CROSSES, strict=True)
                ):
                    b.macros[i] = tap
                    tap.action = bool(action)
                    tap.history = None
                    tap.capture = i == first and action == 0
                    this[hist] = forward(old[hist])
                    if tap.capture:
                        features[name] = tap.features
                        tap.capture = False
                    tap.history = tap.cache
                    if check:
                        self_states[hist] = forward(self_states[hist])
                        require_same(
                            self_states[hist],
                            this[hist],
                            f"same policy {hist} layer {i}",
                        )
                    tap.action = not bool(action)
                    this[path] = forward(old[path])
                    if check:
                        individual(
                            b,
                            base,
                            i,
                            forward,
                            old[hist],
                            literal,
                            path,
                            kb,
                            vb,
                            this[path],
                        )
                if check:
                    for path in PATHS[1:]:
                        require_same(
                            token_view(this[path])[0],
                            token_view(this["L00"])[0],
                            f"first token {path} layer {i}",
                        )
                    if i <= first:
                        require_same(
                            this["L01"], this["L11"], "shared protected prefix"
                        )
                        require_same(this["L10"], this["L00"], "shared K4 prefix")
                if verify and name == changed:
                    for path in PATHS:
                        require_same(
                            token_view(states[probe][path])[:MUTATE],
                            token_view(this[path])[:MUTATE],
                            f"causality {path} layer {i}",
                        )
                states[name] = this
                del tap
                b.macros[i] = base
            torch.cuda.synchronize()
        if i == 0 or (i + 1) % 4 == 0:
            print(
                "CF layer",
                i + 1,
                len(blocks),
                round(time.monotonic() - begin, 1),
                flush=True,
            )
    (source,) = head.inputs
    results = {}
    with resident(head):

        def loss(x: torch.Tensor, t: torch.Tensor) -> np.ndarray:
            logits = head({source: x}, set())[head.outputs[0]].reshape(1024, -1)[:-1]
            return F.cross_entropy(logits, t[1:], reduction="none").cpu().numpy()

        for name, t in ids.items():
            results[name] = {path: loss(states[name][path], t) for path in PATHS}
        if verify:
            for hist, path in zip(HISTORIES, CROSSES, strict=True):
                np.testing.assert_array_equal(
                    loss(self_states[hist], ids[probe]), results[probe][hist]
                )
                mixed = states[probe][hist].clone()
                for t in PROBES:
                    token_view(mixed)[t].copy_(literal[path, t])
                np.testing.assert_array_equal(
                    loss(mixed, ids[probe])[list(PROBES)],
                    results[probe][path][list(PROBES)],
                )
            # Query MUTATE-1 has the same hidden state but a different target.
            for path in PATHS:
                np.testing.assert_array_equal(
                    results[probe][path][: MUTATE - 1],
                    results[changed][path][: MUTATE - 1],
                )
            for key, x in features[probe].items():
                np.testing.assert_array_equal(
                    x[:MUTATE], features[changed][key][:MUTATE]
                )
    scores = {path: np.stack([results[f][path] for f in docs]) for path in PATHS}
    for path in PATHS[1:]:
        np.testing.assert_array_equal(scores["L00"][:, 0], scores[path][:, 0])
    scores.update(derive(scores))
    return scores, aggregate([features[f] for f in docs])
