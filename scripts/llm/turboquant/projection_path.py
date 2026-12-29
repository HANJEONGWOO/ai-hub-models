# SPDX-License-Identifier: BSD-3-Clause
"""Replay the original W4A16 subgraph between AV and the residual addition."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import copy

import torch
from allocation_offline_model import Model, Part
from relative_kv_attention import FourStateAttention
from select_mixed_layers import OPTIONS

STATES = ((4, 2), (4, 4), (8, 4))


class Projection:
    """A view into a Part. Follow the activations in their exported head order."""

    def __init__(self, part: Part, macro: FourStateAttention) -> None:
        self.part = part
        self.names = macro.outputs
        consumers = defaultdict(list)
        for node in part.nodes:
            for name in node[1]:
                consumers[name].append(node)

        def follow(name: str, kind: str) -> tuple:
            nodes = consumers[name]
            if len(nodes) != 1 or nodes[0][0] != kind or len(nodes[0][2]) != 1:
                raise ValueError(f"Expected {kind} after {name}")
            return nodes[0]

        casts = [follow(n, "Cast") for n in self.names]
        inputs = [c[2][0] for c in casts]
        cat = follow(inputs[0], "Concat")
        if (
            cat[1] != inputs
            or cat[3]["axis"] != 3
            or any(c[3]["to"] != 1 for c in casts)
        ):
            raise ValueError("Query head order or layout changed")
        trans = follow(cat[2][0], "Transpose")
        conv = follow(trans[2][0], "Conv")
        back = follow(conv[2][0], "Transpose")
        end = follow(back[2][0], "Squeeze")
        self.out = end[2][0]
        follow(self.out, "Add")
        weight = conv[1][1]
        if (
            trans[3]["perm"] != [0, 3, 1, 2]
            or back[3]["perm"] != [0, 3, 2, 1]
            or len(conv[1]) != 2
            or not weight.endswith(f"layers.{macro.layer}.self_attn.o_proj_conv.weight")
            or tuple(part.constants[weight].shape[1:]) != (128 * len(inputs), 1, 1)
        ):
            raise ValueError(f"Unexpected output projection for layer {macro.layer}")
        self.weight = weight
        # Keep the same Part execution, including Grid calls, rounded op outputs
        # and operator-level streaming. Never copy the full part's weight data.
        sub = copy(part)
        sub.nodes = [*casts, cat, trans, conv, back, end]
        sub.inputs, sub.outputs = set(self.names), [self.out]
        sub.uses = Counter(i for _, ns, _, _ in sub.nodes for i in ns)
        sub.uses[self.out] += 1
        names = {n[2][0] for n in sub.nodes}
        if not names <= part.grids.keys():
            raise ValueError("Missing A16 boundary")
        sub.grids = {
            name: part.grids[name] for name in names | sub.inputs if name in part.grids
        }
        self.constants = sub.uses.keys() - names - sub.inputs
        if not self.constants <= part.constants.keys() or weight not in self.constants:
            raise ValueError("Unexpected dynamic projection input")
        self.sub = sub
        self.grid = part.grids[self.out]

    def project(self, heads: Sequence[torch.Tensor]) -> torch.Tensor:
        # resident() may temporarily place a streamed tensor in VRAM.
        self.sub.constants = {
            name: self.part.constants[name] for name in self.constants
        }
        self.sub.streamed_weights = self.constants & self.part.streamed_weights
        try:
            return self.sub(dict(zip(self.names, heads, strict=True)), set())[self.out]
        finally:
            self.sub.constants = {}

    def description(self) -> dict:
        return dict(
            heads=self.names,
            weight=self.weight,
            shape=list(self.part.constants[self.weight].shape),
            output=self.out,
            operations=[n[0] for n in self.sub.nodes],
        )


class Measure:
    """Reuse the exact calibration macro and let only the reference continue."""

    def __init__(self, part: Part, base: FourStateAttention) -> None:
        self.base = base
        self.layer = base.layer
        self.path = Projection(part, base)
        self.local = base.local_av
        self.stats = []
        self.projected = []
        self.checks = []
        self.pending = None
        self.reference = None

    def capture(self, *args: torch.Tensor) -> dict:
        states = self.local(*args)
        if self.pending is not None:
            raise ValueError("Unexpected repeated candidate pass")
        self.pending = [states[key] for key in STATES]
        return states

    def __call__(self, *args: list[torch.Tensor] | set[int]) -> list[torch.Tensor]:
        ref = self.base(*args)
        self.stats.append(
            self.base.statistics[[0, *(1 + OPTIONS.index(k) for k in STATES)]]
        )
        if self.verify:
            self.reference = self.path.project(ref)
        return ref

    def boundary(self, value: torch.Tensor) -> torch.Tensor:
        # Called by the unmodified reference Part after Squeeze, before Add.
        y = self.path.grid(value)
        if self.verify:
            self.checks.append((y - self.reference).abs().max())
            self.reference = None
        target = y.double()
        statistics = [target.square().sum()]
        for candidate in self.pending:
            yhat = self.path.project(candidate.unsqueeze(1).split(1, 0))
            statistics.append((yhat.double() - target).square().sum())
        self.pending = None
        self.projected.append(torch.stack(statistics))
        return y


@contextmanager
def observing(
    model: Model, projection: bool, verify: bool = False
) -> Iterator[list[Measure]]:
    wrappers = []
    try:
        for part in model.parts:
            for i, base in list(part.macros.items()):
                if hasattr(base, "measure"):
                    base.heads, base.kv_heads = len(base.outputs), 8
                    base.calls, base.check_control = 0, False
                m = Measure(part, base)
                m.verify = verify
                wrappers.append(m)
                part.macros[i] = m
                if projection:
                    base.local_av = m.capture
                    part.grids[m.path.out] = m.boundary
        yield wrappers
    finally:
        for m in wrappers:
            m.path.part.macros[m.layer] = m.base
            if projection:
                m.path.part.grids[m.path.out] = m.path.grid
                del m.base.local_av
