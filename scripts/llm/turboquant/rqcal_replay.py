# SPDX-License-Identifier: BSD-3-Clause
"""Two-block value decoder sweep with fixed-history, causal last-block replay."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import value_centroid_codec as original
from allocation_offline_model import codec
from cfkv_attention import cross
from dp_sweep_replay import resident
from jkq_replay import attention
from rqcal_codec import GAINS, decode, fields, fp, lut
from rqcal_prefix import common, layer, logits

PATHS = ("d0f", "d1f", "d0q", "d1q")
DIAGNOSTICS = (
    "key_index_change",
    "value_index_change",
    "key_scale_change",
    "value_scale_change",
    "key_mse",
    "value_mse",
)
PROBE = (4, -4)


def split(values: list) -> tuple:
    q = torch.cat(values[:-2], 0).squeeze(1).float()
    k, v = (x.squeeze(1).float() for x in values[-2:])
    if k.shape != (8, 1024, 128) or v.shape != k.shape or q.shape[0] not in (16, 32):
        raise ValueError("Expected Qwen CL1024 and GQA")
    return q, k, v


class Direct:
    """Independent normal decoder evaluation; only the V table changes."""

    def __init__(self, base: Any, bits: list[int], gain: int) -> None:
        self.base = base
        self.kb, self.vb = bits
        self.gain = gain

    def __call__(self, values: list, k8: set, v4: set) -> list:
        q, k, v = split(values)
        key = codec(k, self.kb, 42, structured=self.kb == 8)
        value = original.decode(
            *original.encode(v, self.vb), lut(self.vb, self.gain, str(q.device))
        )
        return attention(self.base, q, key, value, None, 0)


def signature(y: torch.Tensor) -> np.ndarray:
    view = y.cpu().numpy()
    return np.frombuffer(hashlib.sha256(view.tobytes()).digest(), dtype=np.uint8)


def independent(model: Any, plan: dict, tokens: np.ndarray) -> tuple:
    """Eager, unsplit original graph on the first calibration document."""
    mask = "".join(
        {(4, 2): "L", (4, 4): "M", (8, 4): "H"}[tuple(x)] for x in plan["bits"]
    )
    old = []
    try:
        for part in model.parts:
            for i in part.macros:
                if i >= len(mask) - 2:
                    old.append((part, i, part.macros[i]))
                    part.macros[i] = Direct(
                        part.macros[i], plan["bits"][i], PROBE[i - len(mask)]
                    )
        if len(old) != 2:
            raise ValueError("Unexpected student graph")
        t = torch.as_tensor(tokens, dtype=torch.long, device=model.device)
        x = {"input_ids": t[None], **common(model)}
        for part in model.parts:
            with resident(part) if part.macros else torch.inference_mode():
                x.update(part(x, set(plan["k8_layers"]), set(plan["v4_layers"])))
        y = x[part.outputs[0]].reshape(1024, -1)[:-1]
        return torch.nn.functional.cross_entropy(
            y, t[1:], reduction="none"
        ).cpu().numpy(), signature(y)
    finally:
        for part, i, base in old:
            part.macros[i] = base


@dataclass
class Frame:
    query: torch.Tensor
    key_fp: torch.Tensor
    value_fp: torch.Tensor
    ki: torch.Tensor
    ks: torch.Tensor
    vi: torch.Tensor
    vs: torch.Tensor
    key: torch.Tensor
    values: dict[int, torch.Tensor]

    @staticmethod
    def build(values: list, kb: int, vb: int) -> Frame:
        q, k, v = split(values)
        ki, ks = fields(k, kb, 42)
        vi, vs = fields(v, vb, 542)
        key = decode(ki, ks, kb)
        restored = {g: decode(vi, vs, vb, g) for g in GAINS}
        if not torch.equal(
            key, codec(k, kb, 42, structured=kb == 8)
        ) or not torch.equal(restored[0], codec(v, vb, 542)):
            raise ValueError("Changed zero-gain codec")
        return Frame(q, fp(k, 42), fp(v, 542), ki, ks, vi, vs, key, restored)

    def diagnostics(self, old: Frame, beta: int) -> torch.Tensor:
        """Per-coordinate codes and per-vector scales. MSE vs own FP16 in rotated frame."""
        return torch.stack(
            [
                *(
                    (x != y).double().mean()
                    for x, y in (
                        (self.ki, old.ki),
                        (self.vi, old.vi),
                        (self.ks, old.ks),
                        (self.vs, old.vs),
                    )
                ),
                (self.key.double() - self.key_fp).square().mean(),
                (self.values[beta].double() - self.value_fp).square().mean(),
            ]
        )


def history(label: str, old: Frame, own: Frame, beta: int) -> tuple:
    if label not in PATHS:
        raise ValueError("Unknown path")
    src = old if label[1] == "0" else own
    return (
        (src.key_fp, src.value_fp) if label[-1] == "f" else (src.key, src.values[beta])
    )


class Replay:
    """One instance per alpha. Only the history supplied to cross changes."""

    def __init__(self, base: Any, bits: list[int], old: Frame | None) -> None:
        self.base = base
        self.bits = bits
        self.old = old
        self.own = None
        self.label = "d1q"
        self.beta = 0

    def __call__(self, values: list, k8: set, v4: set) -> list:
        if self.own is None:
            self.own = Frame.build(values, *self.bits)
        z = self.own
        if self.old is None:
            self.old = z
        current = z.values[self.beta]
        if self.label == "d1q":
            return attention(self.base, z.query, z.key, current, None, 0)
        k, v = history(self.label, self.old, z, self.beta)
        return cross(self.base, z.query, k, v, z.key, current)


def predictions(y: torch.Tensor, ref: tuple, labels: torch.Tensor) -> torch.Tensor:
    """Forward KL and teacher-forced loss. No truncation of vocabulary or targets."""
    log_t, p_t = ref
    log_s = torch.log_softmax(y.float(), -1)
    kl = ((log_t - log_s) * p_t).sum(-1)
    loss = -log_s.gather(1, labels[:, None]).squeeze(-1)
    return torch.stack([kl, loss])


class Tail:
    def __init__(self, blocks: list, head: Any, shared: dict, plan: dict) -> None:
        self.plan = plan
        self.shared = shared
        self.head = head
        self.first, self.last = blocks[-2:]
        self.i = len(blocks) - 2
        self.base = self.first.macros[self.i], self.last.macros[self.i + 1]

    def begin(self, x: torch.Tensor, a: int, old: Frame | None) -> tuple:
        self.first.macros[self.i] = Direct(self.base[0], self.plan["bits"][-2], a)
        h = layer(self.first, x, self.shared, self.plan)
        macro = Replay(self.base[1], self.plan["bits"][-1], old)
        self.last.macros[self.i + 1] = macro
        return h, macro

    def output(
        self, h: torch.Tensor, macro: Replay, b: int, label: str
    ) -> torch.Tensor:
        macro.label, macro.beta = label, b
        return layer(self.last, h, self.shared, self.plan)

    def sweep(
        self, x: torch.Tensor, teacher: torch.Tensor, labels: torch.Tensor, probe: bool
    ) -> dict:
        log_t = torch.log_softmax(teacher.float(), -1)
        ref = (log_t, log_t.exp())
        old = None
        data = {}
        diagnostics = {}
        audit = {}
        for a in (0, -4, -2, 2, 4):
            h, m = self.begin(x, a, old)
            for b in GAINS:
                for path in ("d1q", "d1f", "d0q", "d0f"):
                    if not a and path[1] == "0" and not probe:
                        data[a, b, path] = data[a, b, "d1" + path[-1]]
                        continue
                    out = self.output(h, m, b, path)
                    y = logits(self.head, out)
                    if y.shape != teacher.shape:
                        raise ValueError("Different vocabulary or teacher context")
                    data[a, b, path] = predictions(y, ref, labels)
                    if probe and (a, b) == PROBE and path == "d1q":
                        audit["direct"] = signature(y)
                    del y
                diagnostics[a, b] = m.own.diagnostics(m.old, b)
            if not a:
                old = m.own
        paths = (
            torch.stack([data[a, b, d] for a in GAINS for b in GAINS for d in PATHS])
            .reshape(5, 5, 4, 2, 1023)
            .cpu()
            .numpy()
        )
        diag = (
            torch.stack([diagnostics[a, b] for a in GAINS for b in GAINS])
            .reshape(5, 5, -1)
            .cpu()
            .numpy()
        )
        np.testing.assert_array_equal(paths[2, :, 0::2], paths[2, :, 1::2])
        if diag[2, :, :4].any():
            raise ValueError("Index/scale changed without an upstream intervention")
        return dict(paths=paths, diagnostics=diag, **audit)

    def future(self, x: torch.Tensor, cut: int) -> dict:
        """Keep full vocab logits at sampled earlier queries, and all earlier hidden rows."""
        h, m = self.begin(x, 0, None)
        self.output(h, m, 0, "d1q")
        h, m = self.begin(x, PROBE[0], m.own)
        result = {}
        for path in PATHS:
            out = self.output(h, m, PROBE[1], path)
            axis = next(i for i, n in enumerate(out.shape) if n == 1024)
            result[path] = out.narrow(axis, 0, cut).clone()
            result[path + "_logits"] = logits(self.head, out)[[0, 127, 128, cut - 1]]
        return result
