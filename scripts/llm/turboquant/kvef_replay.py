# SPDX-License-Identifier: BSD-3-Clause
"""W4A16 teacher forcing for frozen KVEF configurations, no allocation search."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from allocation_offline_model import codec, rotation, rounded
from dp_sweep_replay import replay, resident
from kvef_calibration import combine, counts, fit, statistics
from kvef_codec import METHODS, encode
from kvef_metrics import compute
from local_kv_attention_scores import ReferenceAttention
from placement_centroid_attention import probabilities, tiled_output
from tree_replay import fragments


class Feedback:
    """Collect on a baseline trajectory or score a specific V-only intervention."""

    def __init__(self, base: Any, bits: list[int]) -> None:
        self.base = base
        self.kb, self.vb = bits
        self.layer = base.layer
        self.method = "calibration"
        self.probabilities = ReferenceAttention.probabilities.__get__(base)
        self.records = []
        self.hist = []
        self.sample = None
        self.params = {}

    def __call__(self, tensors: list, k8: set[int], v4: set[int] | None = None) -> list:
        if (self.kb, self.vb) != (
            8 if self.layer in k8 else 4,
            4 if v4 and self.layer in v4 else 2,
        ):
            raise ValueError("Frozen allocation changed")
        q = torch.cat(tensors[:-2], 0).squeeze(1).float()
        k, v = (x.squeeze(1).float() for x in tensors[-2:])
        if v.shape != (8, 1024, 128) or k.shape != v.shape:
            raise ValueError("Unexpected K/V shape")
        key = codec(k, self.kb, 42, structured=self.kb == 8)
        p = probabilities(self, q, key)
        method = self.method
        if method == "calibration":
            self.records.append(statistics(p, key))
            method = "baseline"
        elif method == "all":
            self.hist.append(counts(key)[1])
        elif method == "zero" and self.sample is None:
            self.sample = (v.clone(), key.clone(), self.vb)
        decoded = encode(v, self.vb, key, method, self.params)
        out = tiled_output(p, decoded, rotation(542, self.base.device))
        return list(out.unsqueeze(1).split(1, 0))


def attach(model: Any, plan: dict) -> dict:
    result = {}
    for part in model.parts:
        for i, original in part.macros.items():
            tap = Feedback(original, plan["bits"][i])
            part.macros[i] = tap
            result[i] = tap
    if list(result) != list(range(len(plan["bits"]))):
        raise ValueError("Incomplete layer coverage")
    return result


def run_docs(model: Any, plan: dict, docs: dict) -> list:
    result = dict(replay(model, {"ctf": plan}, docs, [("ctf", f) for f in docs]))
    return [result["ctf", f]["nll_sum"] for f in docs]


def calibrate(model: Any, plan: dict, docs: dict, taps: dict) -> tuple:
    trajectory = run_docs(model, plan, docs)
    rows = []
    for i, tap in taps.items():
        packed = combine(tap.records)
        rows.append({**packed, **fit(packed, i)})
        tap.records.clear()
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}, trajectory


def parameters(arrays: dict) -> dict:
    return {
        i: {
            k: torch.as_tensor(arrays[k][i], device="cuda")
            for k in ("global", "gamma", "shuffled")
        }
        for i in range(len(arrays["gamma"]))
    }


@torch.inference_mode()
def score(model: Any, plan: dict, docs: dict, taps: dict) -> tuple:
    """Independent states for each method and document, sharing only the embedding."""
    blocks, head = fragments(model)
    methods = ("zero", *METHODS[1:])
    ids = {
        f: torch.as_tensor(t, dtype=torch.long, device=model.device)
        for f, t in docs.items()
    }
    common = {
        "position_ids_cos": model.rope[0][None, None],
        "position_ids_sin": model.rope[1][None, None],
    }
    emb = model.parts[0]
    states = {}
    for f, t in ids.items():
        x = emb({"input_ids": t[None]}, set())[emb.outputs[0]]
        for method in methods:
            states[method, f] = x
    k8, v4 = set(plan["k8_layers"]), set(plan["v4_layers"])
    start = time.monotonic()
    hist = []
    for i, b in enumerate(blocks):
        tap = taps[i]
        tap.hist.clear()
        (source,) = b.inputs - common.keys()
        with resident(b):
            if b.streamed_weights:
                raise ValueError("Unable to stage one layer")
            for method in methods:
                tap.method = method
                for f in docs:
                    states[method, f] = b(
                        {source: states[method, f], **common}, k8, v4
                    )[b.outputs[0]]
        if len(tap.hist) != len(docs):
            raise ValueError("Missing KVEF-All histogram")
        hist.append(torch.stack(tap.hist).sum(0).cpu().numpy())
        if i == 0 or (i + 1) % 4 == 0:
            print(
                "scored layer",
                i + 1,
                len(blocks),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    (source,) = head.inputs
    losses = {}
    with resident(head):
        for method in methods:
            per_doc = []
            for f, t in ids.items():
                y = head({source: states.pop((method, f))}, set())[
                    head.outputs[0]
                ].reshape(1024, -1)[:-1]
                per_doc.append(
                    F.cross_entropy(y, t[1:], reduction="none").cpu().numpy()
                )
                del y
            losses[method] = np.stack(per_doc)
    return losses, np.stack(hist)


class Local:
    """All V variants see the same FP16-KV W4A16 inputs, quantized K and A."""

    def __init__(self, base: Any, bits: list, params: dict) -> None:
        self.base = base
        self.layer = base.layer
        self.kb, self.vb = bits
        self.params = params
        self.metrics = []

    def __call__(self, tensors: list, k8: set[int], v4: set[int] | None = None) -> list:
        if (self.kb, self.vb) != (
            8 if self.layer in k8 else 4,
            4 if v4 and self.layer in v4 else 2,
        ):
            raise ValueError("Frozen allocation changed")
        q = torch.cat(tensors[:-2], 0).squeeze(1).float()
        k = tensors[-2].squeeze(1).transpose(1, 2).float()
        v = tensors[-1].squeeze(1).float()
        groups = q.shape[0] // 8
        # The larger Qwen graph scales the reference K and the quantized path's Q.
        divide = hasattr(self.base, "divisor")
        q_ref = rounded(q) if divide else q
        kr = rounded(k / float(np.float16(self.base.divisor))) if divide else k
        ref = self.base.reference_av(
            q_ref, kr.repeat_interleave(groups, 0), v.repeat_interleave(groups, 0)
        )
        scaled = rounded(q / self.base.divisor) if divide else q
        qr = rounded(scaled @ rotation(42, self.base.device).T)
        key = codec(k, self.kb, 42, structured=self.kb == 8)
        p = probabilities(self.base, qr, key)
        self.metrics.append(compute(self.base, p, ref, v, self.vb, key, self.params))
        return list(ref.unsqueeze(1).split(1, 0))


def diagnostics(model: Any, plan: dict, docs: dict, params: dict) -> tuple:
    local = {}
    for part in model.parts:
        for i, base in part.macros.items():
            local[i] = part.macros[i] = Local(base, plan["bits"][i], params[i])
    reference = run_docs(model, plan, docs)
    fields = list(local[0].metrics[0]["baseline"])
    summaries = []
    for i in range(len(plan["bits"])):
        if len(local[i].metrics) != len(docs):
            raise ValueError("Incomplete diagnostics")
        rows = [
            torch.stack([torch.stack([doc[m][k] for k in fields], 1) for m in METHODS])
            for doc in local[i].metrics
        ]
        summaries.append(torch.stack(rows).cpu().numpy())
    return dict(values=np.stack(summaries)), fields, reference
