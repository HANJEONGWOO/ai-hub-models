# SPDX-License-Identifier: BSD-3-Clause
"""Propagate one selected Llama KV state per layer through the W4A16 graph."""

from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from allocation_offline_model import Part, codec, rotation, rounded
from compare_cross_model_budgets import digest, read
from llama_kv_attention import (
    AR,
    CONTEXT,
    SHAPES,
    LlamaAttention,
    LlamaReplay,
    graph_part,
    inputs,
)
from transformers import LlamaConfig

from qai_hub_models.models.templates.llama3.model import RopeEmbedding


class SelectedAttention:
    """Use calibrated Llama raw and scaled score grids and the original tile order."""

    def __init__(self, base: LlamaAttention, check: bool) -> None:
        self.base = base
        self.check = check
        self.calls = 0
        self.state = (0, 0)
        self.max_abs = None

    def __call__(
        self,
        tensors: list[torch.Tensor],
        layers: set[int],
        v4_layers: set[int] | None = None,
    ) -> list[torch.Tensor]:
        layer = self.base.layer
        kb = 8 if layer in layers else 4
        vb = 4 if v4_layers and layer in v4_layers else 2
        self.state = kb, vb
        self.calls += 1
        q = rounded(torch.cat(tensors[:-2], 0).squeeze(1))
        k = tensors[-2].squeeze(1).transpose(1, 2).float()
        v = tensors[-1].squeeze(1).float()
        if (
            k.shape != (8, CONTEXT, 128)
            or v.shape != k.shape
            or q.shape != (len(self.base.outputs), CONTEXT, 128)
        ):
            raise ValueError(f"Unexpected Llama QKV geometry in layer {layer}")
        groups = q.shape[0] // k.shape[0]
        qr = rounded(q @ rotation(42, self.base.device).T)
        kr = codec(k, kb, 42, structured=kb == 8).repeat_interleave(groups, 0)
        vr = codec(v, vb, 542).repeat_interleave(groups, 0)
        chunks = []
        for start in range(0, CONTEXT, AR):
            end = start + AR
            pad = CONTEXT - end
            prob = self.base.probabilities(qr, kr, start, end)
            total = None
            for off in range(0, CONTEXT, 256):
                first, last = max(0, off - pad), max(0, off + 256 - pad)
                partial = (
                    rounded(prob[:, :, pad + first : pad + last] @ vr[:, first:last])
                    if first < last
                    else torch.zeros_like(q[:, start:end])
                )
                total = partial if total is None else rounded(total + partial)
            chunks.append(rounded(total @ rotation(542, self.base.device)))
        output = torch.cat(chunks, 1)
        if self.check:
            # Compare on the *same* input as the independent four-state replay.
            expected = self.base.local_av(q, k, v)[kb, vb]
            self.max_abs = float((expected - output).abs().max())
            if self.max_abs != 0:
                raise ValueError(f"Attention replay mismatch: {layer}, {self.max_abs}")
            self.check = False
        return list(output.unsqueeze(1).split(1, 0))


@torch.inference_mode()
def load_model(
    source: Path, model_id: str, reference: dict
) -> tuple[LlamaReplay, list[SelectedAttention]]:
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"{model_id} verifying original W4A16 export", flush=True)
    arch, config, paths, _ = inputs(source, model_id)
    if (
        reference["architecture"] != arch
        or digest(source / "split/split_manifest.json")
        != reference["split_manifest_sha256"]
    ):
        raise ValueError("Llama split identity changed")
    rope = RopeEmbedding(128, CONTEXT, LlamaConfig.from_pretrained(config.parent))
    angles = torch.stack((rope.cos, rope.sin)).reshape(2, CONTEXT, 64).float()
    if hashlib.sha256(angles.numpy().tobytes()).hexdigest() != reference["rope_sha256"]:
        raise ValueError("RoPE differs from calibration")
    layers, heads, _, _ = SHAPES[model_id]
    taps = {0, layers // 2, layers - 1}
    parts, macros = [], []
    with TemporaryDirectory(prefix="llama-radius-") as temp:
        for src in paths:
            print(f"{model_id} loading {src.stem}", flush=True)
            graph, originals = graph_part(src, Path(temp), Path(temp) / "replay", heads)
            # Freeze arithmetic on CPU before moving weights. Stream later shards
            # when the full FP32 replay would exceed the GPU's memory.
            part = Part(graph, "cpu", stream_weights=len(parts) >= 3)
            part.macros = {m.layer: m for m in originals}
            part.to("cuda")
            part.macros = {
                m.layer: SelectedAttention(m, m.layer in taps) for m in originals
            }
            macros.extend(part.macros.values())
            parts.append(part)
    if [m.base.layer for m in macros] != list(range(layers)):
        raise ValueError("Missing or unordered Llama layers")
    return LlamaReplay(parts, angles.cuda()), macros


def reference_identity(source: Path, published: Path) -> dict:
    from qai_hub_models.models.templates.llm.turboquant import fp16_attention

    name = "relative_scoring_identity.json"
    if digest(source / name) != digest(published / name):
        raise ValueError("Unrecognized calibration source")
    identity = read(source / name)
    for filename, sha in identity["scripts_sha256"].items():
        path = Path(__file__).with_name(filename)
        if not path.exists():
            path = Path(fp16_attention.__file__).with_name(filename)
        if digest(path) != sha:
            raise ValueError(f"Calibration code was changed: {path}")
    return identity
