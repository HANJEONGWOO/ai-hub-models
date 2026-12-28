# SPDX-License-Identifier: BSD-3-Clause
"""Stage the archived Llama W4A16 replay for decoder-only V calibration."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from adjacent_kv_inputs import checked
from allocation_offline_model import Part
from compare_cross_model_budgets import digest, read
from dp_placement_common import tokens
from dp_placement_llama import RADIUS, SOURCE
from llama_kv_attention import CONTEXT, SHAPES, LlamaReplay, graph_part, inputs
from llama_kv_report import verified_percentages
from llama_radius_evaluate import PRIOR, REPORT, verify
from llama_radius_model import reference_identity
from transformers import LlamaConfig

from qai_hub_models.models.templates.llama3.model import RopeEmbedding


def datasets(mid: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Read only the archived token windows, in their original document order."""
    source = SOURCE / mid
    placement = read(REPORT.parent / "dp_placement_gpu/manifest.json")[mid]
    checked(RADIUS / "data_manifest.json", placement["windows_sha256"])
    manifest = read(RADIUS / "data_manifest.json")
    checked(source / "data_manifest.json", manifest["calibration_manifest_sha256"][mid])
    calibration = read(source / "data_manifest.json")["windows"]["calibration"]
    windows = manifest["windows"]
    sets = (calibration, windows["validation"], windows["test"])
    if any(len(group) != 8 for group in sets) or any(
        len({doc[key] for group in sets for doc in group}) != 24
        for key in ("document_sha256", "tokens_sha256")
    ):
        raise ValueError("Missing or overlapping Llama document sets")
    layers, heads, _, _ = SHAPES[mid]
    checked(
        source / "relative_scores.json", digest(PRIOR / mid / "relative_scores.json")
    )
    # Reconcile calibration input hashes and per-layer SSE with the frozen totals.
    verified_percentages(source, layers, heads)
    docs = {}
    for doc in calibration:
        name = doc["file"]
        data = np.fromfile(source / "assets" / name, dtype="<i4")
        if name in docs or doc["tokens"] != CONTEXT or data.shape != (CONTEXT,):
            raise ValueError(f"Invalid Llama calibration window {name}")
        docs[name] = data
    return docs, tokens(RADIUS / "assets", windows["test"])


@torch.inference_mode()
def load(mid: str, wait: Callable[[], None]) -> tuple[LlamaReplay, dict]:
    """Keep LlamaAttention's calibrated raw QK and post-division score grids."""
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = SOURCE / mid
    reference = reference_identity(source, PRIOR / mid)
    placement = read(REPORT.parent / "dp_placement_gpu/manifest.json")[mid]
    checked(RADIUS / mid / "scoring_identity.json", placement["source_sha256"])
    checked(REPORT / mid / "scoring_identity.json", placement["source_sha256"])
    checked(source / "split/split_manifest.json", reference["split_manifest_sha256"])
    print(mid, "verifying W4A16 graph and external weights", flush=True)
    arch, config, paths, _ = inputs(source, mid)
    if arch != reference["architecture"]:
        raise ValueError("Llama architecture differs from calibration")
    rope = RopeEmbedding(128, CONTEXT, LlamaConfig.from_pretrained(config.parent))
    angles = torch.stack((rope.cos, rope.sin)).reshape(2, CONTEXT, 64).float()
    if hashlib.sha256(angles.numpy().tobytes()).hexdigest() != reference["rope_sha256"]:
        raise ValueError("Llama RoPE differs from calibration")
    layers, heads, _, _ = SHAPES[mid]
    parts = []
    with TemporaryDirectory(prefix="llama-v-centroids-") as temp:
        for src in paths:
            print(mid, "staging", src.stem, flush=True)
            graph, macros = graph_part(src, Path(temp), Path(temp) / "replay", heads)
            part = Part(graph, "cpu", stream_weights=len(parts) >= 3)
            part.macros = {m.layer: m for m in macros}
            parts.append(part)
    if [i for part in parts for i in part.macros] != list(range(layers)):
        raise ValueError("Missing or unordered Llama layers")
    # verify() queries the CUDA runtime. Defer that call until the GPU is free.
    print(mid, "CPU staging complete", flush=True)
    wait()
    _, _, identity = verify(RADIUS, mid, source, reference)
    identity["protocol"]["controls"] = list(identity["protocol"]["controls"])
    if identity != read(REPORT / mid / "scoring_identity.json"):
        raise ValueError("Runtime differs from the Llama NLL baseline")
    for part in parts:
        part.to("cuda")
    return LlamaReplay(parts, angles.cuda()), identity
