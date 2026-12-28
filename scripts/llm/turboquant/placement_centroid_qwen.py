# SPDX-License-Identifier: BSD-3-Clause
"""Load the archived W4A16 Qwen graphs with access to unscaled Q and current K/V."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from adjacent_kv_inputs import checked
from allocation_offline_model import Model
from compare_cross_model_budgets import digest, read, sources
from dp_placement_common import tokens
from dp_placement_inputs import ARCHIVE, DATA, DP
from scaling_kv_attention import ScaledAttention, graph_specs, identity

PRIOR = ARCHIVE / "relative_kv_20261124"
SOURCES = ARCHIVE / "adjacent_kv_scaling_20261124"


def datasets(mid: str) -> tuple[dict, dict]:
    windows = read(DP / mid / "windows.json")
    return tokens(PRIOR / "assets", windows["calibration"]), tokens(
        DATA / mid / "assets", windows["test"]
    )


@torch.inference_mode()
def load(mid: str, wait: Callable[[], None], *, reference_only: bool = False) -> tuple:
    root = SOURCES / mid
    meta = read(DP / mid / "calibration_identity.json")
    checked(root / "relative_scores.json", meta["calibration_scores_sha256"])
    # Reconstruct the graph identity in a temporary directory, without modifying any prior files.
    with TemporaryDirectory(prefix="centroid-graph-") as td:
        tmp = Path(td)
        for name in ("data_identity.json", "protocol.json"):
            (tmp / name).symlink_to(root / name)
        docs, sha, names, arch = identity(tmp, PRIOR, ARCHIVE, mid)
        if (
            sha != digest(root / "relative_scoring_identity.json")
            or docs != read(DP / mid / "windows.json")["calibration"]
        ):
            raise ValueError("Qwen graph or calibration changed")
        graphs, assets, split = sources(ARCHIVE, mid)
        specs = [
            graph_specs(split.parent / "fp16" / name, graphs / name, tmp / name, arch)
            for name in names
        ]
        if not reference_only:
            model = Model(
                tmp,
                assets,
                "cpu",
                split_dir=split,
                stream_parts=True,
                stream_weights=True,
            )
    wait()
    metadata = dict(reference_sha256=sha, architecture=arch)
    reference = []
    for group in specs:
        macros = {}
        for layer, ins, outs, grids, divisor in group:
            macro = ScaledAttention(layer, ins, outs, grids, "cuda")
            macro.divisor = divisor
            macros[layer] = macro
        reference.append(macros)
    if reference_only:
        # NLL replay checks the original grids without a second copy of the weights.
        return [b for group in reference for b in group.values()], metadata
    for part, macros in zip(model.parts[1:], reference, strict=True):
        part.macros.update(macros)
    model.device = "cuda"
    model.rope = model.rope.cuda()
    for part in model.parts:
        part.to("cuda")
    model.stream_parts = False
    return model, metadata
