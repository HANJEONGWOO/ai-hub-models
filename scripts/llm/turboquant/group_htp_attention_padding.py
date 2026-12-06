# SPDX-License-Identifier: BSD-3-Clause
"""Paired HTP test of the redundant current-K and zero-probability AV columns."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from group_htp_attention_graph import build
from group_htp_attention_run import run
from group_htp_attention_workflow import wait_file
from local_kv_attention_scores import ARCHIVE


def compare(study: Path, model: str, layer: int) -> dict:
    control = study / "attention_tools" / "padding_control"
    sub = f"layer_{layer:02d}"
    wait_file(study / model / "attention/results" / (sub + "_0_8.json"))
    for rel in [
        "attention_tools/group-probe",
        "attention_tools/group-probe-grid",
        "device",
        f"{model}/data_manifest.json",
        f"{model}/attention/inputs",
        f"{model}/attention/graphs/codec",
    ]:
        link = control / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to((study / rel).resolve(strict=True))
        if not link.samefile(study / rel):
            raise ValueError("Different frozen reference or runtime")
    build(
        control,
        model,
        layer,
        False,
        ARCHIVE / "uniform_k8_baseline_20261020/native",
        True,
    )
    run(control, model, layer)
    path = Path(model) / "attention/results" / (sub + "_0_8.json")
    compact, padded = read(study / path), read(control / path)
    for key in ("states", "qairt_sha256", "model_id", "layer"):
        if compact[key] != padded[key]:
            raise ValueError("Different probe conditions")
    for k in ("group-probe", "codec.bin", "libTurboQuantNative.so", "qkv.raw"):
        if compact["device_sha256"][k] != padded["device_sha256"][k]:
            raise ValueError("Different frozen input or kernel")
    deltas = []
    for a, b in zip(compact["rows"], padded["rows"], strict=True):
        if (
            a["reference_energy"] != b["reference_energy"]
            or a["tokens_sha256"] != b["tokens_sha256"]
        ):
            raise ValueError("FP16 control changed")
        deltas.extend(
            [
                100 * (x - y) / a["reference_energy"]
                for x, y in zip(a["error_sums"], b["error_sums"], strict=True)
            ]
        )
    report = dict(
        model_id=model,
        layer=layer,
        documents=8,
        compared_error_sums=len(deltas),
        compact_result_sha256=digest(study / path),
        padded_result_sha256=digest(control / path),
        max_abs_relative_error_delta_pp=max(map(abs, deltas)),
        identical_sums=sum(d == 0 for d in deltas),
        mean_abs_delta_pp=math.fsum(map(abs, deltas)) / len(deltas),
    )
    _freeze_json(control / model / sub / "comparison.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--layer", type=int, required=True)
    a = p.parse_args()
    print(compare(a.root, a.model, a.layer), flush=True)
