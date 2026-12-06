# SPDX-License-Identifier: BSD-3-Clause
"""Freeze calibrated, error-ranked K5/V3 layer tiers and the budget-matched Early control."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from model_identity import QWEN_SHAPES
from refinement_data import ARCHIVE, publish
from report_local_kv_scores import export_csv

from qai_hub_models.models.templates.llm.turboquant.cache import TurboQuantKVCache
from qai_hub_models.models.templates.llm.turboquant.config import (
    get_profile,
    mixed_kv_allocation_plan,
)

REPORT = Path(__file__).parent / "experiments/ranked_kv_gpu"


def prepare(root: Path, archive: Path, output: Path) -> None:
    protocol = read(REPORT / "protocol.json")
    publish(root / "protocol.json", (REPORT / "protocol.json").read_bytes())
    calibration = archive / protocol["calibration_study"]
    evaluation = archive / protocol["evaluation_study"]
    scores_path = calibration / "relative_scores.json"
    manifest = evaluation / "data_manifest.json"
    for path, name in [
        (scores_path, "relative_scores_sha256"),
        (calibration / "data_manifest.json", "calibration_manifest_sha256"),
        (manifest, "evaluation_manifest_sha256"),
    ]:
        if digest(path) != protocol[name]:
            raise ValueError(f"Input checksum mismatch: {path}")
    raw = read(scores_path)
    model = protocol["model"]
    n, _, _, heads, dim = QWEN_SHAPES[model]
    tiers = protocol["tiers"]
    docs = read(calibration / "data_manifest.json")["windows"]["calibration"]
    held = read(manifest)["windows"]
    if (
        raw["reference_passes"] != len(docs)
        or len(raw["relative_errors"]) != n
        or raw["scoring_identity"]
        != digest(calibration / "relative_scoring_identity.json")
        or not all(
            len(split) == 8 for split in (docs, held["validation"], held["test"])
        )
        or len(
            {d["document_sha256"] for d in [*docs, *held["validation"], *held["test"]]}
        )
        != 24
    ):
        raise ValueError("Unexpected calibration trajectory or overlapping documents")
    for d in docs:
        path = calibration / "calibration" / Path(d["file"]).with_suffix(".json")
        if (
            digest(path) != raw["documents_sha256"][d["file"]]
            or read(path)["tokens_sha256"] != d["tokens_sha256"]
            or digest(calibration / "assets" / d["file"]) != d["tokens_sha256"]
        ):
            raise ValueError(f"Unmatched calibration document: {path}")
    for d in held["validation"] + held["test"]:
        path = evaluation / "assets" / d["file"]
        if (
            digest(path) != d["tokens_sha256"]
            or path.stat().st_size != 4096
            or d["scored_tokens"] != 1023
        ):
            raise ValueError(f"Unmatched evaluation document: {path}")
        publish(root / "assets" / path.name, path.read_bytes())
    publish(root / "data_manifest.json", manifest.read_bytes())

    cost = [
        {name: 100 * layer[raw["states"].index(pair)] for name, pair in tiers.items()}
        for layer in raw["relative_errors"]
    ]
    if any(not math.isfinite(e) or e < 0 for layer in cost for e in layer.values()):
        raise ValueError("Invalid local calibration error")
    order = sorted(range(n), key=lambda i: (-cost[i]["low"], i))
    rows = []
    plans = {}
    for name, layers in (("early", range(n)), ("ranked", order)):
        depth_tiers = ["low"] * n
        for i in layers[: n // 4]:
            depth_tiers[i] = "high"
        for i in layers[n // 4 : n // 2]:
            depth_tiers[i] = "medium"
        bits = [tiers[t] for t in depth_tiers]
        plan = mixed_kv_allocation_plan(bits)
        cache = TurboQuantKVCache(
            get_profile(plan["profile"], layer_plan=plan),
            n,
            heads,
            dim,
            protocol["context_length"],
        )
        mem = cache.memory_report(protocol["context_length"])
        plans[name] = {
            **plan,
            "plan_id": name,
            "model_id": model,
            "num_layers": n,
            "tiers": depth_tiers,
            "k8_layers": [i for i, (k, _) in enumerate(bits) if k == 8],
            "v4_layers": [i for i, (_, v) in enumerate(bits) if v == 4],
            "key_average_bits": sum(k for k, _ in bits) / n,
            "value_average_bits": sum(v for _, v in bits) / n,
            "allocated_cache_bytes": mem.allocated_bytes,
            "packed_payload_bytes": mem.packed_payload_bytes,
            "norm_bytes": mem.norm_bytes,
            "local_error_pct": math.fsum(cost[i][t] for i, t in enumerate(depth_tiers))
            / n,
        }
    if plans["early"]["config_hash"] != protocol["early_config_sha256"] or any(
        (p["key_average_bits"], p["value_average_bits"], p["allocated_cache_bytes"])
        != (5, 3, 30_277_632)
        for p in plans.values()
    ):
        raise ValueError("Early identity or K5/V3 storage changed")
    for rank, i in enumerate(order, 1):
        a, b = plans["early"]["tiers"][i], plans["ranked"]["tiers"][i]
        rows.append(
            dict(
                layer=i,
                rank=rank,
                early_tier=a,
                ranked_tier=b,
                low_error_pct=cost[i]["low"],
                medium_error_pct=cost[i]["medium"],
                high_error_pct=cost[i]["high"],
                early_error_pct=cost[i][a],
                ranked_error_pct=cost[i][b],
            )
        )
    _freeze_json(root / "plans.json", plans)
    _freeze_json(output / "plans.json", plans)
    export_csv(output / "layers.csv", rows)
    for key, p in plans.items():
        print(key, p["config_hash"], p["local_error_pct"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=REPORT)
    a = parser.parse_args()
    prepare(a.root, a.archive, a.output)
