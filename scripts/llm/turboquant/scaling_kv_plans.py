# SPDX-License-Identifier: BSD-3-Clause
"""Freeze six model-specific Early/DP masks from the measured four-state errors."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from compare_cross_model_budgets import read
from cross_model_plans import _freeze_json
from model_identity import QWEN_SHAPES
from select_mixed_layers import OPTIONS, choose

from qai_hub_models.models.templates.llm.turboquant.cache import TurboQuantKVCache
from qai_hub_models.models.templates.llm.turboquant.config import (
    get_profile,
    mixed_kv_allocation_plan,
)

QUOTAS = {"qwen3_4b": [8, 9, 10], "qwen3_8b": [16, 17, 18]}
EXPERIMENTS = Path(__file__).parent / "experiments"
EARLY_ARCHIVE = EXPERIMENTS / "cross_model_pu_refinement" / "scores.csv"


def build_plans(model_id: str, protocol: dict, scores: dict) -> dict:
    layers, _, _, heads, dim = QWEN_SHAPES[model_id]
    capacity = protocol["context_length"]
    rows = scores["relative_errors"]
    if (
        model_id != scores["model_id"]
        or model_id != protocol["model_id"]
        or protocol["num_layers"] != layers
        or capacity != 1024
        or protocol["k8_counts"] != QUOTAS[model_id]
        or scores["states"] != [list(pair) for pair in OPTIONS]
        or len(rows) != layers
        or any(len(row) != len(OPTIONS) for row in rows)
        or any(not math.isfinite(e) or e < 0 for row in rows for e in row)
    ):
        raise ValueError(
            f"Invalid study identity, quotas, or error matrix for {model_id}"
        )

    plans = {}
    for k in protocol["k8_counts"]:
        v = layers - 2 * k
        early = [(8 if i < k else 4, 4 if i < v else 2) for i in range(layers)]
        for placement, bits in (("early", early), ("dp", choose(rows, k, v))):
            name = f"{placement}_{k:02d}"
            keys = [i for i, (kb, _) in enumerate(bits) if kb == 8]
            values = [i for i, (_, vb) in enumerate(bits) if vb == 4]
            if len(keys) != k or len(values) != v:
                raise ValueError(f"Recovered layer mask violates quotas: {name}")
            plan = mixed_kv_allocation_plan(bits)
            config = get_profile(plan["profile"], layer_plan=plan)
            cache = TurboQuantKVCache(config, layers, heads, dim, capacity)
            memory = cache.memory_report(capacity)
            payload = capacity * heads * dim * layers  # Mean K + V = 8 bits
            scales = capacity * heads * layers * 4  # Two fp16 scales per vector pair
            if (
                memory.packed_payload_bytes != payload
                or memory.norm_bytes != scales
                or memory.allocated_bytes != payload + scales
            ):
                raise ValueError(f"Unexpected allocated KV cache for {name}")
            plans[name] = {
                **plan,
                "plan_id": name,
                "model_id": model_id,
                "num_layers": layers,
                "k8_layers": keys,
                "v4_layers": values,
                "key_average_bits": 4 + 4 * k / layers,
                "value_average_bits": 2 + 2 * v / layers,
                "allocated_cache_bytes": memory.allocated_bytes,
                "packed_payload_bytes": memory.packed_payload_bytes,
                "fp16_scale_bytes": memory.norm_bytes,
                "sum_relative_error": math.fsum(
                    row[OPTIONS.index(pair)]
                    for row, pair in zip(rows, bits, strict=True)
                ),
            }
        if (
            plans[f"dp_{k:02d}"]["sum_relative_error"]
            > plans[f"early_{k:02d}"]["sum_relative_error"] + 1e-12
        ):
            raise ValueError(f"DP objective exceeds the feasible Early mask for k={k}")

    with EARLY_ARCHIVE.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if (
                row["model_id"] != model_id
                or row["split"] != "calibration"
                or row["category"] not in {"anchor", "budget_only"}
            ):
                continue
            keys = json.loads(row["k8_layers"])
            name = f"early_{len(keys):02d}"
            if name in plans and (
                keys != plans[name]["k8_layers"]
                or json.loads(row["v4_layers"]) != plans[name]["v4_layers"]
                or row["config_hash"] != plans[name]["config_hash"]
                or int(row["cache_format_bytes_cl1024"])
                != plans[name]["allocated_cache_bytes"]
            ):
                raise ValueError(f"Existing {model_id}/{name} reference does not match")
    return plans


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", choices=QUOTAS, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    plans = build_plans(
        args.model_id,
        read(args.root / "protocol.json"),
        read(args.root / "relative_scores.json"),
    )
    print(_freeze_json(args.root / "plans.json", plans), flush=True)
