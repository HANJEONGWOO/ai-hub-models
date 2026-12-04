# SPDX-License-Identifier: BSD-3-Clause
"""Freeze and rank the twelve grouped K5/V3 masks using archived attention errors."""

from __future__ import annotations

import argparse
import csv
import math
from itertools import permutations
from pathlib import Path

from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from model_identity import QWEN_SHAPES
from refinement_data import publish
from scaling_kv_report import layer_rows

from qai_hub_models.models.templates.llm.turboquant.cache import TurboQuantKVCache
from qai_hub_models.models.templates.llm.turboquant.config import (
    get_profile,
    mixed_kv_allocation_plan,
)

EXPERIMENTS = Path(__file__).resolve().parent / "experiments"
PROTOCOL = EXPERIMENTS / "group_kv_scaling/protocol.json"


def verified_layers(prior: Path, model_id: str) -> list[dict]:
    scores = read(prior / "relative_scores.json")
    data = read(prior / "data_identity.json")
    expected_sha = read(PROTOCOL)["calibration_score_sha256"][model_id]
    if (
        digest(prior / "relative_scores.json") != expected_sha
        or scores["model_id"] != model_id
        or data["model_id"] != model_id
        or scores["scoring_identity"]
        != digest(prior / "relative_scoring_identity.json")
        or scores["reference_passes"] != 8
    ):
        raise ValueError("Archived attention calibration identity mismatch")
    rows = layer_rows(prior, data["windows"]["calibration"], scores, 36)
    table = EXPERIMENTS / "adjacent_kv_scaling" / model_id / "layer_scores.csv"
    with table.open(newline="") as f:
        for archived, raw in zip(csv.DictReader(f), rows, strict=True):
            if any(
                archived[k] != v if k == "model_id" else float(archived[k]) != v
                for k, v in raw.items()
            ):
                raise ValueError(f"{table} differs from the verified document sums")
    return rows


def freeze(model_id: str, root: Path, prior: Path) -> dict:
    protocol = read(PROTOCOL)
    publish(root / "protocol.json", PROTOCOL.read_bytes())
    rows = verified_layers(prior, model_id)
    layers, _, _, heads, dim = QWEN_SHAPES[model_id]
    size, capacity = protocol["group_size"], protocol["context_length"]
    if layers != protocol["num_layers"] or 4 * size != layers:
        raise ValueError(f"Unexpected shape for {model_id}")
    lookup = {
        (row["layer"], row["k_bits"], row["v_bits"]): row["relative_error"]
        for row in rows
    }
    roster = tuple(tuple(pair) for pair in protocol["group_states"])
    plans = {}
    for states in sorted(set(permutations(roster))):
        name = f"H{states.index((8, 4)) + 1}_M{states.index((4, 4)) + 1}"
        bits = [pair for pair in states for _ in range(size)]
        plan = mixed_kv_allocation_plan(bits)
        keys = [i for i, (k, _) in enumerate(bits) if k == 8]
        values = [i for i, (_, v) in enumerate(bits) if v == 4]
        local = (
            100 * math.fsum(lookup[i, k, v] for i, (k, v) in enumerate(bits)) / layers
        )
        config = get_profile(plan["profile"], layer_plan=plan)
        mem = TurboQuantKVCache(config, layers, heads, dim, capacity).memory_report(
            capacity
        )
        if (
            len(keys),
            len(values),
            mem.packed_payload_bytes,
            mem.norm_bytes,
            mem.allocated_bytes,
        ) != (9, 18, 37_748_736, 1_179_648, 38_928_384):
            raise ValueError(
                f"Unexpected bit budget or actual storage for {model_id}/{name}"
            )
        plans[name] = {
            **plan,
            "model_id": model_id,
            "plan_id": name,
            "num_layers": layers,
            "group_states": states,
            "k8_layers": keys,
            "v4_layers": values,
            "key_average_bits": 5,
            "value_average_bits": 3,
            "local_error_pct": local,
            "allocated_cache_bytes": mem.allocated_bytes,
            "packed_payload_bytes": mem.packed_payload_bytes,
            "fp16_scale_bytes": mem.norm_bytes,
        }
    if len({p["config_hash"] for p in plans.values()}) != 12:
        raise ValueError("Expected twelve distinct deployment masks")
    with (EXPERIMENTS / "cross_model_pu_budget/offline_scores.csv").open() as f:
        early = next(
            row
            for row in csv.DictReader(f)
            if row["model_id"] == model_id and row["plan_id"] == "k5_v3_early"
        )
    if plans["H1_M2"]["config_hash"] != early["config_hash"]:
        raise ValueError("Early config has changed")
    ranking = sorted(
        plans, key=lambda n: (plans[n]["local_error_pct"], n != protocol["early"], n)
    )
    _freeze_json(
        root / "local_comparison.json",
        {
            "selected": ranking[0],
            "ranking": ranking,
            "local_error_pct": {n: plans[n]["local_error_pct"] for n in ranking},
        },
    )
    _freeze_json(root / "plans.json", plans)
    return plans


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True, choices=("qwen3_4b", "qwen3_8b"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument(
        "--prior",
        required=True,
        type=Path,
        help="archived model-specific adjacent scaling directory",
    )
    args = parser.parse_args()
    freeze(args.model_id, args.root, args.prior)
    print(
        args.model_id,
        read(args.root / "local_comparison.json")["selected"],
        digest(args.root / "plans.json"),
    )
