# SPDX-License-Identifier: BSD-3-Clause
"""Verify the group error table and freeze the three Qwen3-1.7B candidates."""

from __future__ import annotations

import argparse
import csv
import json
import math
from itertools import permutations
from pathlib import Path

from cross_model_plans import _freeze_json
from model_identity import QWEN_SHAPES, sha256_file
from refinement_data import publish

from qai_hub_models.models.templates.llm.turboquant.cache import TurboQuantKVCache
from qai_hub_models.models.templates.llm.turboquant.config import (
    get_profile,
    mixed_kv_allocation_plan,
)

EXPERIMENTS = Path(__file__).resolve().parent / "experiments"
PROTOCOL = EXPERIMENTS / "group_kv_budget/protocol.json"
GROUP_SCORES = EXPERIMENTS / "relative_kv/attention_by_depth/groups.csv"


def group_errors(prior: Path, protocol: dict) -> list[dict]:
    scores_path = prior / "relative_scores.json"
    if (
        sha256_file(GROUP_SCORES) != protocol["group_scores_sha256"]
        or sha256_file(scores_path) != protocol["prior_relative_scores_sha256"]
    ):
        raise ValueError("The calibration table or raw relative-error summary changed")
    raw = json.loads(scores_path.read_bytes())
    n, size = protocol["num_groups"], protocol["group_size"]
    with GROUP_SCORES.open(newline="") as stream:
        depth = list(csv.DictReader(stream))
    errors = []
    for i in range(n):
        row = depth[i]
        start, stop = i * size, (i + 1) * size
        if (int(row["first_layer"]), int(row["last_layer"])) != (start, stop - 1):
            raise ValueError(f"Unexpected layer range in calibration group {i}")
        measured = {}
        for j, (k, v) in enumerate(raw["states"]):
            value = float(row[f"k{k}v{v}_mean_pct"])
            recovered = (
                math.fsum(
                    layer[j] * 100 for layer in raw["relative_errors"][start:stop]
                )
                / size
            )
            if not math.isclose(recovered, value, rel_tol=1e-14, abs_tol=1e-14):
                raise ValueError(f"Calibration mismatch in group {i}, K{k}/V{v}")
            measured[k, v] = value
        errors.append(measured)
    return errors


def freeze(root: Path, prior: Path) -> dict:
    publish(root / "protocol.json", PROTOCOL.read_bytes())
    protocol = json.loads(PROTOCOL.read_bytes())
    errors = group_errors(prior, protocol)
    rankings = {}
    for budget, roster in protocol["group_states"].items():
        ranked = []
        for states in set(permutations(map(tuple, roster))):
            local_error = math.fsum(
                group[state] for group, state in zip(errors, states, strict=True)
            ) / len(states)
            ranked.append({"group_states": states, "local_error_pct": local_error})
        rankings[budget] = sorted(
            ranked, key=lambda r: (r["local_error_pct"], r["group_states"])
        )
    if {k: len(v) for k, v in rankings.items()} != {"K5/V3": 12, "K6/V2": 6}:
        raise ValueError("Unexpected group search space")
    _freeze_json(root / "local_comparison.json", rankings)
    group_masks = protocol["group_masks"]
    model = protocol["model"]
    layers, _, _, heads, dim = QWEN_SHAPES[model]
    capacity = protocol["context_length"]
    plans = {}
    for name, budget in (("A", "K5/V3"), ("B", "K5/V3"), ("C", "K6/V2")):
        states = tuple(map(tuple, group_masks[name]))
        matches = [r for r in rankings[budget] if r["group_states"] == states]
        if len(matches) != 1 or (name != "A" and rankings[budget][0] != matches[0]):
            raise ValueError(f"Frozen mask {name} disagrees with calibration")
        bits = [pair for pair in states for _ in range(protocol["group_size"])]
        plan = mixed_kv_allocation_plan(bits)
        config = get_profile(plan["profile"], layer_plan=plan)
        cache = TurboQuantKVCache(config, layers, heads, dim, capacity)
        report = cache.memory_report(capacity)
        if report.allocated_bytes != protocol["allocated_cache_bytes"]:
            raise ValueError(f"Cache allocation differs for {name}: {report}")
        plans[name] = {
            **plan,
            **matches[0],
            "plan_id": name,
            "model_id": model,
            "num_layers": layers,
            "key_average_bits": sum(k for k, _ in bits) / layers,
            "value_average_bits": sum(v for _, v in bits) / layers,
            "k8_layers": [i for i, (k, _) in enumerate(bits) if k == 8],
            "v4_layers": [i for i, (_, v) in enumerate(bits) if v == 4],
            "allocated_cache_bytes": report.allocated_bytes,
            "packed_payload_bytes": report.packed_payload_bytes,
            "norm_bytes": report.norm_bytes,
        }
    with (EXPERIMENTS / "cross_model_pu_budget/offline_scores.csv").open() as stream:
        previous = {
            row["plan_id"]: row["config_hash"]
            for row in csv.DictReader(stream)
            if row["model_id"] == model
        }
    for name, prior_id in (("A", "k5_v3_early"), ("C", "k6_v2_early")):
        if plans[name]["config_hash"] != previous[prior_id]:
            raise ValueError(f"Plan {name} disagrees with historical Early mask")
    _freeze_json(root / "plans.json", plans)
    return plans


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--prior", type=Path, help="original four-state study archive")
    args = parser.parse_args()
    for key, plan in freeze(
        args.root, args.prior or args.root.parent / "relative_kv_20261124"
    ).items():
        print(
            key,
            plan["local_error_pct"],
            plan["config_hash"],
            plan["allocated_cache_bytes"],
        )
