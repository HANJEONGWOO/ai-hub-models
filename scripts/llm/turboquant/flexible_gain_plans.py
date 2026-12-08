# SPDX-License-Identifier: BSD-3-Clause
"""Freeze Early, fixed-quota and flexible-quota masks before full-model scoring."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from adjacent_kv_inputs import checked
from compare_cross_model_budgets import read
from cross_model_plans import _freeze_json
from gain_kv_plans import REPORT as PRIOR_REPORT
from gain_kv_plans import calibration_costs
from model_identity import QWEN_SHAPES
from refinement_data import ARCHIVE, publish
from select_mixed_layers import OPTIONS, choose

from qai_hub_models.models.templates.llm.turboquant.cache import TurboQuantKVCache
from qai_hub_models.models.templates.llm.turboquant.config import (
    get_profile,
    mixed_kv_allocation_plan,
)

REPORT = PRIOR_REPORT.parent / "flexible_gain_kv_gpu"
SOURCE = "gain_kv_20261206"
PRIOR_PROTOCOL_HASH = "aeb1ec0ab983c4ffd8359d7756380fbfc1a8cdb367eae31b5806470fc735319a"
PRIOR_PLAN_HASHES = {
    "qwen3_1_7b": "b651febf952f9897b97f8d4798993e0fea03e4c6de4fb20dfc7cb2f7394c65ed",
    "qwen3_4b": "f41956bd11c4fcb0dd8a426aa38715c138fb474c744f4d8f4cd8419fe4554d97",
    "qwen3_8b": "7762cd0c4c58d7d6eeba490c0a6212640e63e4f76b1b187b2b04ced73cbed135",
}
NAMES = {(4, 2): "low", (4, 4): "medium", (8, 4): "high"}


def freeze_inputs(
    previous: Path, target: Path, manifest_hash: str, calibration: list, length: int
) -> None:
    manifest = previous / "data_manifest.json"
    checked(manifest, manifest_hash)
    windows = read(manifest)["windows"]
    scoring = windows["validation"] + windows["test"]
    if (
        [len(s) for s in (calibration, windows["validation"], windows["test"])]
        != [8, 8, 8]
        or len({d["document_sha256"] for d in calibration + scoring}) != 24
        or len({d["tokens_sha256"] for d in calibration + scoring}) != 24
    ):
        raise ValueError(
            f"Unexpected calibration, validation or test documents in {manifest}"
        )
    for doc in scoring:
        path = previous / "assets" / doc["file"]
        checked(path, doc["tokens_sha256"])
        if doc["scored_tokens"] != length - 1 or path.stat().st_size != length * 4:
            raise ValueError(f"Wrong context size: {path}")
        publish(target / "assets" / path.name, path.read_bytes())
    publish(target / manifest.name, manifest.read_bytes())


def prepare(root: Path, archive: Path, output: Path) -> None:
    previous = archive / SOURCE
    checked(PRIOR_REPORT / "protocol.json", PRIOR_PROTOCOL_HASH)
    checked(previous / "protocol.json", PRIOR_PROTOCOL_HASH)
    source_protocol = read(previous / "protocol.json")
    length = source_protocol["context_length"]
    shared = archive / source_protocol["calibration_data_study"]
    manifest = shared / "data_manifest.json"
    checked(manifest, source_protocol["calibration_manifest_sha256"])
    calibration = read(manifest)["windows"]["calibration"]
    protocol = {
        "source_study": SOURCE,
        "source_protocol_sha256": PRIOR_PROTOCOL_HASH,
        "source_plans_sha256": PRIOR_PLAN_HASHES,
        "source_document_splits": ["validation", "test"],
        "source_models": source_protocol["models"],
        "context_length": length,
        "source_calibration_manifest_sha256": source_protocol[
            "calibration_manifest_sha256"
        ],
        "plans": {
            "early": "Original Early",
            "fixed": "Original fixed DP",
            "flexible": "Minimum calibration sum of relative attention output errors over all counts and locations",
        },
        "budget": "Only H=K8/V4, M=K4/V4 and L=K4/V2. Average K+V exactly 8. For each H=0..floor(N/3), M=N-3H and L=2H.",
        "tie_rule": "Fixed quotas use the original DP lexicographic pair-order rule. Across quotas prefer smaller H for identical aggregate cost.",
        "evaluation": "All masks selected without validation/test scores. Replay all methods on the previous GPU evaluation windows and aggregate 8184 next-token targets per split.",
    }
    for dest in (root, output):
        _freeze_json(dest / "protocol.json", protocol)
    for model, details in source_protocol["models"].items():
        old = previous / model
        checked(old / "plans.json", PRIOR_PLAN_HASHES[model])
        checked(PRIOR_REPORT / model / "plans.json", PRIOR_PLAN_HASHES[model])
        previous_plans = read(old / "plans.json")
        n, _, _, heads, dim = QWEN_SHAPES[model]
        freeze_inputs(
            old,
            root / model,
            details["evaluation_manifest_sha256"],
            calibration,
            length,
        )
        costs = calibration_costs(
            archive / details["calibration_score_study"],
            shared,
            calibration,
            details,
            n,
        )
        restricted = [
            [v if p in NAMES else math.inf for p, v in zip(OPTIONS, row, strict=True)]
            for row in costs
        ]
        options = []
        sweep = []
        for high in range(n // 3 + 1):
            medium = n - 3 * high
            bits = choose(restricted, high, high + medium)
            if (
                high == n // 4
                and [list(p) for p in bits] != previous_plans["dp"]["bits"]
            ):
                raise ValueError(f"Fixed DP mask cannot be reproduced in {model}")
            mean = (
                100
                * math.fsum(
                    row[OPTIONS.index(pair)]
                    for row, pair in zip(costs, bits, strict=True)
                )
                / n
            )
            options.append((mean, high, bits))
            sweep.append(
                dict(high=high, medium=medium, low=2 * high, local_error_pct=mean)
            )
        local_error, high, bits = min(options)
        plan = mixed_kv_allocation_plan(bits)
        tiers = [NAMES[pair] for pair in bits]
        layers = {
            tier: [i for i, t in enumerate(tiers) if t == tier]
            for tier in NAMES.values()
        }
        if len(layers["high"]) != high or len(layers["low"]) != 2 * high:
            raise ValueError(f"Invalid winning quota in {model}")
        cache = TurboQuantKVCache(
            get_profile(plan["profile"], layer_plan=plan), n, heads, dim, length
        )
        memory = cache.memory_report(length)
        if (
            not memory.allocated_bytes
            == previous_plans["dp"]["allocated_cache_bytes"]
            == previous_plans["early"]["allocated_cache_bytes"]
        ):
            raise ValueError(f"Unequal cache bytes in {model}")
        flexible = {
            **plan,
            "plan_id": "flexible",
            "model_id": model,
            "num_layers": n,
            "tiers": tiers,
            **{f"{tier}_layers": ids for tier, ids in layers.items()},
            "k8_layers": layers["high"],
            "v4_layers": sorted(layers["high"] + layers["medium"]),
            "key_average_bits": sum(k for k, _ in bits) / n,
            "value_average_bits": sum(v for _, v in bits) / n,
            "allocated_cache_bytes": memory.allocated_bytes,
            "packed_payload_bytes": memory.packed_payload_bytes,
            "norm_bytes": memory.norm_bytes,
            "local_error_pct": local_error,
        }
        plans = {
            "early": previous_plans["early"],
            "fixed": {**previous_plans["dp"], "plan_id": "fixed"},
            "flexible": flexible,
        }
        for dest in (output / model, root / model):
            _freeze_json(
                dest / "quota_search.json",
                {"candidates": sweep, "criterion": "minimum local_error_pct"},
            )
            _freeze_json(dest / "plans.json", plans)
        print(
            f"{model}: H/M/L {len(layers['high'])}/{len(layers['medium'])}/{len(layers['low'])}, flexible {plan['config_hash']}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    prepare(args.root, args.archive, args.output)
