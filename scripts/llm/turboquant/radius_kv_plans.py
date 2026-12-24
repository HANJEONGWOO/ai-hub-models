# SPDX-License-Identifier: BSD-3-Clause
"""Freeze five minimal-edit neighbors of each model's fixed K5/V3 allocation."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

from adjacent_kv_inputs import checked
from compare_cross_model_budgets import read
from cross_model_plans import _freeze_json
from flexible_gain_plans import (
    NAMES,
    PRIOR_PLAN_HASHES,
    PRIOR_PROTOCOL_HASH,
    PRIOR_REPORT,
)
from gain_kv_plans import calibration_costs
from model_identity import QWEN_SHAPES
from refinement_data import ARCHIVE
from select_mixed_layers import OPTIONS, choose

from qai_hub_models.models.templates.llm.turboquant.cache import TurboQuantKVCache
from qai_hub_models.models.templates.llm.turboquant.config import (
    get_profile,
    mixed_kv_allocation_plan,
)

SOURCE = "gain_kv_20261206"
REPORT = PRIOR_REPORT.parent / "radius_kv_gpu"
DELTAS = {"m2": -2, "m1": -1, "fixed": 0, "p1": 1, "p2": 2}
LOW, MEDIUM, HIGH = (4, 2), (4, 4), (8, 4)


def make_plans(
    model: str,
    fixed: dict,
    costs: list[list[float]],
    length: int,
    *,
    kv_shape: tuple[int, int, int] | None = None,
) -> dict:
    if kv_shape is None:
        n, _, _, heads, dim = QWEN_SHAPES[model]
    else:
        n, heads, dim = kv_shape
    start = [tuple(pair) for pair in fixed["bits"]]
    q = n // 4
    if Counter(start) != {HIGH: q, MEDIUM: q, LOW: 2 * q}:
        raise ValueError(f"Unexpected fixed plan in {model}")
    plans = {}
    for name, delta in DELTAS.items():
        if delta > 0:
            changes = {(MEDIUM, HIGH): delta, (MEDIUM, LOW): 2 * delta}
        elif delta < 0:
            changes = {(HIGH, MEDIUM): -delta, (LOW, MEDIUM): -2 * delta}
        else:
            changes = {}
        # Per-layer legal transitions coupled with exact H and V4 quotas enforce
        # the required swap counts. Positive swaps compete for distinct M layers.
        restricted = [
            [
                e if pair == old or (old, pair) in changes else math.inf
                for pair, e in zip(OPTIONS, row, strict=True)
            ]
            for old, row in zip(start, costs, strict=True)
        ]
        h, m, low = q + delta, q - 3 * delta, 2 * q + 2 * delta
        bits = choose(restricted, h, h + m)
        moves = [
            (i, a, b)
            for i, (a, b) in enumerate(zip(start, bits, strict=True))
            if a != b
        ]
        if Counter((a, b) for _, a, b in moves) != changes or Counter(bits) != {
            HIGH: h,
            MEDIUM: m,
            LOW: low,
        }:
            raise ValueError(f"Infeasible minimal-edit mask: {model}/{name}")
        plan = mixed_kv_allocation_plan(bits)
        cache = TurboQuantKVCache(
            get_profile(plan["profile"], layer_plan=plan), n, heads, dim, length
        )
        memory = cache.memory_report(length)
        tiers = [NAMES[pair] for pair in bits]
        score = (
            100
            * math.fsum(
                row[OPTIONS.index(pair)] for row, pair in zip(costs, bits, strict=True)
            )
            / n
        )
        storage = {
            k: getattr(memory, a)
            for k, a in (
                ("allocated_cache_bytes", "allocated_bytes"),
                ("packed_payload_bytes", "packed_payload_bytes"),
                ("norm_bytes", "norm_bytes"),
            )
        }
        if any(storage[k] != fixed[k] for k in storage):
            raise ValueError(f"Unequal storage: {model}/{name}")
        if delta == 0 and (
            plan["config_hash"] != fixed["config_hash"]
            or score != fixed["local_error_pct"]
        ):
            raise ValueError(f"Reference mask or calibration changed: {model}")
        layers = {
            tier: [i for i, t in enumerate(tiers) if t == tier]
            for tier in NAMES.values()
        }
        plans[name] = {
            **plan,
            **storage,
            "model_id": model,
            "plan_id": name,
            "delta": delta,
            "num_layers": n,
            "tiers": tiers,
            **{f"{tier}_layers": ids for tier, ids in layers.items()},
            "k8_layers": layers["high"],
            "v4_layers": sorted(layers["medium"] + layers["high"]),
            "key_average_bits": sum(k for k, _ in bits) / n,
            "value_average_bits": sum(v for _, v in bits) / n,
            "local_error_pct": score,
            "changed_layers": [i for i, _, _ in moves],
            "moves": [
                {"layer": i, "from": NAMES[a], "to": NAMES[b]} for i, a, b in moves
            ],
        }
    return plans


def prepare(root: Path, archive: Path, output: Path) -> None:
    previous = archive / SOURCE
    checked(PRIOR_REPORT / "protocol.json", PRIOR_PROTOCOL_HASH)
    checked(previous / "protocol.json", PRIOR_PROTOCOL_HASH)
    origin = read(previous / "protocol.json")
    shared = archive / origin["calibration_data_study"]
    manifest = shared / "data_manifest.json"
    checked(manifest, origin["calibration_manifest_sha256"])
    calibration = read(manifest)["windows"]["calibration"]
    protocol = {
        "source_study": SOURCE,
        "source_protocol_sha256": PRIOR_PROTOCOL_HASH,
        "source_plans_sha256": PRIOR_PLAN_HASHES,
        "calibration_scores_sha256": {
            model: d["relative_scores_sha256"] for model, d in origin["models"].items()
        },
        "source_calibration_manifest_sha256": origin["calibration_manifest_sha256"],
        "source_plan_id": "dp",
        "context_length": origin["context_length"],
        "deltas": DELTAS,
        "budget": "Mean K+V=8. Delta from Fixed counts gives H=q+delta, M=q-3*delta, L=2*q+2*delta, where q=layers/4.",
        "moves": "Within each candidate exactly 3*abs(delta) layers change. Positive: M to H and two M to L per step; negative: H to M and two L to M per step. Other layers retain Fixed precision.",
        "objective": "Minimize sum of frozen FP16-KV-relative per-layer squared attention output errors at full source precision among all allowed simultaneous edits. Lexicographic (K,V) sequence breaks equal costs.",
        "selection": "Score 5 masks on the same previous 8 validation documents. Freeze the lowest pooled token NLL. In exact ties prefer Fixed, then smaller absolute delta, then smaller signed delta.",
        "validation_tiebreak_order": ["fixed", "m1", "p1", "m2", "p2"],
        "test": "Eight fresh documents excluded from calibration, selection and prior experiments. Score the frozen winner and Fixed reference only; deduplicate identical masks.",
    }
    for dest in (root, output):
        _freeze_json(dest / "protocol.json", protocol)
    for model, details in origin["models"].items():
        source = previous / model / "plans.json"
        checked(source, PRIOR_PLAN_HASHES[model])
        checked(PRIOR_REPORT / model / "plans.json", PRIOR_PLAN_HASHES[model])
        fixed = read(source)["dp"]
        costs = calibration_costs(
            archive / details["calibration_score_study"],
            shared,
            calibration,
            details,
            QWEN_SHAPES[model][0],
        )
        plans = make_plans(model, fixed, costs, origin["context_length"])
        for dest in (output / model, root / model):
            _freeze_json(dest / "plans.json", plans)
        print(
            model,
            {k: round(v["local_error_pct"], 6) for k, v in plans.items()},
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    prepare(args.root, args.archive, args.output)
