# SPDX-License-Identifier: BSD-3-Clause
"""Freeze Llama K5/V3 Fixed, its four minimal edits, and two reference masks."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from flexible_gain_plans import NAMES
from llama_kv_attention import CONTEXT, SHAPES
from llama_kv_report import REPORT as CALIBRATION_REPORT
from llama_kv_report import verified_percentages
from radius_kv_plans import HIGH, LOW, MEDIUM, make_plans
from refinement_data import ARCHIVE
from scipy.optimize import linear_sum_assignment
from select_mixed_layers import OPTIONS, choose

from qai_hub_models.models.templates.llm.turboquant.cache import TurboQuantKVCache
from qai_hub_models.models.templates.llm.turboquant.config import (
    get_profile,
    mixed_kv_allocation_plan,
)

SOURCE = ARCHIVE / "llama_kv_attention_20261208"
REPORT = CALIBRATION_REPORT.parent / "llama_radius_gpu"
PLAN_IDS = {
    "m2": "minus2",
    "m1": "minus1",
    "fixed": "fixed",
    "p1": "plus1",
    "p2": "plus2",
}


def reference(model: str, name: str, bits: tuple, costs: list[list[float]]) -> dict:
    n, _, heads, dim = SHAPES[model]
    plan = mixed_kv_allocation_plan(bits)
    cfg = get_profile(plan["profile"], layer_plan=plan)
    memory = TurboQuantKVCache(cfg, n, heads, dim, CONTEXT).memory_report(CONTEXT)
    tiers = [NAMES[b] for b in bits]
    return {
        **plan,
        "plan_id": name,
        "model_id": model,
        "delta": 0 if name == "fixed" else None,
        "num_layers": n,
        "tiers": tiers,
        **{
            f"{t}_layers": [i for i, x in enumerate(tiers) if x == t]
            for t in NAMES.values()
        },
        "k8_layers": [i for i, (k, _) in enumerate(bits) if k == 8],
        "v4_layers": [i for i, (_, v) in enumerate(bits) if v == 4],
        "key_average_bits": sum(k for k, _ in bits) / n,
        "value_average_bits": sum(v for _, v in bits) / n,
        "allocated_cache_bytes": memory.allocated_bytes,
        "packed_payload_bytes": memory.packed_payload_bytes,
        "norm_bytes": memory.norm_bytes,
        "local_error_pct": 100
        * math.fsum(row[OPTIONS.index(b)] for row, b in zip(costs, bits, strict=True))
        / n,
    }


def verify_edits(fixed: tuple, plan: dict, costs: list[list[float]]) -> None:
    """Cross-check the DP against an independent assignment to H/M/L slots."""
    d = plan["delta"]
    q = len(fixed) // 4
    slots = [HIGH] * (q + d) + [MEDIUM] * (q - 3 * d) + [LOW] * (2 * q + 2 * d)
    matrix = np.full((len(fixed), len(slots)), np.inf)
    for i, old in enumerate(fixed):
        for j, new in enumerate(slots):
            if (
                d == 0
                or old == new
                or (d > 0 and old == MEDIUM)
                or (d < 0 and new == MEDIUM)
            ):
                matrix[i, j] = costs[i][OPTIONS.index(new)]
    rows, cols = linear_sum_assignment(matrix)
    if (
        [list(slots[i]) for i in cols] != plan["bits"]
        or len(plan["changed_layers"]) != 3 * abs(d)
        or not math.isclose(
            100 * matrix[rows, cols].mean(), plan["local_error_pct"], rel_tol=1e-12
        )
    ):
        raise ValueError(f"Independent assignment disagrees for {plan['plan_id']}")


def build(model: str, source: Path) -> dict:
    n, heads, kv, dim = SHAPES[model]
    folder = source / model
    summary = folder / "relative_scores.json"
    if digest(summary) != digest(CALIBRATION_REPORT / model / summary.name):
        raise ValueError(f"Frozen calibration scores changed for {model}")
    verified_percentages(folder, n, heads)
    data = read(summary)
    identity = read(folder / "relative_scoring_identity.json")
    if (
        identity["model_id"] != model
        or identity["context"] != CONTEXT
        or identity["data_manifest_sha256"] != digest(folder / "data_manifest.json")
        or data["states"] != [list(pair) for pair in OPTIONS]
    ):
        raise ValueError(
            f"Unexpected model, documents or calibration states for {model}"
        )
    costs = data["relative_errors"]
    restricted = [
        [e if b in NAMES else math.inf for e, b in zip(row, OPTIONS, strict=True)]
        for row in costs
    ]
    q = n // 4
    fixed = choose(restricted, q, 2 * q)
    anchor = reference(model, "fixed", fixed, costs)
    neighbors = make_plans(model, anchor, costs, CONTEXT, kv_shape=(n, kv, dim))
    plans = {}
    for key, name in PLAN_IDS.items():
        plan = neighbors[key]
        plan["plan_id"] = name
        verify_edits(fixed, plan, costs)
        plans[name] = plan
    early = (HIGH,) * q + (MEDIUM,) * q + (LOW,) * (2 * q)
    plans["early"] = reference(model, "early", early, costs)
    plans["k4v4"] = reference(model, "k4v4", (MEDIUM,) * n, costs)
    for p in plans.values():
        cfg = get_profile(p["profile"], layer_plan=p)
        if (
            cfg.config_hash() != p["config_hash"]
            or p["packed_payload_bytes"] != CONTEXT * n * kv * dim
            or p["norm_bytes"] != CONTEXT * n * kv * 4
            or p["allocated_cache_bytes"] != CONTEXT * n * kv * (dim + 4)
        ):
            raise ValueError(
                f"Invalid configuration or cache for {model}/{p['plan_id']}"
            )
    return {
        "model_id": model,
        "context_length": CONTEXT,
        "calibration_scores_sha256": digest(summary),
        "calibration_identity_sha256": data["scoring_identity"],
        "calibration_manifest_sha256": identity["data_manifest_sha256"],
        "radius": 2,
        "candidates": list(PLAN_IDS.values()),
        "references": ["early", "k4v4"],
        "plans": plans,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--output", type=Path, default=REPORT)
    args = p.parse_args()
    for model_id in SHAPES:
        record = build(model_id, args.source)
        for dest in (args.root, args.output):
            _freeze_json(dest / model_id / "plans.json", record)
        print(
            model_id,
            {
                name: round(p["local_error_pct"], 6)
                for name, p in record["plans"].items()
            },
            flush=True,
        )
