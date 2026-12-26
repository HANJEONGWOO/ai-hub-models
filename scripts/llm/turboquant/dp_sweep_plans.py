# SPDX-License-Identifier: BSD-3-Clause
"""Minimize the sum of relative attention errors at every feasible K/V budget."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from flexible_gain_plans import (
    NAMES,
    PRIOR_PLAN_HASHES,
    PRIOR_PROTOCOL_HASH,
    PRIOR_REPORT,
)
from gain_kv_plans import calibration_costs
from model_identity import QWEN_SHAPES
from refinement_data import ARCHIVE, publish
from report_local_kv_scores import export_csv
from select_mixed_layers import OPTIONS, choose

from qai_hub_models.models.templates.llm.turboquant.cache import TurboQuantKVCache
from qai_hub_models.models.templates.llm.turboquant.config import (
    get_profile,
    mixed_kv_allocation_plan,
)

REPORT = PRIOR_REPORT.parent / "dp_sweep_gpu"
STUDY = "dp_sweep_20261226"


MODELS = tuple(PRIOR_PLAN_HASHES)


def make_plans(
    mid: str, costs: list[list[float]], length: int = 1024
) -> tuple[dict, list[dict]]:
    n, _, _, heads, dim = QWEN_SHAPES[mid]
    if len(costs) != n:
        raise ValueError("Expected one cost row per layer")
    rows = []
    for layer, row in enumerate(costs):
        errors = {tier: row[OPTIONS.index(bits)] for bits, tier in NAMES.items()}
        if any(not math.isfinite(x) or x < 0 for x in errors.values()):
            raise ValueError("Invalid relative attention output error")
        rows.append(
            {
                "layer": layer,
                **{f"{tier}_error_pct": 100 * e for tier, e in errors.items()},
                "gain_low_to_medium_pp": 100 * (errors["low"] - errors["medium"]),
                "gain_medium_to_high_pp": 100 * (errors["medium"] - errors["high"]),
            }
        )
    restricted = [
        [v if bits in NAMES else math.inf for bits, v in zip(OPTIONS, row, strict=True)]
        for row in costs
    ]
    plans = {}
    # 12H + 8M + 6L = 8N and H + M + L = N.
    for h in range(n // 3 + 1):
        m, low = n - 3 * h, 2 * h
        # Only High gets K8. Both High and Medium get V4.
        bits = choose(restricted, h, h + m)
        tiers = [NAMES[pair] for pair in bits]
        layers = {
            tier: [i for i, t in enumerate(tiers) if t == tier]
            for tier in NAMES.values()
        }
        plan = mixed_kv_allocation_plan([list(pair) for pair in bits])
        profile = get_profile(plan["profile"], layer_plan=plan)
        size = TurboQuantKVCache(profile, n, heads, dim, length).memory_report(length)
        if (
            tuple(tiers.count(t) for t in ("high", "medium", "low")) != (h, m, low)
            or sum(k + v for k, v in bits) != 8 * n
            or size.allocated_bytes != n * heads * (dim + 4) * length
        ):
            raise ValueError(f"Budget or cache mismatch: {mid}/H={h}")
        name = f"h{h:02d}"
        plans[name] = dict(
            plan,
            model_id=mid,
            plan_id=name,
            num_layers=n,
            h=h,
            high_count=h,
            medium_count=m,
            low_count=low,
            tiers=tiers,
            **{f"{t}_layers": idx for t, idx in layers.items()},
            k8_layers=layers["high"],
            v4_layers=sorted(layers["high"] + layers["medium"]),
            key_average_bits=sum(k for k, _ in bits) / n,
            value_average_bits=sum(v for _, v in bits) / n,
            allocated_cache_bytes=size.allocated_bytes,
            packed_payload_bytes=size.packed_payload_bytes,
            norm_bytes=size.norm_bytes,
            local_error_pct=math.fsum(
                row[t + "_error_pct"] for row, t in zip(rows, tiers, strict=True)
            )
            / n,
        )
    return plans, rows


def prepare(mid: str, archive: Path) -> dict:
    """Recompute the table from the original calibration energy and SSE sums."""
    checked(PRIOR_REPORT / "protocol.json", PRIOR_PROTOCOL_HASH)
    base = read(PRIOR_REPORT / "protocol.json")
    shared = archive / base["calibration_data_study"]
    checked(shared / "data_manifest.json", base["calibration_manifest_sha256"])
    docs = read(shared / "data_manifest.json")["windows"]["calibration"]
    info = base["models"][mid]
    source = archive / info["calibration_score_study"]
    costs = calibration_costs(source, shared, docs, info, QWEN_SHAPES[mid][0])
    plans, rows = make_plans(mid, costs, base["context_length"])
    root = archive / STUDY / mid
    publish(root.parent / "protocol.json", (REPORT / "protocol.json").read_bytes())
    fields = (
        "model_id",
        "plan_id",
        "h",
        "high_count",
        "medium_count",
        "low_count",
        "key_average_bits",
        "value_average_bits",
        "local_error_pct",
        "allocated_cache_bytes",
        "config_hash",
    )
    budgets = [{k: p[k] for k in fields} for p in plans.values()]
    for folder in (REPORT / mid, root):
        export_csv(folder / "layers.csv", rows)
        export_csv(folder / "budgets.csv", budgets)
        _freeze_json(
            folder / "calibration_identity.json",
            dict(
                model_id=mid,
                context_length=base["context_length"],
                source_protocol_sha256=PRIOR_PROTOCOL_HASH,
                calibration_manifest_sha256=base["calibration_manifest_sha256"],
                calibration_scores_sha256=info["relative_scores_sha256"],
                calibration_token_hashes=[d["tokens_sha256"] for d in docs],
                reference_passes_reused=len(docs),
                layers_sha256=digest(folder / "layers.csv"),
                budgets_sha256=digest(folder / "budgets.csv"),
                plans_sha256=_freeze_json(folder / "plans.json", plans),
                plan_generator_sha256=digest(Path(__file__)),
                solver_sha256=digest(
                    Path(__file__).with_name("select_mixed_layers.py")
                ),
            ),
        )
    print(mid, len(plans), "DP budgets", flush=True)
    return plans


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    for mid in MODELS:
        prepare(mid, args.archive)
