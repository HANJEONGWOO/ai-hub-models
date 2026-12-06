# SPDX-License-Identifier: BSD-3-Clause
"""Fix three K5/V3 precision-tier assignments using archived CUDA calibration scores."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from model_identity import QWEN_SHAPES
from refinement_data import ARCHIVE, publish
from report_local_kv_scores import export_csv
from select_mixed_layers import OPTIONS, choose

from qai_hub_models.models.templates.llm.turboquant.cache import TurboQuantKVCache
from qai_hub_models.models.templates.llm.turboquant.config import (
    get_profile,
    mixed_kv_allocation_plan,
)

REPORT = Path(__file__).parent / "experiments/gain_kv_gpu"


def calibration_costs(
    root: Path, shared: Path, docs: list[dict], details: dict, num_layers: int
) -> list[list[float]]:
    path = root / "relative_scores.json"
    summary = read(path)
    if (
        digest(path) != details["relative_scores_sha256"]
        or summary["scoring_identity"]
        != digest(root / "relative_scoring_identity.json")
        or summary["states"] != [list(x) for x in OPTIONS]
        or summary["reference_passes"] != len(docs)
        or summary["epsilon"] != 1e-12
    ):
        raise ValueError(f"Changed calibration metrics or identity: {path}")
    energies, errors = [], []
    for doc in docs:
        path = root / "calibration" / Path(doc["file"]).with_suffix(".json")
        raw = read(path)
        if (
            digest(path) != summary["documents_sha256"][doc["file"]]
            or raw["tokens_sha256"] != doc["tokens_sha256"]
            or digest(shared / "assets" / doc["file"]) != doc["tokens_sha256"]
            or raw["reference_passes"] != 1
            or raw["identity"] != summary["scoring_identity"]
            or raw["states"] != summary["states"]
        ):
            raise ValueError(f"Unverified calibration document: {path}")
        energies.append(raw["reference_energy"])
        errors.append(raw["error_sums"])
    energy = np.sum(energies, axis=0, dtype=np.float64)
    sse = np.sum(errors, axis=0, dtype=np.float64)
    relative = sse / (energy[:, None] + summary["epsilon"])
    if (
        relative.shape != (num_layers, len(OPTIONS))
        or not np.array_equal(relative, summary["relative_errors"])
        or not np.array_equal(energy, summary["reference_energy"])
        or not np.array_equal(sse, summary["error_sums"])
        or not np.isfinite(relative).all()
        or np.any(relative < 0)
    ):
        raise ValueError(f"Aggregated per-document scores differ from {root}")
    return relative.tolist()


def prepare(root: Path, archive: Path, output: Path) -> None:
    protocol_path = REPORT / "protocol.json"
    protocol = read(protocol_path)
    publish(root / "protocol.json", protocol_path.read_bytes())
    shared = archive / protocol["calibration_data_study"]
    manifest = shared / "data_manifest.json"
    if digest(manifest) != protocol["calibration_manifest_sha256"]:
        raise ValueError(f"Unexpected calibration windows: {manifest}")
    docs = read(manifest)["windows"]["calibration"]
    tiers = {name: tuple(pair) for name, pair in protocol["precision_tiers"].items()}
    tier_names = {pair: name for name, pair in tiers.items()}
    length = protocol["context_length"]
    for model in protocol["model_order"]:
        details = protocol["models"][model]
        n, _, _, heads, dim = QWEN_SHAPES[model]
        q = n // 4
        target = root / model
        evaluation = archive / details["evaluation_study"]
        manifest = evaluation / "data_manifest.json"
        if digest(manifest) != details["evaluation_manifest_sha256"]:
            raise ValueError(f"Unexpected evaluation windows: {manifest}")
        split = read(manifest)["windows"]
        held = split["validation"] + split["test"]
        if (
            [len(docs), len(split["validation"]), len(split["test"])] != [8] * 3
            or len({d["document_sha256"] for d in docs + held}) != 24
            or len({d["tokens_sha256"] for d in docs + held}) != 24
        ):
            raise ValueError(
                "Expected disjoint calibration, validation and test articles"
            )
        for doc in held:
            path = evaluation / "assets" / doc["file"]
            if (
                digest(path) != doc["tokens_sha256"]
                or doc["scored_tokens"] != length - 1
                or path.stat().st_size != 4 * length
            ):
                raise ValueError(f"Changed score input: {path}")
            publish(target / "assets" / path.name, path.read_bytes())
        publish(target / "data_manifest.json", manifest.read_bytes())
        costs = calibration_costs(
            archive / details["calibration_score_study"], shared, docs, details, n
        )
        error = [
            {name: row[OPTIONS.index(pair)] for name, pair in tiers.items()}
            for row in costs
        ]
        order = sorted(range(n), key=lambda i: (-error[i]["low"], i))
        by_rank = ["high"] * q + ["medium"] * q + ["low"] * (2 * q)
        rank = {layer: i for i, layer in enumerate(order)}
        # Forbid K8/V2 in the existing quota DP. With K8 contained in V4,
        # q K8 and 2q V4 enforce exactly q high, q medium and 2q low.
        restricted = [
            [
                c if pair in tier_names else math.inf
                for pair, c in zip(OPTIONS, row, strict=True)
            ]
            for row in costs
        ]
        dp = choose(restricted, q, 2 * q)
        policies = {
            "early": by_rank,
            "ranked": [by_rank[rank[i]] for i in range(n)],
            "dp": [tier_names[pair] for pair in dp],
        }
        plans = {}
        for name, assignment in policies.items():
            bits = [tiers[t] for t in assignment]
            plan = mixed_kv_allocation_plan(bits)
            cache = TurboQuantKVCache(
                get_profile(plan["profile"], layer_plan=plan), n, heads, dim, length
            )
            mem = cache.memory_report(length)
            layers = {t: [i for i in range(n) if assignment[i] == t] for t in tiers}
            v4 = sorted(layers["high"] + layers["medium"])
            mean_k = sum(k for k, _ in bits) / n
            mean_v = sum(v for _, v in bits) / n
            if (
                len(layers["high"]) != q
                or len(layers["medium"]) != q
                or (mean_k, mean_v) != (5, 3)
                or mem.allocated_bytes != n * heads * (dim + 4) * length
            ):
                raise ValueError(f"Violated layer or storage budget: {model}/{name}")
            plans[name] = {
                **plan,
                "model_id": model,
                "plan_id": name,
                "num_layers": n,
                "tiers": assignment,
                **{f"{t}_layers": ids for t, ids in layers.items()},
                "k8_layers": layers["high"],
                "v4_layers": v4,
                "key_average_bits": mean_k,
                "value_average_bits": mean_v,
                "allocated_cache_bytes": mem.allocated_bytes,
                "packed_payload_bytes": mem.packed_payload_bytes,
                "norm_bytes": mem.norm_bytes,
                "local_error_pct": 100
                * math.fsum(error[i][t] for i, t in enumerate(assignment))
                / n,
            }
            if (
                details.get(f"{name}_config_sha256", plan["config_hash"])
                != plan["config_hash"]
            ):
                raise ValueError(f"Historical policy changed: {model}/{name}")
        rows = []
        for i, e in enumerate(error):
            row = {
                "layer": i,
                "rank": rank[i] + 1,
                **{f"{name}_error_pct": 100 * value for name, value in e.items()},
                "gain_low_to_medium_pp": 100 * (e["low"] - e["medium"]),
                "gain_medium_to_high_pp": 100 * (e["medium"] - e["high"]),
            }
            for name, assignment in policies.items():
                row[f"{name}_tier"] = assignment[i]
                row[f"{name}_error_pct"] = 100 * e[assignment[i]]
            rows.append(row)
        for destination in (target, output / model):
            export_csv(destination / "layers.csv", rows)
            _freeze_json(destination / "plans.json", plans)
        print(
            model,
            {k: round(v["local_error_pct"], 7) for k, v in plans.items()},
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    prepare(args.root, args.archive, args.output)
