# SPDX-License-Identifier: BSD-3-Clause
"""Score each distinct 4B/8B deployment on all eight frozen validation documents."""

from __future__ import annotations

import argparse
import csv
import fcntl
import math
import time
from pathlib import Path

import numpy as np
import torch
from adjacent_kv_inputs import checked
from allocation_offline_model import Model
from compare_cross_model_budgets import digest, read, sources
from cross_model_plans import _freeze_json

from qai_hub_models.models.templates.llm.turboquant import (
    constants,
    reference,
    structured_k8,
)
from qai_hub_models.models.templates.llm.turboquant.config import (
    mixed_kv_allocation_plan,
)

TOOLS = Path(__file__).resolve().parent
SCORERS = {
    "qwen3_4b": "f8d99e483780a204e15f5d7b3e4f766ca9f634155db1940516963e2391960095",
    "qwen3_8b": "8fc490bd7aac65d36de513b9b0b2a39621fb905f56f0fc4913edd9a8557a7913",
}


def evaluator_identity(root: Path, prior: Path, archive: Path, model_id: str) -> str:
    scorer_file = (
        archive / "cross_model_pu_budget_20261120/scorer" / (model_id + ".json")
    )
    checked(scorer_file, SCORERS[model_id])
    scorer = read(scorer_file)
    bundle, assets, split = sources(archive, model_id)
    runtime = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
    }
    if any(scorer[k] != v for k, v in runtime.items()):
        raise ValueError(f"Different W4A16 replay runtime for {model_id}")
    split_file = split / "split_manifest.json"
    checked(split_file, scorer["split_manifest_sha256"])
    checked(assets / "assets.json", scorer["input_assets"])
    asset_index = read(assets / "assets.json")
    rope = asset_index["rope"]
    checked(assets / rope, asset_index["sha256"][rope])
    checked(TOOLS / "allocation_offline_model.py", scorer["scorer"])

    # Resolve the same prompt graphs Model loads, including part 1 from the split.
    parts = read(split_file)["parts"]
    graphs = []
    for index in range(1, len(parts) + 1):
        graph = bundle / f"prompt_ar128_cl1024_{index}_of_{len(parts)}.onnx"
        if index == 1 and not graph.exists():
            part = parts[f"part1_of_{len(parts)}"]
            graph = Path(part["bundle_dir"]) / (part["class"] + ".onnx")
        graphs.append(graph)
    graph_files = {str(p) for g in graphs for p in (g, g.with_suffix(".encodings"))}
    if graph_files != set(scorer["graphs_sha256"]):
        raise ValueError("Model graphs differ from the authenticated W4A16 replay")
    for path, sha in scorer["graphs_sha256"].items():
        checked(Path(path), sha)

    # Calibration already hashed these large blobs. Verify that the NLL scorer
    # opens precisely those files, and that their digests match the replay inventory.
    weight_file = root / "weight_identity.json"
    weights = read(weight_file)
    if (
        weights["model_id"] != model_id
        or weights["split_manifest_sha256"] != scorer["split_manifest_sha256"]
    ):
        raise ValueError("External weights differ from the calibration split")
    inventory = TOOLS / "experiments/cross_model_pu_budget/weights.csv"
    with inventory.open(newline="") as f:
        records = [r for r in csv.DictReader(f) if r["model_id"] == model_id]
    if {row["part"] for row in records} != set(parts) or len(records) != len(parts):
        raise ValueError("Incomplete external weights inventory")
    for record, graph in zip(
        sorted(records, key=lambda r: r["part"]), graphs, strict=True
    ):
        indexed = archive.parents[1] / record["replay_graph"]
        weight = (graph.parent / record["external_location"]).resolve(strict=True)
        if not indexed.samefile(graph) or weight.stat().st_size != int(
            record["weight_bytes"]
        ):
            raise ValueError(f"External weight identity mismatch: {graph}")
        sha = weights["files_sha256"].get(str(weight))
        state = weight.stat()
        if sha is None or weights["file_stats"].get(str(weight)) != [
            state.st_size,
            state.st_mtime_ns,
        ]:
            sha = digest(weight)
        if sha != record["sha256"] or sha != record["reference_sha256"]:
            raise ValueError(f"External weight hash mismatch: {weight}")

    codec = {
        reference: "d25d667b64e04ec4ba87adb7438122a3c1385a4ab543699b6aaf825fbb41fb87",
        constants: "9df5ed87e38a8020b4d66a3e81128c01dd97b665fc5b4f96c342dfdbe4223460",
        structured_k8: "6e679696e64df6245e1ef0355e76f929c07611f87c9164064b92a41eda78a44f",
    }
    return _freeze_json(
        root / "evaluation_identity.json",
        {
            "model_id": model_id,
            "historical_scorer_sha256": digest(scorer_file),
            "weights_manifest_sha256": digest(weight_file),
            "historical_weights_inventory_sha256": digest(inventory),
            "w4a16_scorer_sha256": scorer["scorer"],
            "codec_sha256": {
                m.__name__: checked(Path(m.__file__), sha) for m, sha in codec.items()
            },
            "rope_sha256": asset_index["sha256"][rope],
            "data_manifest_sha256": digest(prior / "data_manifest.json"),
            "data_identity_sha256": digest(root / "data_identity.json"),
            "plans_sha256": digest(root / "plans.json"),
            "protocol_sha256": digest(root / "protocol.json"),
            "relative_scores_sha256": digest(root / "relative_scores.json"),
            "evaluation_code_sha256": digest(Path(__file__)),
            **runtime,
        },
    )


def score(root: Path, prior: Path, archive: Path, model_id: str) -> None:
    started = time.monotonic()
    protocol = read(root / "protocol.json")
    data = read(root / "data_identity.json")
    if (
        data["model_id"] != model_id
        or protocol["model_id"] != model_id
        or data["protocol_sha256"] != digest(root / "protocol.json")
    ):
        raise ValueError("Model protocol and retokenized data disagree")
    prior_manifest = prior / "data_manifest.json"
    checked(prior_manifest, protocol["prior_manifest_sha256"])
    checked(prior_manifest, data["data_manifest_sha256"])
    docs = data["windows"]["validation"]
    if len(docs) != 8 or docs != read(prior_manifest)["windows"]["validation"]:
        raise ValueError("Unexpected validation documents")
    for i, doc in enumerate(docs):
        path = prior / "assets" / doc["file"]
        if (
            doc["file"] != f"validation_{i:02d}.bin"
            or doc["scored_tokens"] != 1023
            or path.stat().st_size != 4096
        ):
            raise ValueError(f"Unexpected CL1024 validation window: {path}")
        checked(path, doc["tokens_sha256"])

    plans = read(root / "plans.json")
    names = [
        f"{pattern}_{k:02d}"
        for k in protocol["k8_counts"]
        for pattern in ("early", "dp")
    ]
    if set(plans) != set(names) or len(names) != 6:
        raise ValueError("Incorrect candidate roster")
    for name in names:
        p = plans[name]
        k = int(name.split("_")[1])
        bits = p["bits"]
        keys = [i for i, pair in enumerate(bits) if pair[0] == 8]
        vals = [i for i, pair in enumerate(bits) if pair[1] == 4]
        if not (
            len(bits) == protocol["num_layers"] == 36
            and p["k8_layers"] == keys
            and len(keys) == k
            and p["v4_layers"] == vals
            and len(vals) == len(bits) - 2 * k
            and mixed_kv_allocation_plan(bits)["config_hash"] == p["config_hash"]
            and p["allocated_cache_bytes"] == protocol["capacity_bytes"]
        ):
            raise ValueError(f"Inconsistent deployment: {name}")
    anchor = protocol["anchor"]
    old_id = "k5_v3_early" if model_id == "qwen3_4b" else "k6_v2_early"
    old = (
        archive / "cross_model_pu_budget_20261120/plans" / model_id / (old_id + ".json")
    )
    if plans[anchor]["config_hash"] != read(old)["config_hash"]:
        raise ValueError("Anchor changed from the preceding cross-model study")
    identity = evaluator_identity(root, prior, archive, model_id)
    verified_s = time.monotonic() - started
    print(f"{model_id} verified NLL evaluator {identity}", flush=True)
    model = None
    model_load_s = forward_s = 0.0
    new_calls = 0
    summaries = {}
    seen = {}
    for name in names:
        p = plans[name]
        source = seen.setdefault(p["config_hash"], name)
        rows = []
        for doc in docs:
            key = {
                "evaluation": identity,
                "file": doc["file"],
                "plan": p["config_hash"],
                "tokens_sha256": doc["tokens_sha256"],
                "stage": "validation",
            }
            out_dir = root / "nll/validation"
            filename = Path(doc["file"]).stem + ".json"
            dest = out_dir / name / filename
            kind = "new" if source == name else "alias"
            if source != name:
                origin = out_dir / source / filename
                _freeze_json(
                    dest,
                    {
                        **read(origin),
                        **key,
                        "source_kind": kind,
                        "source_plan_id": source,
                        "source_raw_sha256": digest(origin),
                    },
                )
            elif not dest.exists():
                if model is None:
                    t0 = time.monotonic()
                    bundle, assets, split = sources(archive, model_id)
                    model = Model(
                        bundle,
                        assets,
                        device="cuda",
                        split_dir=split,
                        stream_parts=True,
                        stream_weights=True,
                    )
                    if sorted(i for part in model.parts for i in part.macros) != list(
                        range(36)
                    ):
                        raise ValueError(
                            "Scorer does not cover all 36 transformer layers"
                        )
                    for part in model.parts:
                        part.to("cuda")
                    model.stream_parts = False
                    torch.cuda.synchronize()
                    model_load_s = time.monotonic() - t0
                tokens = np.fromfile(prior / "assets" / doc["file"], dtype="<i4")
                stats, logits = model.score(
                    tokens, p["k8_layers"], v4_layers=p["v4_layers"]
                )
                del logits
                _freeze_json(dest, {**key, **stats, "source_kind": kind})
                new_calls += 1
                forward_s += stats["elapsed_s"]
            row = read(dest)
            if (
                any(row[k] != v for k, v in key.items())
                or row["source_kind"] != kind
                or row["scored_tokens"] != 1023
                or not math.isfinite(row["nll_sum"])
                or not math.isclose(
                    row["mean_nll"], row["nll_sum"] / 1023, rel_tol=1e-12
                )
            ):
                raise ValueError(f"Invalid validation score: {dest}")
            rows.append(row)
        total = math.fsum(row["nll_sum"] for row in rows)
        count = sum(row["scored_tokens"] for row in rows)
        mean = total / count
        summaries[name] = {
            "documents": {r["file"]: r["nll_sum"] / r["scored_tokens"] for r in rows},
            "mean_nll": mean,
            "ppl": math.exp(mean),
            "nll_sum": total,
            "scored_tokens": count,
            "reused": sum(r["source_kind"] == "alias" for r in rows),
            "new": sum(r["source_kind"] == "new" for r in rows),
        }
        print(f"{model_id} {name} NLL={mean:.9f} PPL={math.exp(mean):.6f}", flush=True)
    ranking = sorted(names, key=lambda n: (summaries[n]["mean_nll"], n != anchor, n))
    winner = ranking[0]
    total_new = sum(s["new"] for s in summaries.values())
    _freeze_json(
        root / "validation_result.json",
        {
            "identity": identity,
            "selected": winner,
            "selected_config_hash": plans[winner]["config_hash"],
            "ranking": ranking,
            "summaries": summaries,
            "new": total_new,
            "reused": 48 - total_new,
        },
    )
    if not (root / "timing.json").exists():
        _freeze_json(
            root / "timing.json",
            {
                "verification_and_planning_s": verified_s,
                "model_load_s": model_load_s,
                "new_forward_s": forward_s,
                "invocation_wall_s": time.monotonic() - started,
                "invocation_new_forwards": new_calls,
                "resumed_new_rows": total_new - new_calls,
            },
        )
    print(
        f"{model_id}: selected {winner}, {total_new} distinct document scores",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", choices=SCORERS, required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    with (args.root / ".nll.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        score(
            args.root.resolve(),
            args.prior.resolve(),
            args.archive.resolve(),
            args.model_id,
        )
