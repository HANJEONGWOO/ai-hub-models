# SPDX-License-Identifier: BSD-3-Clause
"""Evaluate the twelve group-level K5/V3 allocations and their frozen test selection."""

from __future__ import annotations

import argparse
import csv
import fcntl
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from adjacent_kv_inputs import checked
from allocation_offline_model import Model
from compare_cross_model_budgets import digest, read, sources
from cross_model_plans import _freeze_json
from evaluate_group_kv import checked_cohorts, summarize
from scaling_kv_evaluate import evaluator_identity

from qai_hub_models.models.templates.llm.turboquant.config import (
    mixed_kv_allocation_plan,
)

TOOLS = Path(__file__).resolve().parent
ARCHIVE = Path("/mnt/d/ai-hub-models/binaries/turboquant")
ANCHOR = "H1_M2"
PRIOR_HASHES = {
    "qwen3_4b": (
        "76a0854db93196975d943d72c5336a8a39ee561b62d184c27e94113ba3570b9f",
        "7a664cf642afe92b771a60eca2080ad782075b966999bdf7e10841d65a4c9bf1",
    ),
    "qwen3_8b": (
        "7290b39f5b1af56f2c304ee0cf08590e670bb534de49f11a1de29a1fd95858d0",
        "007dc074a291856b50cba3ee5565dabdabd1de93db3f8d70f8cb3d5c418b1c00",
    ),
}


def verified_history(old: Path, archive: Path, model_id: str) -> dict:
    # Re-verify the historical graphs, weights, codecs, and runtime against the
    # current machine without writing in the completed study's directory.
    identity_hash, csv_hash = PRIOR_HASHES[model_id]
    checked(old / "evaluation_identity.json", identity_hash)
    with TemporaryDirectory(prefix="group-kv-identity-") as scratch:
        verification = Path(scratch)
        for filename in (
            "weight_identity.json",
            "data_identity.json",
            "plans.json",
            "protocol.json",
            "relative_scores.json",
        ):
            (verification / filename).symlink_to(old / filename)
        if (
            evaluator_identity(
                verification, archive / "relative_kv_20261124", archive, model_id
            )
            != identity_hash
        ):
            raise ValueError(f"Model identity changed: {model_id}")
    table = TOOLS / "experiments/adjacent_kv_scaling" / model_id / "document_nll.csv"
    checked(table, csv_hash)
    with table.open(newline="") as stream:
        return {
            (r["config_hash"], r["tokens_sha256"]): r for r in csv.DictReader(stream)
        }


def historical_row(old: Path, published: dict, key: dict, model_id: str) -> dict:
    path = (
        old
        / "nll/validation"
        / published["plan_id"]
        / Path(published["file"]).with_suffix(".json")
    )
    sha = checked(path, published["raw_sha256"])
    row = read(path)
    expected = {**key, "evaluation": PRIOR_HASHES[model_id][0], "scored_tokens": 1023}
    if (
        any(row[k] != v for k, v in expected.items())
        or row["nll_sum"] != float(published["nll_sum"])
        or row["mean_nll"] != float(published["mean_nll"])
    ):
        raise ValueError(f"Archived score differs from hashed row: {path}")
    return {
        **row,
        **key,
        "source_kind": "reused",
        "source_plan_id": published["plan_id"],
        "source_raw_sha256": sha,
    }


def audit_plans(plans: dict, model_id: str) -> None:
    ids = {
        f"H{high + 1}_M{mid + 1}"
        for high in range(4)
        for mid in range(4)
        if high != mid
    }
    if set(plans) != ids:
        raise ValueError(
            "Expected one high and one different medium group in every placement"
        )
    for name, p in plans.items():
        high, medium = int(name[1]) - 1, int(name[4]) - 1
        bits = [
            [8 if i // 9 == high else 4, 4 if i // 9 in (high, medium) else 2]
            for i in range(36)
        ]
        if (
            p["model_id"] != model_id
            or bits != p["bits"]
            or p["k8_layers"] != [i for i, (kb, _) in enumerate(bits) if kb == 8]
            or p["v4_layers"] != [i for i, (_, vb) in enumerate(bits) if vb == 4]
            or p["config_hash"] != mixed_kv_allocation_plan(bits)["config_hash"]
            or p["allocated_cache_bytes"] != 38_928_384
        ):
            raise ValueError(f"Invalid K5/V3 mask: {model_id}/{name}")


def load_model(archive: Path, model_id: str) -> Model:
    bundle, assets, split = sources(archive, model_id)
    model = Model(
        bundle,
        assets,
        device="cuda",
        split_dir=split,
        stream_parts=True,
        stream_weights=True,
    )
    if sorted(i for part in model.parts for i in part.macros) != list(range(36)):
        raise ValueError(f"Incomplete graph for {model_id}")
    for part in model.parts:
        part.to("cuda")
    model.stream_parts = False
    torch.cuda.synchronize()
    return model


def evaluate(root: Path, archive: Path, model_id: str) -> None:
    started = time.monotonic()
    checked(
        root / "protocol.json",
        digest(TOOLS / "experiments/group_kv_scaling/protocol.json"),
    )
    plans = read(root / "plans.json")
    audit_plans(plans, model_id)
    old = archive / "adjacent_kv_scaling_20261124" / model_id
    previous = verified_history(old, archive, model_id)
    cohorts = checked_cohorts(
        root, read(old / "data_identity.json")["windows"]["validation"]
    )
    identity = _freeze_json(
        root / "evaluation_identity.json",
        {
            "model_id": model_id,
            "historical_evaluation_sha256": PRIOR_HASHES[model_id][0],
            "historical_document_csv_sha256": PRIOR_HASHES[model_id][1],
            "input_hashes": {
                f: digest(root / f)
                for f in (
                    "protocol.json",
                    "plans.json",
                    "local_comparison.json",
                    "data_manifest.json",
                )
            },
            "software_sha256": {
                p.name: digest(p)
                for p in [
                    Path(__file__),
                    TOOLS / "evaluate_group_kv.py",
                    TOOLS / "scaling_kv_evaluate.py",
                    TOOLS / "allocation_offline_model.py",
                ]
            },
        },
    )
    local = min(plans, key=lambda n: (plans[n]["local_error_pct"], n != ANCHOR, n))
    if read(root / "local_comparison.json")["selected"] != local:
        raise ValueError("Frozen local winner differs from layer plan scores")
    print(f"{model_id}: evaluator {identity}, local-best {local}", flush=True)
    model = None
    load_s = 0.0
    verified = time.monotonic()
    stages = {
        stage: {"invocation_new_forwards": 0, "new_forward_s": 0.0}
        for stage in cohorts
        if stage in ("validation", "test")
    }

    def score(stage: str, name: str) -> dict:
        nonlocal model, load_s
        plan = plans[name]
        rows = []
        for doc in cohorts[stage]:
            key = {
                "plan": plan["config_hash"],
                "file": doc["file"],
                "tokens_sha256": doc["tokens_sha256"],
                "evaluation": identity,
                "stage": stage,
            }
            dest = root / "nll" / stage / name / Path(doc["file"]).with_suffix(".json")
            published = (
                previous.get((key["plan"], key["tokens_sha256"]))
                if stage == "validation"
                else None
            )
            if published:
                _freeze_json(dest, historical_row(old, published, key, model_id))
            elif not dest.is_file():
                if model is None:
                    t0 = time.monotonic()
                    model = load_model(archive, model_id)
                    load_s = time.monotonic() - t0
                tokens = np.fromfile(root / "assets" / doc["file"], dtype="<i4")
                stats, logits = model.score(
                    tokens, plan["k8_layers"], v4_layers=plan["v4_layers"]
                )
                del logits
                _freeze_json(dest, {**stats, **key, "source_kind": "new"})
                stages[stage]["invocation_new_forwards"] += 1
                stages[stage]["new_forward_s"] += stats["elapsed_s"]
            row = read(dest)
            if (
                any(row[k] != v for k, v in key.items())
                or row["source_kind"] != ("reused" if published else "new")
                or row["scored_tokens"] != 1023
                or not math.isfinite(row["nll_sum"])
                or not math.isclose(
                    row["mean_nll"], row["nll_sum"] / 1023, rel_tol=1e-12
                )
            ):
                raise ValueError(f"Invalid document score: {dest}")
            rows.append(row)
        summary = summarize(rows)
        print(
            f"{model_id} {stage}/{name} NLL={summary['mean_nll']:.9f} PPL={summary['ppl']:.6f} reused={summary['reused']}",
            flush=True,
        )
        return summary

    validation = {name: score("validation", name) for name in sorted(plans)}
    ranking = sorted(plans, key=lambda n: (validation[n]["mean_nll"], n != ANCHOR, n))
    winner = ranking[0]
    restricted = next(n for n in ranking if n in {ANCHOR, local})
    selection = {
        "identity": identity,
        "anchor": ANCHOR,
        "local_best": local,
        "selected": winner,
        "selected_config_hash": plans[winner]["config_hash"],
        "restricted_selected": restricted,
    }
    decision = _freeze_json(
        root / "validation_result.json",
        {**selection, "ranking": ranking, "summaries": validation},
    )
    decided = time.monotonic()
    print(
        f"{model_id}: frozen validation winner {winner}, restricted winner {restricted}.",
        flush=True,
    )
    test = {n: score("test", n) for n in dict.fromkeys([ANCHOR, restricted, winner])}
    _freeze_json(
        root / "test_result.json",
        {**selection, "decision_sha256": decision, "summaries": test},
    )
    if not (root / "timing.json").exists():
        _freeze_json(
            root / "timing.json",
            {
                "source_checks_s": verified - started,
                "model_load_s": load_s,
                "validation_wall_s": decided - verified,
                "test_wall_s": time.monotonic() - decided,
                "invocation_wall_s": time.monotonic() - started,
                "stages": stages,
                "resumed_new_rows": sum(
                    s["new"] for s in [*validation.values(), *test.values()]
                )
                - sum(s["invocation_new_forwards"] for s in stages.values()),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="model-level experiment directory"
    )
    parser.add_argument("--model-id", required=True, choices=PRIOR_HASHES)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    with (args.root / ".nll.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args.root.resolve(), args.archive.resolve(), args.model_id)
