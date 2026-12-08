# SPDX-License-Identifier: BSD-3-Clause
"""Measure Early, fixed-count and flexible-count precision allocation on the same CUDA cohorts."""

from __future__ import annotations

import argparse
import fcntl
import math
import time
from pathlib import Path

import numpy as np
from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from evaluate_group_kv import checked_cohorts, summarize
from gain_kv_evaluate import (
    REPORTS,
    SMALL,
    TOOLS,
    archived_rows,
    history,
    load_model,
    load_small_model,
)
from report_local_kv_scores import export_csv

from qai_hub_models.models.templates.llm.turboquant.config import (
    mixed_kv_allocation_plan,
)

STRATEGIES = ("early", "fixed", "flexible")


def verified_inputs(root: Path, archive: Path, model_id: str, plans: dict) -> tuple:
    source = archive / "gain_kv_20261206" / model_id
    report = REPORTS / "gain_kv_gpu" / model_id
    published = read(report / "scoring_identity.json")
    baseline, original, runtime, cache = history(archive, model_id)
    if published["runtime"] != runtime or published["model_id"] != model_id:
        raise ValueError(f"Different W4A16 CUDA model or runtime: {model_id}")
    for path, key in (
        (TOOLS / "gain_kv_evaluate.py", "evaluation_script_sha256"),
        (TOOLS / "allocation_offline_model.py", "model_scorer_sha256"),
        (source / "plans.json", "plans_sha256"),
        (baseline / "data_manifest.json", "data_manifest_sha256"),
        (root / "data_manifest.json", "data_manifest_sha256"),
    ):
        checked(path, published[key])
    cache.update(archived_rows(source, report, published["identity_sha256"]))
    old = read(source / "plans.json")
    n = len(old["early"]["bits"])
    if set(plans) != set(STRATEGIES):
        raise ValueError(f"Unexpected plan names: {plans.keys()}")
    for name, plan in plans.items():
        bits = plan["bits"]
        if (
            len(bits) != n
            or any(pair not in ([8, 4], [4, 4], [4, 2]) for pair in bits)
            or sum(k + v for k, v in bits) != n * 8
            or plan["config_hash"] != mixed_kv_allocation_plan(bits)["config_hash"]
            or plan["k8_layers"] != [i for i, (k, _) in enumerate(bits) if k == 8]
            or plan["v4_layers"] != [i for i, (_, v) in enumerate(bits) if v == 4]
        ):
            raise ValueError(f"Invalid plan for {model_id}/{name}")
    if (
        plans["early"]["bits"] != old["early"]["bits"]
        or plans["fixed"]["bits"] != old["dp"]["bits"]
    ):
        raise ValueError("Early or fixed allocation differs from published experiment")
    identity = {
        "model_id": model_id,
        "runtime": runtime,
        "source_evaluation_sha256": published["identity_sha256"],
        "source_document_scores_sha256": digest(report / "document_nll.csv"),
        "data_manifest_sha256": published["data_manifest_sha256"],
        "model_scorer_sha256": published["model_scorer_sha256"],
        "evaluation_script_sha256": digest(Path(__file__)),
        "plans_sha256": digest(root / "plans.json"),
    }
    return checked_cohorts(root, original), identity, cache


def evaluate(root: Path, archive: Path, model_id: str, output: Path) -> None:
    plans = read(root / "plans.json")
    cohorts, identity, cache = verified_inputs(root, archive, model_id, plans)
    identity_sha = _freeze_json(root / "evaluation_identity.json", identity)
    model = None
    documents, comparisons = [], []
    start = time.monotonic()
    for split in ("validation", "test"):
        early_scores = {}
        for name in STRATEGIES:
            plan = plans[name]
            records = []
            for doc in cohorts[split]:
                file, tokens_sha = doc["file"], doc["tokens_sha256"]
                key = {
                    "plan": plan["config_hash"],
                    "stage": split,
                    "file": file,
                    "tokens_sha256": tokens_sha,
                }
                cache_key = (plan["config_hash"], tokens_sha)
                raw = root / "nll" / split / name / Path(file).with_suffix(".json")
                if not raw.exists():
                    if cache_key in cache:
                        src, old_id, published = cache[cache_key]
                        checked(src, published["raw_sha256"])
                        row = read(src)
                        if any(
                            row[k] != v
                            for k, v in {**key, "evaluation": old_id}.items()
                        ) or row["nll_sum"] != float(published["nll_sum"]):
                            raise ValueError(f"Published score mismatch: {src}")
                        payload = {
                            **row,
                            "source_kind": "reused",
                            "source_raw": str(src),
                            "source_sha256": published["raw_sha256"],
                        }
                    else:
                        if model is None:
                            print(
                                f"{model_id} loading CUDA model for {split}/{name}",
                                flush=True,
                            )
                            model = (
                                load_small_model(archive)
                                if model_id == SMALL
                                else load_model(archive, model_id)
                            )
                        tokens = np.fromfile(root / "assets" / file, dtype="<i4")
                        stats, logits = model.score(
                            tokens, plan["k8_layers"], v4_layers=plan["v4_layers"]
                        )
                        del logits
                        payload = {**stats, "source_kind": "new"}
                        print(
                            f"{model_id} {split}/{name}/{file} NLL={stats['mean_nll']:.8f}",
                            flush=True,
                        )
                    _freeze_json(raw, {**payload, **key, "evaluation": identity_sha})
                row = read(raw)
                nll = row["nll_sum"] / 1023
                if (
                    any(
                        row[k] != v
                        for k, v in {**key, "evaluation": identity_sha}.items()
                    )
                    or row["scored_tokens"] != 1023
                    or not math.isfinite(nll)
                    or nll < 0
                    or not math.isclose(row["mean_nll"], nll, rel_tol=1e-12)
                ):
                    raise ValueError(f"Invalid raw score: {raw}")
                if name == "early":
                    early_scores[file] = nll
                records.append(
                    dict(
                        split=split,
                        plan=name,
                        file=file,
                        title=doc["title"],
                        tokens_sha256=tokens_sha,
                        scored_tokens=1023,
                        nll_sum=row["nll_sum"],
                        mean_nll=nll,
                        ppl=math.exp(nll),
                        delta_nll_vs_early=nll - early_scores[file],
                        source_kind=row["source_kind"],
                        raw_sha256=digest(raw),
                    )
                )
            documents.extend(records)
            agg = summarize(records)
            if name == "early":
                early = agg
            comparisons.append(
                dict(
                    split=split,
                    plan=name,
                    mean_nll=agg["mean_nll"],
                    ppl=agg["ppl"],
                    delta_nll_vs_early=agg["mean_nll"] - early["mean_nll"],
                    delta_ppl_vs_early=agg["ppl"] - early["ppl"],
                    better_docs_vs_early=sum(
                        r["delta_nll_vs_early"] < 0 for r in records
                    ),
                    scored_tokens=agg["scored_tokens"],
                    config_hash=plan["config_hash"],
                    new_documents=agg["new"],
                    reused_documents=agg["reused"],
                )
            )
            print(
                f"{model_id} {split}/{name}: NLL={agg['mean_nll']:.9f} PPL={agg['ppl']:.6f} new={agg['new']}",
                flush=True,
            )
    export_csv(output / "comparison.csv", comparisons)
    export_csv(output / "document_nll.csv", documents)
    _freeze_json(
        output / "scoring_identity.json", {**identity, "identity_sha256": identity_sha}
    )
    print(
        f"{model_id} complete ({time.monotonic() - start:.1f}s after identity check)",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Per-model archive including plans.json and assets",
    )
    parser.add_argument(
        "--model-id", choices=(SMALL, "qwen3_4b", "qwen3_8b"), required=True
    )
    parser.add_argument(
        "--archive", type=Path, default=Path("/mnt/d/ai-hub-models/binaries/turboquant")
    )
    args = parser.parse_args()
    with (args.root / ".score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(
            args.root.resolve(),
            args.archive.resolve(),
            args.model_id,
            REPORTS / "flexible_gain_kv_gpu" / args.model_id,
        )
