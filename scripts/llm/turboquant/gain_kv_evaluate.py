# SPDX-License-Identifier: BSD-3-Clause
"""Evaluate frozen Early and DP masks on CUDA."""

from __future__ import annotations

import argparse
import csv
import fcntl
import math
import time
from pathlib import Path

import numpy as np
import torch
from adjacent_kv_inputs import checked, verify_inputs
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from evaluate_adjacent_kv import load_model as load_small_model
from evaluate_group_kv import checked_cohorts
from group_scaling_evaluate import PRIOR_HASHES, load_model, verified_history
from report_local_kv_scores import export_csv

from qai_hub_models.models.templates.llm.turboquant.config import (
    mixed_kv_allocation_plan,
)

TOOLS = Path(__file__).resolve().parent
REPORTS = TOOLS / "experiments"
SMALL = "qwen3_1_7b"
STRATEGIES = ("early", "dp")


def archived_rows(source: Path, report: Path, identity: str) -> dict:
    """Index published rows by exact mask and tokens; verify raw bytes upon reuse."""
    checked(source / "evaluation_identity.json", identity)
    plans = read(source / "plans.json")
    rows = {}
    with (report / "document_nll.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            stage = row.get("split", "validation")
            name = row.get("plan") or row["plan_id"]
            sha = plans[name]["config_hash"]
            if row.get("config_hash", sha) != sha:
                raise ValueError(f"Published row and plan disagree: {row}")
            raw = source / "nll" / stage / name / Path(row["file"]).with_suffix(".json")
            rows[sha, row["tokens_sha256"]] = (raw, identity, row)
    return rows


def history(archive: Path, model_id: str) -> tuple[Path, list, dict, dict]:
    if model_id == SMALL:
        original, runtime = verify_inputs(archive / "relative_kv_20261124")
        baseline = archive / "group_kv_budget_20261202"
        report = REPORTS / "group_kv_budget"
        identity = "63b9d908e6e35f19f6f1248083f1427ce0912c1929ecb6836384e9f8980a67d8"
        checked(baseline / "evaluation_identity.json", identity)
        meta = read(baseline / "evaluation_identity.json")
        if any(meta.get(k) != v for k, v in runtime.items()):
            raise ValueError("CUDA replay differs from the original Early run")
        checked(
            TOOLS / "evaluate_adjacent_kv.py",
            "49c4be102d511c6e9c7b67b733a6d19840153a15834ba5db4bcf876b88e2ee2a",
        )
        checked(
            report / "document_nll.csv",
            "a75c6fd56aedfe662ab1d457ff4d801a4d641a02728ff7cddb355eb6ce72aecf",
        )
        for name, sha in meta["input_hashes"].items():
            checked(baseline / name, sha)
        adjacent = archive / "adjacent_kv_20261124"
        adjacent_id = read(adjacent / "evaluation_identity.json")
        if any(adjacent_id[k] != v for k, v in runtime.items()):
            raise ValueError("Adjacent-mask replay identity differs from calibration")
        checked(adjacent / "plans.json", adjacent_id["plans_sha256"])
        rows = archived_rows(
            adjacent,
            REPORTS / "adjacent_kv",
            "3eff8d17d24897d17fb2ba832f2b0d7987353a3fadc347f828d029ec948556ca",
        )
        rows.update(archived_rows(baseline, report, identity))
        return baseline, original, runtime, rows

    adjacent = archive / "adjacent_kv_scaling_20261124" / model_id
    verified_history(adjacent, archive, model_id)
    baseline = archive / "group_kv_scaling_20261204" / model_id
    report = REPORTS / "group_kv_scaling" / model_id
    group_identity = read(baseline / "evaluation_identity.json")
    for filename, sha in group_identity["software_sha256"].items():
        checked(TOOLS / filename, sha)
    for filename, sha in group_identity["input_hashes"].items():
        checked(baseline / filename, sha)
    original = read(adjacent / "data_identity.json")["windows"]["validation"]
    rows = archived_rows(
        adjacent, REPORTS / "adjacent_kv_scaling" / model_id, PRIOR_HASHES[model_id][0]
    )
    rows.update(
        archived_rows(
            baseline, report, read(report / "selection.json")["scorer_sha256"]
        )
    )
    return baseline, original, read(adjacent / "evaluation_identity.json"), rows


def verify_plans(plans: dict, model_id: str) -> None:
    size = 28 if model_id == SMALL else 36
    if set(plans) != set(STRATEGIES):
        raise ValueError("Expected Early and DP masks")
    for name in STRATEGIES:
        plan = plans[name]
        bits = plan["bits"]
        if (
            len(bits) != size
            or [bits.count(pair) for pair in ([8, 4], [4, 4], [4, 2])]
            != [size // 4, size // 4, size // 2]
            or mixed_kv_allocation_plan(bits)["config_hash"] != plan["config_hash"]
            or [i for i, (k, _) in enumerate(bits) if k == 8]
            != sorted(plan["k8_layers"])
            or [i for i, (_, v) in enumerate(bits) if v == 4]
            != sorted(plan["v4_layers"])
        ):
            raise ValueError(f"Invalid {model_id}/{name} K5/V3 mask")


def evaluate(root: Path, archive: Path, out: Path, model_id: str) -> None:
    started = time.monotonic()
    plans = read(root / "plans.json")
    verify_plans(plans, model_id)
    baseline, original, runtime, cache = history(archive, model_id)
    if digest(root / "data_manifest.json") != digest(baseline / "data_manifest.json"):
        raise ValueError(f"Evaluation windows differ from {baseline}")
    cohorts = checked_cohorts(root, original)
    identity = {
        "model_id": model_id,
        "runtime": runtime,
        "cohort_source": str(baseline),
        "data_manifest_sha256": digest(root / "data_manifest.json"),
        "plans_sha256": digest(root / "plans.json"),
        "evaluation_script_sha256": digest(Path(__file__)),
        "model_scorer_sha256": digest(TOOLS / "allocation_offline_model.py"),
    }
    identity_sha = _freeze_json(root / "evaluation_identity.json", identity)
    print(
        f"{model_id} authenticated {torch.cuda.get_device_name()}, {identity_sha}",
        flush=True,
    )
    model = None
    comparisons, documents = [], []
    load_s = 0.0
    baseline_docs = {}
    for split in ("validation", "test"):
        for name in STRATEGIES:
            plan = plans[name]
            rows = []
            for doc in cohorts[split]:
                file = doc["file"]
                raw = root / "nll" / split / name / Path(file).with_suffix(".json")
                cache_key = (plan["config_hash"], doc["tokens_sha256"])
                key = dict(
                    plan=cache_key[0],
                    stage=split,
                    file=file,
                    tokens_sha256=cache_key[1],
                    evaluation=identity_sha,
                )
                if not raw.is_file():
                    if cache_key in cache:
                        source, source_id, published = cache[cache_key]
                        checked(source, published["raw_sha256"])
                        row = read(source)
                        match = {**key, "evaluation": source_id}
                        if (
                            any(row[k] != v for k, v in match.items())
                            or row["nll_sum"] != float(published["nll_sum"])
                            or row["scored_tokens"] != int(published["scored_tokens"])
                        ):
                            raise ValueError(
                                f"Historical NLL record mismatch: {source}"
                            )
                        payload = {
                            **row,
                            **key,
                            "source_kind": "reused",
                            "source_raw": str(source),
                            "source_sha256": published["raw_sha256"],
                        }
                    else:
                        if model is None:
                            t0 = time.monotonic()
                            model = (
                                load_small_model(archive)
                                if model_id == SMALL
                                else load_model(archive, model_id)
                            )
                            load_s = time.monotonic() - t0
                        tokens = np.fromfile(root / "assets" / file, dtype="<i4")
                        stats, logits = model.score(
                            tokens, plan["k8_layers"], v4_layers=plan["v4_layers"]
                        )
                        del logits
                        payload = {**stats, **key, "source_kind": "new"}
                        print(
                            f"{model_id} {split}/{name}/{file}: {stats['mean_nll']:.7f}",
                            flush=True,
                        )
                    _freeze_json(raw, payload)
                row = read(raw)
                loss = row["nll_sum"]
                if (
                    any(row[k] != v for k, v in key.items())
                    or row["scored_tokens"] != 1023
                    or not math.isfinite(loss)
                    or loss < 0
                    or not math.isclose(row["mean_nll"], loss / 1023, rel_tol=1e-12)
                ):
                    raise ValueError(f"Invalid score: {raw}")
                if name == "early":
                    baseline_docs[file] = loss / 1023
                record = dict(
                    split=split,
                    plan=name,
                    file=file,
                    title=doc["title"],
                    tokens_sha256=cache_key[1],
                    scored_tokens=1023,
                    nll_sum=loss,
                    mean_nll=loss / 1023,
                    ppl=math.exp(loss / 1023),
                    delta_nll_vs_early=loss / 1023 - baseline_docs[file],
                    source_kind=row["source_kind"],
                    raw_sha256=digest(raw),
                )
                rows.append(record)
                cache[cache_key] = (raw, identity_sha, record)
            documents.extend(rows)
            count = sum(r["scored_tokens"] for r in rows)
            nll = math.fsum(r["nll_sum"] for r in rows) / count
            if name == "early":
                early_nll = nll
            new = sum(r["source_kind"] == "new" for r in rows)
            comparisons.append(
                dict(
                    split=split,
                    plan=name,
                    mean_nll=nll,
                    ppl=math.exp(nll),
                    delta_nll_vs_early=nll - early_nll,
                    delta_ppl_vs_early=math.exp(nll) - math.exp(early_nll),
                    better_docs_vs_early=sum(r["delta_nll_vs_early"] < 0 for r in rows),
                    scored_tokens=count,
                    config_hash=plan["config_hash"],
                    new_documents=new,
                    reused_documents=len(rows) - new,
                )
            )
            print(
                f"{model_id} {split}/{name}: mean NLL={nll:.9f}, new={new}", flush=True
            )
    export_csv(out / "comparison.csv", comparisons)
    export_csv(out / "document_nll.csv", documents)
    _freeze_json(
        out / "scoring_identity.json", {**identity, "identity_sha256": identity_sha}
    )
    if not (root / "timing.json").exists():
        _freeze_json(
            root / "timing.json",
            {
                "load_s_this_invocation": load_s,
                "wall_s_this_invocation": time.monotonic() - started,
                "new_forward_s_total": math.fsum(
                    read(p)["elapsed_s"]
                    for p in (root / "nll").glob("*/*/*.json")
                    if read(p)["source_kind"] == "new"
                ),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Per-model plans/data directory"
    )
    parser.add_argument(
        "--model-id", choices=(SMALL, "qwen3_4b", "qwen3_8b"), required=True
    )
    parser.add_argument(
        "--archive", type=Path, default=Path("/mnt/d/ai-hub-models/binaries/turboquant")
    )
    parser.add_argument("--out", type=Path, help="Per-model compact report directory")
    args = parser.parse_args()
    with (args.root / ".score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(
            args.root.resolve(),
            args.archive.resolve(),
            args.out or REPORTS / "gain_kv_gpu" / args.model_id,
            args.model_id,
        )
