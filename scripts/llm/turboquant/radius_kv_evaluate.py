# SPDX-License-Identifier: BSD-3-Clause
"""Select one fixed-radius KV mask on validation; score Fixed and the winner on fresh test."""

from __future__ import annotations

import argparse
import fcntl
import math
from collections import Counter
from pathlib import Path

import numpy as np
from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from evaluate_group_kv import checked_cohorts, summarize
from flexible_gain_kv_evaluate import verified_inputs
from gain_kv_evaluate import (
    REPORTS,
    SMALL,
    archived_rows,
    load_model,
    load_small_model,
)
from report_local_kv_scores import export_csv

from qai_hub_models.models.templates.llm.turboquant.config import (
    mixed_kv_allocation_plan,
)

DELTAS = {"fixed": 0, "m2": -2, "m1": -1, "p1": 1, "p2": 2}
HIGH, MEDIUM, LOW = (8, 4), (4, 4), (4, 2)


def authenticate(root: Path, archive: Path, model_id: str, plans: dict) -> tuple:
    previous = archive / "flexible_gain_kv_20261206" / model_id
    report = REPORTS / "flexible_gain_kv_gpu" / model_id
    old_plans = read(previous / "plans.json")
    old_cohorts, old_identity, cache = verified_inputs(
        previous, archive, model_id, old_plans
    )
    published = read(report / "scoring_identity.json")
    if old_identity != {k: v for k, v in published.items() if k != "identity_sha256"}:
        raise ValueError(f"Historical CUDA model or scorer changed in {model_id}")
    cache.update(archived_rows(previous, report, published["identity_sha256"]))
    checked(
        root / "plans.json", digest(REPORTS / "radius_kv_gpu" / model_id / "plans.json")
    )
    checked(
        root.parent / "protocol.json",
        digest(REPORTS / "radius_kv_gpu" / "protocol.json"),
    )
    if (
        set(plans) != set(DELTAS)
        or plans["fixed"]["bits"] != old_plans["fixed"]["bits"]
    ):
        raise ValueError(f"Different radius or anchor for {model_id}")
    fixed = [tuple(pair) for pair in plans["fixed"]["bits"]]
    for name, d in DELTAS.items():
        plan = plans[name]
        bits = [tuple(pair) for pair in plan["bits"]]
        changes = Counter((a, b) for a, b in zip(fixed, bits, strict=True) if a != b)
        expected = (
            {(MEDIUM, HIGH): d, (MEDIUM, LOW): 2 * d}
            if d > 0
            else {(HIGH, MEDIUM): -d, (LOW, MEDIUM): -2 * d}
        )
        if (
            changes != Counter(expected)
            or sum(k + v for k, v in bits) != 8 * len(fixed)
            or plan["config_hash"] != mixed_kv_allocation_plan(bits)["config_hash"]
            or [i for i, (k, _) in enumerate(bits) if k == 8] != plan["k8_layers"]
            or [i for i, (_, v) in enumerate(bits) if v == 4] != plan["v4_layers"]
        ):
            raise ValueError(f"Invalid radius mask for {model_id}/{name}")
    identity = {
        "model_id": model_id,
        "runtime": old_identity["runtime"],
        "source_evaluation_sha256": published["identity_sha256"],
        "source_document_scores_sha256": digest(report / "document_nll.csv"),
        "model_scorer_sha256": old_identity["model_scorer_sha256"],
        "evaluation_script_sha256": digest(Path(__file__)),
        "plans_sha256": digest(root / "plans.json"),
        "protocol_sha256": digest(root.parent / "protocol.json"),
        "validation_token_hashes": [
            d["tokens_sha256"] for d in old_cohorts["validation"]
        ],
    }
    return previous, old_cohorts, identity, cache


def evaluate(root: Path, archive: Path, model_id: str, output: Path) -> None:
    plans = read(root / "plans.json")
    previous, original, identity, cache = authenticate(root, archive, model_id, plans)
    evaluation = _freeze_json(root / "evaluation_identity.json", identity)
    model = None
    documents, comparisons = [], []
    names = list(DELTAS)
    for split in ("validation", "test"):
        if split == "validation":
            assets = previous / "assets"
            docs = original["validation"]
            reuse_counts = {
                p: sum(
                    (plans[p]["config_hash"], d["tokens_sha256"]) in cache for d in docs
                )
                for p in names
            }
            print(f"{model_id} validation cached documents: {reuse_counts}", flush=True)
        else:
            manifest = root / "data_manifest.json"
            checked(manifest, digest(output / "data_manifest.json"))
            cohorts = checked_cohorts(root, original["validation"])
            docs = cohorts["test"]
            old_docs = original["validation"] + original["test"]
            for k in ("tokens_sha256", "document_sha256"):
                if {d[k] for d in docs} & {d[k] for d in old_docs}:
                    raise ValueError(f"Test overlaps previous cohorts by {k}")
            assets = root / "assets"
            test_identity = {
                "evaluation": evaluation,
                "data_manifest_sha256": digest(manifest),
                "selection_sha256": digest(root / "selection.json"),
                "test_token_hashes": [d["tokens_sha256"] for d in docs],
            }
            _freeze_json(root / "test_identity.json", test_identity)
            _freeze_json(output / "test_identity.json", test_identity)
        for name in names:
            plan = plans[name]
            records = []
            for doc in docs:
                file = doc["file"]
                key = dict(
                    stage=split,
                    file=file,
                    plan=plan["config_hash"],
                    tokens_sha256=doc["tokens_sha256"],
                )
                raw = root / "nll" / split / name / Path(file).with_suffix(".json")
                if not raw.is_file():
                    hit = (
                        cache.get((key["plan"], key["tokens_sha256"]))
                        if split == "validation"
                        else None
                    )
                    if hit:
                        source, source_identity, published = hit
                        checked(source, published["raw_sha256"])
                        stats = read(source)
                        if (
                            any(
                                stats[k] != v
                                for k, v in {
                                    **key,
                                    "evaluation": source_identity,
                                }.items()
                            )
                            or stats["nll_sum"] != float(published["nll_sum"])
                            or stats["scored_tokens"] != 1023
                        ):
                            raise ValueError(f"Unverified cache {source}")
                        stats = {
                            **stats,
                            "source_kind": "reused",
                            "source_raw": str(source),
                            "source_sha256": published["raw_sha256"],
                        }
                    else:
                        if model is None:
                            print(
                                f"{model_id} loading authenticated W4A16 CUDA model",
                                flush=True,
                            )
                            model = (
                                load_small_model(archive)
                                if model_id == SMALL
                                else load_model(archive, model_id)
                            )
                        checked(assets / file, key["tokens_sha256"])
                        tokens = np.fromfile(assets / file, dtype="<i4")
                        stats, logits = model.score(
                            tokens, plan["k8_layers"], v4_layers=plan["v4_layers"]
                        )
                        del logits
                        stats = {**stats, "source_kind": "new"}
                        print(
                            f"{model_id} {split}/{name}/{file} NLL={stats['mean_nll']:.8f}",
                            flush=True,
                        )
                    _freeze_json(raw, {**stats, **key, "evaluation": evaluation})
                r = read(raw)
                nll = r["nll_sum"] / 1023
                if (
                    any(r[k] != v for k, v in {**key, "evaluation": evaluation}.items())
                    or r["scored_tokens"] != 1023
                    or r["source_kind"] not in ("new", "reused")
                    or not math.isfinite(nll)
                    or nll < 0
                    or not math.isclose(nll, r["mean_nll"], rel_tol=1e-12)
                ):
                    raise ValueError(f"Invalid score {raw}")
                records.append(
                    dict(
                        split=split,
                        plan=name,
                        file=file,
                        title=doc["title"],
                        tokens_sha256=key["tokens_sha256"],
                        scored_tokens=1023,
                        nll_sum=r["nll_sum"],
                        mean_nll=nll,
                        ppl=math.exp(nll),
                        source_kind=r["source_kind"],
                        raw_sha256=digest(raw),
                    )
                )
            agg = summarize(records)
            comparisons.append(
                dict(
                    split=split,
                    plan=name,
                    delta=DELTAS[name],
                    scored_tokens=agg["scored_tokens"],
                    nll_sum=agg["nll_sum"],
                    mean_nll=agg["mean_nll"],
                    ppl=agg["ppl"],
                    config_hash=plan["config_hash"],
                    new_documents=agg["new"],
                    reused_documents=agg["reused"],
                )
            )
            documents.extend(records)
            print(
                f"{model_id} {split}/{name}: NLL={agg['mean_nll']:.9f} PPL={agg['ppl']:.6f} new={agg['new']}",
                flush=True,
            )
        if split == "validation":
            best = min(
                comparisons,
                key=lambda a: (
                    a["mean_nll"],
                    a["plan"] != "fixed",
                    abs(a["delta"]),
                    a["delta"],
                ),
            )
            winner = best["plan"]
            selection = {
                "model_id": model_id,
                "winner": winner,
                "delta": best["delta"],
                "config_hash": best["config_hash"],
                "evaluation_sha256": evaluation,
                "validation": {r["plan"]: r["mean_nll"] for r in comparisons},
                "validation_raw_sha256": {
                    n: [r["raw_sha256"] for r in documents if r["plan"] == n]
                    for n in names
                },
            }
            for folder in (root, output):
                _freeze_json(folder / "selection.json", selection)
            print(f"{model_id} winner frozen: {winner}", flush=True)
            names = ["fixed"] if winner == "fixed" else ["fixed", winner]
    export_csv(output / "comparison.csv", comparisons)
    export_csv(output / "document_nll.csv", documents)
    _freeze_json(
        output / "scoring_identity.json", {**identity, "identity_sha256": evaluation}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", required=True, type=Path, help="Per-model archive directory"
    )
    p.add_argument(
        "--archive", type=Path, default=Path("/mnt/d/ai-hub-models/binaries/turboquant")
    )
    p.add_argument("--model-id", required=True, choices=(SMALL, "qwen3_4b", "qwen3_8b"))
    a = p.parse_args()
    with (a.root / ".score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(
            a.root.resolve(),
            a.archive.resolve(),
            a.model_id,
            REPORTS / "radius_kv_gpu" / a.model_id,
        )
