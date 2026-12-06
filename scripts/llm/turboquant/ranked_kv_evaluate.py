# SPDX-License-Identifier: BSD-3-Clause
"""Score the frozen error-ranked and Early K5/V3 allocations on matched GPU windows."""

from __future__ import annotations

import argparse
import csv
import fcntl
import math
import time
from pathlib import Path

import numpy as np
from adjacent_kv_inputs import checked, verify_inputs
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from evaluate_adjacent_kv import load_model
from evaluate_group_kv import checked_cohorts
from report_local_kv_scores import export_csv

from qai_hub_models.models.templates.llm.turboquant.config import get_profile

SCRIPTS = Path(__file__).resolve().parent
REPORT = SCRIPTS / "experiments/ranked_kv_gpu"
BASELINE_DOCUMENTS = SCRIPTS / "experiments/group_kv_budget/document_nll.csv"
BASELINE_ID = "63b9d908e6e35f19f6f1248083f1427ce0912c1929ecb6836384e9f8980a67d8"


def evaluate(root: Path, out: Path) -> None:
    start = time.monotonic()
    previous = root.parent / "group_kv_budget_20261202"
    baseline_file = previous / "evaluation_identity.json"
    checked(baseline_file, BASELINE_ID)
    baseline_identity = read(baseline_file)
    source_checks, runtime = verify_inputs(root.parent / "relative_kv_20261124")
    if any(baseline_identity.get(k) != value for k, value in runtime.items()):
        raise ValueError(
            "GPU runtime, weights or scorer differ from the original Early run"
        )
    for path in (root / "data_manifest.json", previous / "data_manifest.json"):
        checked(path, baseline_identity["input_hashes"]["data_manifest.json"])
    cohorts = checked_cohorts(root, source_checks)
    checked(
        BASELINE_DOCUMENTS,
        "a75c6fd56aedfe662ab1d457ff4d801a4d641a02728ff7cddb355eb6ce72aecf",
    )
    with BASELINE_DOCUMENTS.open(newline="") as stream:
        archived = {
            (r["split"], r["file"]): r
            for r in csv.DictReader(stream)
            if r["plan_id"] == "A"
        }

    plans = read(root / "plans.json")
    if set(plans) != {"early", "ranked"}:
        raise ValueError("Expected Early and error-ranked plans")
    for plan in plans.values():
        bits = plan["bits"]
        if (
            len(bits) != 28
            or [bits.count(pair) for pair in ([8, 4], [4, 4], [4, 2])] != [7, 7, 14]
            or sorted(plan["k8_layers"])
            != [i for i, (k, _) in enumerate(bits) if k == 8]
            or sorted(plan["v4_layers"])
            != [i for i, (_, v) in enumerate(bits) if v == 4]
            or get_profile(plan["profile"], layer_plan=plan).config_hash()
            != plan["config_hash"]
        ):
            raise ValueError("Invalid ranked-allocation evaluator inputs")
    identity = {
        "runtime": runtime,
        "early_reference": BASELINE_ID,
        "early_document_csv_sha256": digest(BASELINE_DOCUMENTS),
        "data_manifest_sha256": digest(root / "data_manifest.json"),
        "plans_sha256": digest(root / "plans.json"),
        "evaluation_script_sha256": digest(Path(__file__)),
        "load_model_sha256": digest(SCRIPTS / "evaluate_adjacent_kv.py"),
    }
    id_hash = _freeze_json(root / "evaluation_identity.json", identity)
    print(
        f"Checked model, software, Early and data. GPU {runtime['device']}.", flush=True
    )
    model = None
    comparison, individual = [], []
    for split in ("validation", "test"):
        baseline = {}
        for name in ("early", "ranked"):
            plan = plans[name]
            rows = []
            for doc in cohorts[split]:
                file = doc["file"]
                filename = Path(file).with_suffix(".json")
                raw = root / "nll" / split / name / filename
                keys = dict(
                    evaluation=id_hash,
                    plan=plan["config_hash"],
                    stage=split,
                    file=file,
                    tokens_sha256=doc["tokens_sha256"],
                )
                if name == "early":
                    old = previous / "nll" / split / "A" / filename
                    expected = archived[split, file]
                    checked(old, expected["raw_sha256"])
                    saved = read(old)
                    required = {
                        **keys,
                        "evaluation": BASELINE_ID,
                        "scored_tokens": 1023,
                        "nll_sum": float(expected["nll_sum"]),
                    }
                    if any(saved[k] != v for k, v in required.items()):
                        raise ValueError(f"Historical baseline mismatch: {old}")
                    _freeze_json(
                        raw,
                        {
                            **saved,
                            **keys,
                            "source_kind": "reused",
                            "source_sha256": expected["raw_sha256"],
                        },
                    )
                elif not raw.exists():
                    if model is None:
                        model = load_model(root.parent)
                    tokens = np.fromfile(root / "assets" / file, dtype="<i4")
                    stats, logits = model.score(
                        tokens, plan["k8_layers"], v4_layers=plan["v4_layers"]
                    )
                    del logits
                    _freeze_json(raw, {**keys, **stats, "source_kind": "new"})
                    print(
                        f"{split}/{name}/{file} NLL={stats['mean_nll']:.6f}", flush=True
                    )
                stats = read(raw)
                loss = stats["nll_sum"]
                if (
                    any(stats[k] != v for k, v in keys.items())
                    or stats["scored_tokens"] != 1023
                    or stats["source_kind"] != ("reused" if name == "early" else "new")
                    or not math.isfinite(loss)
                    or loss < 0
                    or not math.isclose(stats["mean_nll"], loss / 1023, rel_tol=1e-12)
                ):
                    raise ValueError(f"Invalid raw NLL: {raw}")
                nll = loss / stats["scored_tokens"]
                if name == "early":
                    baseline[file] = nll
                rows.append(
                    dict(
                        split=split,
                        plan=name,
                        file=file,
                        title=doc["title"],
                        tokens_sha256=doc["tokens_sha256"],
                        scored_tokens=1023,
                        nll_sum=loss,
                        mean_nll=nll,
                        ppl=math.exp(nll),
                        delta_nll_vs_early=nll - baseline[file],
                        source_kind=stats["source_kind"],
                        raw_sha256=digest(raw),
                    )
                )
            individual.extend(rows)
            n = sum(r["scored_tokens"] for r in rows)
            nll = math.fsum(r["nll_sum"] for r in rows) / n
            if name == "early":
                baseline_nll = nll
            comparison.append(
                dict(
                    split=split,
                    plan=name,
                    mean_nll=nll,
                    ppl=math.exp(nll),
                    delta_nll_vs_early=nll - baseline_nll,
                    delta_ppl_vs_early=math.exp(nll) - math.exp(baseline_nll),
                    better_docs_vs_early=sum(r["delta_nll_vs_early"] < 0 for r in rows),
                    scored_tokens=n,
                    config_hash=plan["config_hash"],
                )
            )
    export_csv(out / "comparison.csv", comparison)
    export_csv(out / "document_nll.csv", individual)
    _freeze_json(
        out / "scoring_identity.json", {**identity, "identity_sha256": id_hash}
    )
    print(f"Compared 32 records in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    with (args.root / ".score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args.root.resolve(), args.out.resolve())
