# SPDX-License-Identifier: BSD-3-Clause
"""Score two frozen head masks and verify archived layer baselines on Qwen CUDA."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from adjacent_kv_inputs import checked
from allocation_offline_model import Model
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from evaluate_group_kv import checked_cohorts
from gain_kv_evaluate import (
    SMALL,
    TOOLS,
    archived_rows,
    history,
    load_model,
    load_small_model,
    verify_plans,
)
from head_kv_calibrate import MODELS, OUTPUT, PREVIOUS, STUDY
from head_kv_compare import summarize
from head_kv_plans import build_plans
from head_kv_replay import set_plan, wrap_model
from refinement_data import ARCHIVE
from report_local_kv_scores import export_csv


def inputs(mid: str, archive: Path, root: Path, output: Path) -> tuple:
    source = archive / "gain_kv_20261206" / mid
    published = read(PREVIOUS / mid / "scoring_identity.json")
    baseline, original, runtime, _ = history(archive, mid)
    if published["runtime"] != runtime or published["model_id"] != mid:
        raise ValueError("Model or CUDA mismatch")
    for path, key in (
        (TOOLS / "gain_kv_evaluate.py", "evaluation_script_sha256"),
        (TOOLS / "allocation_offline_model.py", "model_scorer_sha256"),
        (source / "plans.json", "plans_sha256"),
        (source / "data_manifest.json", "data_manifest_sha256"),
        (baseline / "data_manifest.json", "data_manifest_sha256"),
    ):
        checked(path, published[key])
    old = read(source / "plans.json")
    verify_plans(old, mid)
    if old != read(PREVIOUS / mid / "plans.json"):
        raise ValueError("Changed baseline plans")
    scores = read(root / "head_scores.json")
    cal = read(root / "calibration_identity.json")
    checked(root / "calibration_identity.json", scores["identity"])
    for name, sha in cal["scripts"].items():
        checked(TOOLS / name, sha)
    for name, sha in scores["documents_sha256"].items():
        checked(root / "calibration" / Path(name).with_suffix(".json"), sha)
    plans = build_plans(
        mid,
        np.asarray(scores["reference_energy"]),
        np.asarray(scores["error_sums"]),
        old,
    )
    _freeze_json(root / "plans.json", plans)
    for filename in ("plans.json", "head_scores.json", "calibration_identity.json"):
        checked(output / filename, digest(root / filename))
    cache = archived_rows(source, PREVIOUS / mid, published["identity_sha256"])
    cohorts = checked_cohorts(source, original)
    calibration = (
        archive
        / read(PREVIOUS / "protocol.json")["calibration_data_study"]
        / "data_manifest.json"
    )
    checked(calibration, cal["calibration_manifest_sha256"])
    docs = (
        read(calibration)["windows"]["calibration"]
        + cohorts["validation"]
        + cohorts["test"]
    )
    if any(
        len({d[key] for d in docs}) != 24
        for key in ("tokens_sha256", "document_sha256")
    ):
        raise ValueError("Overlapping cohorts")
    identity = {
        "model_id": mid,
        "runtime": runtime,
        "source_evaluation_sha256": published["identity_sha256"],
        "source_document_nll_sha256": digest(PREVIOUS / mid / "document_nll.csv"),
        "data_manifest_sha256": published["data_manifest_sha256"],
        "calibration_sha256": scores["identity"],
        "head_scores_sha256": digest(root / "head_scores.json"),
        "plans_sha256": digest(root / "plans.json"),
        "scorer_sha256": {
            name: digest(TOOLS / name)
            for name in (
                "allocation_offline_model.py",
                "local_kv_attention_scores.py",
                "head_kv_replay.py",
                "head_kv_evaluate.py",
                "head_kv_compare.py",
            )
        },
    }
    sha = _freeze_json(root / "evaluation_identity.json", identity)
    _freeze_json(output / "scoring_identity.json", identity)
    _freeze_json(output / "windows.json", {"calibration": docs[:8], **cohorts})
    return source, plans, cohorts, cache, sha


def verify_row(row: dict, key: dict) -> None:
    if (
        any(row[k] != v for k, v in key.items())
        or row["scored_tokens"] != 1023
        or not math.isfinite(row["nll_sum"])
        or row["nll_sum"] < 0
        or not math.isclose(row["mean_nll"], row["nll_sum"] / 1023, rel_tol=1e-12)
    ):
        raise ValueError(f"Invalid document score for {key}")


def score(model: Model, macros: list, plan: dict, path: Path) -> dict:
    set_plan(macros, plan["bits"])
    before = [m.calls for m in macros]
    stats, logits = model.score(np.fromfile(path, dtype="<i4"), [], v4_layers=[])
    del logits
    if any(m.calls - b != 1 for m, b in zip(macros, before, strict=True)):
        raise ValueError("Not all layers visited exactly once")
    stats["canonical_max_abs"] = {str(m.layer): m.max_abs for m in macros if m.check}
    if len(stats["canonical_max_abs"]) < 3 or any(
        x != 0 for x in stats["canonical_max_abs"].values()
    ):
        raise ValueError("Original attention output mismatch")
    return stats


@torch.inference_mode()
def evaluate(mid: str, archive: Path, root: Path, output: Path) -> None:
    start = time.monotonic()
    print(mid, "authenticating model, plans and data", flush=True)
    source, plans, cohorts, cache, identity = inputs(mid, archive, root, output)
    documents = []
    model = None
    parity_path = root / "fixed_parity.json"
    for split in ("validation", "test"):
        for name in ("early", "fixed", "head", "head_weighted"):
            plan = plans[name]
            for i, doc in enumerate(cohorts[split]):
                file = doc["file"]
                key = {
                    "stage": split,
                    "file": file,
                    "tokens_sha256": doc["tokens_sha256"],
                }
                if name in ("early", "fixed"):
                    old = plan["baseline_config_hash"]
                    raw, prev, pub = cache[old, doc["tokens_sha256"]]
                    checked(raw, pub["raw_sha256"])
                    row = read(raw)
                    verify_row(row, {**key, "plan": old, "evaluation": prev})
                    if row["nll_sum"] != float(pub["nll_sum"]):
                        raise ValueError(f"Historical record mismatch: {raw}")
                    if name == "fixed" and split == "validation" and i == 0:
                        parity_key = {
                            **key,
                            "plan": plan["config_hash"],
                            "evaluation": identity,
                            "baseline_sha256": digest(raw),
                        }
                        if not parity_path.exists():
                            print(mid, "loading CUDA replay", flush=True)
                            model = (
                                load_small_model(archive)
                                if mid == SMALL
                                else load_model(archive, mid)
                            )
                            macros = wrap_model(model)
                            stats = score(model, macros, plan, source / "assets" / file)
                            if stats["nll_sum"] != row["nll_sum"]:
                                raise ValueError(
                                    f"Fixed NLL mismatch: {stats} vs {row['nll_sum']}"
                                )
                            _freeze_json(parity_path, {**stats, **parity_key})
                        parity = read(parity_path)
                        verify_row(parity, {**parity_key, "nll_sum": row["nll_sum"]})
                        _freeze_json(output / "fixed_parity.json", parity)
                        print(mid, "Fixed exact parity", parity["mean_nll"], flush=True)
                else:
                    raw = root / "nll" / split / name / Path(file).with_suffix(".json")
                    key.update(plan=plan["config_hash"], evaluation=identity)
                    if not raw.exists():
                        if model is None:
                            model = (
                                load_small_model(archive)
                                if mid == SMALL
                                else load_model(archive, mid)
                            )
                            macros = wrap_model(model)
                        stats = score(model, macros, plan, source / "assets" / file)
                        _freeze_json(raw, {**key, **stats})
                    row = read(raw)
                    verify_row(row, key)
                    if any(x != 0 for x in row["canonical_max_abs"].values()):
                        raise ValueError("Replayed head mismatch")
                    print(
                        mid,
                        split,
                        name,
                        file,
                        round(row["mean_nll"], 8),
                        round(row["elapsed_s"], 2),
                        "s",
                        flush=True,
                    )
                documents.append(
                    dict(
                        split=split,
                        plan=name,
                        file=file,
                        title=doc["title"],
                        tokens_sha256=doc["tokens_sha256"],
                        scored_tokens=row["scored_tokens"],
                        nll_sum=row["nll_sum"],
                        mean_nll=row["mean_nll"],
                        ppl=math.exp(row["mean_nll"]),
                        config_hash=plan["config_hash"],
                        source_kind="reused" if name in ("early", "fixed") else "new",
                        raw_sha256=digest(raw),
                    )
                )

    comparison, paired = summarize(documents, plans)
    export_csv(output / "document_nll.csv", documents)
    export_csv(output / "comparison.csv", comparison)
    export_csv(output / "paired.csv", paired)
    print(
        mid,
        "complete",
        round(time.monotonic() - start, 2),
        [(row["plan"], row["ppl"]) for row in comparison if row["split"] == "test"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    evaluate(
        args.model, args.archive, args.archive / STUDY / args.model, OUTPUT / args.model
    )
