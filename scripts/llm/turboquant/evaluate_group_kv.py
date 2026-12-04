# SPDX-License-Identifier: BSD-3-Clause
"""Select a grouped K/V plan on validation before comparing it with Early on test."""

from __future__ import annotations

import argparse
import fcntl
import math
import time
from pathlib import Path

import numpy as np
from adjacent_kv_inputs import checked, reusable, verify_inputs
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from evaluate_adjacent_kv import load_model

from qai_hub_models.models.templates.llm.turboquant.config import get_profile

SCRIPTS = Path(__file__).resolve().parent
ORDER = ["A", "B", "C"]


def checked_cohorts(root: Path, original: list[dict]) -> dict:
    cohorts = read(root / "data_manifest.json")["windows"]
    for split in ("validation", "test"):
        docs = cohorts[split]
        if len(docs) != 8 or len({d["file"] for d in docs}) != 8:
            raise ValueError(f"Expected eight distinct windows for {split}")
        for doc in docs:
            p = root / "assets" / doc["file"]
            if (doc["tokens"], doc["scored_tokens"], p.stat().st_size) != (
                1024,
                1023,
                4096,
            ):
                raise ValueError(f"Invalid token count: {p}")
            checked(p, doc["tokens_sha256"])
    for new, old in zip(cohorts["validation"], original, strict=True):
        if any(new[k] != old[k] for k in ("file", "document_sha256", "tokens_sha256")):
            raise ValueError("Validation differs from the original cohort")
    both = cohorts["test"] + cohorts["validation"]
    if any(
        len({d[k] for d in both}) != 16 for k in ("document_sha256", "tokens_sha256")
    ):
        raise ValueError("Calibration-stage validation documents overlap test")
    return cohorts


def summarize(rows: list[dict]) -> dict:
    count = sum(r["scored_tokens"] for r in rows)
    total = math.fsum(r["nll_sum"] for r in rows)
    if count != 8 * 1023:
        raise ValueError("Incomplete scoring cohort")
    reused = sum(r["source_kind"] == "reused" for r in rows)
    return {
        "documents": {r["file"]: r["mean_nll"] for r in rows},
        "mean_nll": total / count,
        "nll_sum": total,
        "ppl": math.exp(total / count),
        "scored_tokens": count,
        "reused": reused,
        "new": len(rows) - reused,
    }


def evaluate(root: Path, prior: Path) -> None:
    started = time.monotonic()
    checked(
        root / "protocol.json",
        digest(SCRIPTS / "experiments/group_kv_budget/protocol.json"),
    )
    protocol = read(root / "protocol.json")
    plans = read(root / "plans.json")
    if protocol["candidates"] != ORDER or sorted(plans) != ORDER:
        raise ValueError("Expected frozen A, B, C plans")
    for name, plan in plans.items():
        bits = [pair for pair in protocol["group_masks"][name] for _ in range(7)]
        if (
            get_profile(plan["profile"], layer_plan=plan).config_hash()
            != plan["config_hash"]
            or plan["allocated_cache_bytes"] != 30_277_632
            or plan["bits"] != bits
            or plan["k8_layers"] != [i for i, (k, _) in enumerate(bits) if k == 8]
            or plan["v4_layers"] != [i for i, (_, v) in enumerate(bits) if v == 4]
        ):
            raise ValueError(f"Invalid K/V configuration for {name}")
    originals, historical_identity = verify_inputs(prior)
    cohorts = checked_cohorts(root, originals)
    identity = _freeze_json(
        root / "evaluation_identity.json",
        {
            **historical_identity,
            "input_hashes": {
                name: digest(root / name)
                for name in (
                    "protocol.json",
                    "plans.json",
                    "data_manifest.json",
                    "local_comparison.json",
                )
            },
            "software_sha256": {
                name: digest(SCRIPTS / name)
                for name in (
                    "evaluate_group_kv.py",
                    "evaluate_adjacent_kv.py",
                    "adjacent_kv_inputs.py",
                    "group_kv_plans.py",
                    "group_kv_data.py",
                )
            },
        },
    )
    verified_at = time.monotonic()
    print(f"Verified evaluator and cohorts {identity}", flush=True)
    model = None
    load_s = 0.0
    counters = {
        stage: {"invocation_new_forwards": 0, "new_forward_s": 0.0}
        for stage in ("validation", "test")
    }

    def score(stage: str, name: str) -> dict:
        nonlocal model, load_s
        plan = plans[name]
        rows = []
        for doc in cohorts[stage]:
            stem = Path(doc["file"]).stem + ".json"
            dest = root / "nll" / stage / name / stem
            key = {
                "evaluation": identity,
                "plan": plan["config_hash"],
                "tokens_sha256": doc["tokens_sha256"],
                "file": doc["file"],
                "stage": stage,
            }
            old = (
                reusable(prior, "early_07", plan, doc, historical_identity)
                if stage == "validation" and name == "A"
                else None
            )
            if old is not None:
                old_path = prior / "nll/validation/early" / stem
                _freeze_json(
                    dest,
                    {
                        **old,
                        **key,
                        "source_kind": "reused",
                        "source_plan_id": "early",
                        "source_raw_sha256": digest(old_path),
                    },
                )
            elif not dest.exists():
                if model is None:
                    before = time.monotonic()
                    model = load_model(prior.parent)
                    load_s = time.monotonic() - before
                tokens = np.fromfile(root / "assets" / doc["file"], dtype="<i4")
                stats, logits = model.score(
                    tokens, plan["k8_layers"], v4_layers=plan["v4_layers"]
                )
                del logits
                counters[stage]["invocation_new_forwards"] += 1
                counters[stage]["new_forward_s"] += stats["elapsed_s"]
                _freeze_json(dest, {**key, **stats, "source_kind": "new"})
            r = read(dest)
            if (
                any(r[k] != v for k, v in key.items())
                or r["source_kind"] != ("reused" if old is not None else "new")
                or r["scored_tokens"] != 1023
                or not math.isfinite(r["nll_sum"])
                or not math.isclose(r["mean_nll"], r["nll_sum"] / 1023, rel_tol=1e-12)
            ):
                raise ValueError(f"Invalid row: {dest}")
            rows.append(r)
        summary = summarize(rows)
        print(
            f"{stage}/{name} NLL={summary['mean_nll']:.8f} ({summary['reused']} prior)",
            flush=True,
        )
        return summary

    validation = {name: score("validation", name) for name in ORDER}
    ranking = sorted(
        ORDER, key=lambda name: (validation[name]["mean_nll"], ORDER.index(name))
    )
    winner = ranking[0]
    selection = {
        "identity": identity,
        "selected": winner,
        "selected_config_hash": plans[winner]["config_hash"],
    }
    decision_hash = _freeze_json(
        root / "validation_result.json",
        {
            **selection,
            "ranking": ranking,
            "summaries": validation,
        },
    )
    decided_at = time.monotonic()
    print(f"Validation decision frozen: {winner} ({decision_hash})", flush=True)
    test = {name: score("test", name) for name in dict.fromkeys(("A", winner))}
    _freeze_json(
        root / "test_result.json",
        {
            **selection,
            "decision_sha256": decision_hash,
            "summaries": test,
        },
    )
    if not (root / "timing.json").exists():
        _freeze_json(
            root / "timing.json",
            {
                "source_checks_s": verified_at - started,
                "model_load_s": load_s,
                "validation_wall_s": decided_at - verified_at,
                "test_wall_s": time.monotonic() - decided_at,
                "invocation_wall_s": time.monotonic() - started,
                "stages": counters,
                "resumed_new_rows": sum(
                    s["new"] for s in [*validation.values(), *test.values()]
                )
                - sum(s["invocation_new_forwards"] for s in counters.values()),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / ".score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(root, root.parent / "relative_kv_20261124")
