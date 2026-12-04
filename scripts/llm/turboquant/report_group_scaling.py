# SPDX-License-Identifier: BSD-3-Clause
"""Export grouped K5/V3 results after reproducing the validation decisions from raw scores."""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from report_local_kv_scores import export_csv

ANCHOR = "H1_M2"
REPORT = Path(__file__).parent / "experiments/group_kv_scaling"
MODELS = ("qwen3_4b", "qwen3_8b")


def report_model(root: Path, out: Path) -> None:
    plans = read(root / "plans.json")
    roster = {f"H{h}_M{m}" for h, m in itertools.permutations(range(1, 5), 2)}
    if set(plans) != roster or len({p["config_hash"] for p in plans.values()}) != 12:
        raise ValueError("Expected twelve distinct K5/V3 deployments")
    identity = digest(root / "evaluation_identity.json")
    evaluator = read(root / "evaluation_identity.json")
    for filename, fingerprint in evaluator["input_hashes"].items():
        if digest(root / filename) != fingerprint:
            raise ValueError(f"Evaluation input changed: {filename}")
    cohorts = read(root / "data_manifest.json")["windows"]
    decision = read(root / "validation_result.json")
    heldout = read(root / "test_result.json")
    local = min(roster, key=lambda p: (plans[p]["local_error_pct"], p != ANCHOR, p))
    if heldout["decision_sha256"] != digest(root / "validation_result.json") or any(
        heldout[k] != decision[k]
        for k in ("anchor", "selected", "restricted_selected", "local_best")
    ):
        raise ValueError("Test scores are not linked to the frozen decision")
    all_docs, comparisons = [], []
    for split, result in (("validation", decision), ("test", heldout)):
        expected = (
            roster
            if split == "validation"
            else {ANCHOR, decision["selected"], decision["restricted_selected"]}
        )
        if result["identity"] != identity or set(result["summaries"]) != expected:
            raise ValueError(f"Incomplete {split} roster or mismatched scorer identity")
        cohort = cohorts[split]
        if len(cohort) != 8 or len({d["tokens_sha256"] for d in cohort}) != 8:
            raise ValueError(f"Expected eight distinct {split} documents")
        means = {}
        for name in [ANCHOR, *sorted(expected - {ANCHOR})]:
            plan = plans[name]
            rows = []
            for doc in cohort:
                path = (
                    root / "nll" / split / name / Path(doc["file"]).with_suffix(".json")
                )
                raw = read(path)
                loss = raw["nll_sum"]
                if (
                    (
                        raw["stage"],
                        raw["evaluation"],
                        raw["plan"],
                        raw["file"],
                        raw["tokens_sha256"],
                        raw["scored_tokens"],
                    )
                    != (
                        split,
                        identity,
                        plan["config_hash"],
                        doc["file"],
                        doc["tokens_sha256"],
                        1023,
                    )
                    or not math.isfinite(loss)
                    or loss < 0
                ):
                    raise ValueError(f"Invalid raw score: {path}")
                mean = loss / raw["scored_tokens"]
                if not math.isclose(
                    mean,
                    result["summaries"][name]["documents"][doc["file"]],
                    rel_tol=1e-12,
                ):
                    raise ValueError(f"Per-document score mismatch: {path}")
                rows.append(
                    {
                        "split": split,
                        "plan_id": name,
                        "file": doc["file"],
                        "title": doc["title"],
                        "tokens_sha256": doc["tokens_sha256"],
                        "scored_tokens": raw["scored_tokens"],
                        "nll_sum": loss,
                        "mean_nll": mean,
                        "ppl": math.exp(mean),
                        "nll_minus_early": mean
                        - result["summaries"][ANCHOR]["documents"][doc["file"]],
                        "source_kind": raw["source_kind"],
                        "raw_sha256": digest(path),
                    }
                )
            total = sum(r["scored_tokens"] for r in rows)
            means[name] = mean = math.fsum(r["nll_sum"] for r in rows) / total
            saved = result["summaries"][name]
            if (
                total != 8184
                or total != saved["scored_tokens"]
                or not math.isclose(mean, saved["mean_nll"], rel_tol=1e-12)
            ):
                raise ValueError(f"Aggregate mismatch: {split}/{name}")
            comparisons.append(
                {
                    "split": split,
                    "plan_id": name,
                    "local_error_pct": plan["local_error_pct"],
                    "mean_nll": mean,
                    "ppl": math.exp(mean),
                    "delta_nll_vs_early": mean - means[ANCHOR],
                    "better_docs_vs_early": sum(r["nll_minus_early"] < 0 for r in rows),
                    "scored_tokens": total,
                    "new": saved["new"],
                    "reused": saved["reused"],
                    "cache_bytes": plan["allocated_cache_bytes"],
                    "config_hash": plan["config_hash"],
                }
            )
            all_docs.extend(rows)
        if split == "validation":
            ranking = sorted(roster, key=lambda n: (means[n], n != ANCHOR, n))
            restricted = next(n for n in ranking if n in (ANCHOR, local))
            if (ranking[0], restricted, local) != (
                decision["selected"],
                decision["restricted_selected"],
                decision["local_best"],
            ):
                raise ValueError(
                    "Validation rankings disagree with the frozen selection"
                )
    export_csv(out / "comparison.csv", comparisons)
    export_csv(out / "document_nll.csv", all_docs)
    _freeze_json(
        out / "selection.json",
        {
            "early": ANCHOR,
            "local_best": local,
            "validation_ranking": ranking,
            "restricted_winner": restricted,
            "full_winner": ranking[0],
            "scorer_sha256": identity,
            "validation_sha256": digest(root / "validation_result.json"),
            "test_sha256": digest(root / "test_result.json"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model-id", choices=MODELS, required=True)
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    report_model(args.root / args.model_id, args.out / args.model_id)
