# SPDX-License-Identifier: BSD-3-Clause
"""Export the frozen group-budget selection and document-paired NLL comparisons."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from report_local_kv_scores import export_csv

OUT = Path(__file__).parent / "experiments/group_kv_budget"


def report(root: Path, out: Path) -> None:
    plans = read(root / "plans.json")
    docs = read(root / "data_manifest.json")["windows"]
    identity = digest(root / "evaluation_identity.json")
    for filename, expected_hash in read(root / "evaluation_identity.json")[
        "input_hashes"
    ].items():
        if digest(root / filename) != expected_hash:
            raise ValueError(f"Frozen input has changed: {filename}")
    decision = read(root / "validation_result.json")
    test = read(root / "test_result.json")
    selected = decision["selected"]
    if (
        selected != test["selected"]
        or decision["selected_config_hash"] != plans[selected]["config_hash"]
        or test["decision_sha256"] != digest(root / "validation_result.json")
        or test["selected_config_hash"] != decision["selected_config_hash"]
    ):
        raise ValueError("The test selection differs from the frozen winner")

    documents, comparisons = [], []
    for split, result, expected in (
        ("validation", decision, {"A", "B", "C"}),
        ("test", test, {"A", selected}),
    ):
        summaries = result["summaries"]
        if set(summaries) != expected or result["identity"] != identity:
            raise ValueError(f"Incomplete candidate roster or identity for {split}")
        if len(docs[split]) != 8 or len({d["tokens_sha256"] for d in docs[split]}) != 8:
            raise ValueError(f"Expected eight distinct {split} windows")
        means = {}
        for name in sorted(expected):
            plan = plans[name]
            summary = summaries[name]
            rows = []
            for doc in docs[split]:
                path = (
                    root / "nll" / split / name / Path(doc["file"]).with_suffix(".json")
                )
                record = read(path)
                fields = {
                    "stage": split,
                    "file": doc["file"],
                    "evaluation": identity,
                    "tokens_sha256": doc["tokens_sha256"],
                    "plan": plan["config_hash"],
                    "scored_tokens": 1023,
                }
                if any(record[k] != v for k, v in fields.items()):
                    raise ValueError(f"Raw score identity mismatch in {path}")
                mean = record["nll_sum"] / record["scored_tokens"]
                if not math.isclose(
                    mean, summary["documents"][doc["file"]], rel_tol=1e-12
                ):
                    raise ValueError(f"Document mean NLL mismatch in {path}")
                rows.append(
                    {
                        "split": split,
                        "plan_id": name,
                        "title": doc["title"],
                        "file": doc["file"],
                        "tokens_sha256": doc["tokens_sha256"],
                        "scored_tokens": record["scored_tokens"],
                        "nll_sum": record["nll_sum"],
                        "mean_nll": mean,
                        "ppl": math.exp(mean),
                        "nll_minus_A": mean - summaries["A"]["documents"][doc["file"]],
                        "source_kind": record["source_kind"],
                        "raw_sha256": digest(path),
                    }
                )
            count = sum(r["scored_tokens"] for r in rows)
            avg = math.fsum(r["nll_sum"] for r in rows) / count
            if count != 8184 or not math.isclose(
                avg, summary["mean_nll"], rel_tol=1e-12
            ):
                raise ValueError(f"Aggregate NLL mismatch for {split}/{name}")
            means[name] = avg
            comparisons.append(
                {
                    "split": split,
                    "plan_id": name,
                    "mean_k_bits": plan["key_average_bits"],
                    "mean_v_bits": plan["value_average_bits"],
                    "local_error_pct": plan["local_error_pct"],
                    "scored_tokens": count,
                    "mean_nll": avg,
                    "ppl": math.exp(avg),
                    "nll_minus_A": avg - means["A"],
                    "ppl_minus_A": math.exp(avg) - math.exp(means["A"]),
                    "documents_better_than_A": sum(r["nll_minus_A"] < 0 for r in rows),
                    "documents_worse_than_A": sum(r["nll_minus_A"] > 0 for r in rows),
                    "new_documents": sum(r["source_kind"] == "new" for r in rows),
                    "reused_documents": sum(r["source_kind"] == "reused" for r in rows),
                    "allocated_cache_bytes": plan["allocated_cache_bytes"],
                    "config_hash": plan["config_hash"],
                }
            )
            documents.extend(rows)
        if split == "validation" and selected != min(
            means, key=lambda n: (means[n], n)
        ):
            raise ValueError(
                "Winner differs from token-weighted NLL with A/B/C tie priority"
            )

    export_csv(out / "document_nll.csv", documents)
    export_csv(out / "comparison.csv", comparisons)
    _freeze_json(
        out / "selected_plan.json",
        {
            "plan_id": selected,
            "k8_layers": plans[selected]["k8_layers"],
            "v4_layers": plans[selected]["v4_layers"],
            "config_hash": plans[selected]["config_hash"],
            "validation_result_sha256": digest(root / "validation_result.json"),
            "test_result_sha256": digest(root / "test_result.json"),
            "evaluation_sha256": identity,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    report(args.root, args.out)
