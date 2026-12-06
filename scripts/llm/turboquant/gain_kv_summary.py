# SPDX-License-Identifier: BSD-3-Clause
"""Check the allocation against the original GPU errors and pool per-document NLL."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

EXPERIMENTS = Path(__file__).resolve().parent / "experiments"
REPORT = EXPERIMENTS / "gain_kv_gpu"
SOURCES = {
    "qwen3_1_7b": "relative_kv/attention_by_depth/layers.csv",
    "qwen3_4b": "group_kv_scaling/qwen3_4b/layer_errors.csv",
    "qwen3_8b": "group_kv_scaling/qwen3_8b/layer_errors.csv",
}
TIERS = ("high", "medium", "low")
METHODS = ("early", "ranked", "dp")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def summarize(model: str, source: str) -> list[dict]:
    folder = REPORT / model
    original = sorted(rows(EXPERIMENTS / source), key=lambda r: int(r["layer"]))
    layers = sorted(rows(folder / "layers.csv"), key=lambda r: int(r["layer"]))
    n = len(original)
    if any(
        [int(r["layer"]) for r in data] != list(range(n)) for data in (original, layers)
    ):
        raise ValueError(f"Unexpected layer IDs in {model}")
    costs = np.array(
        [
            [float(r[key]) for key in ("k8v4_pct", "k4v4_pct", "k4v2_pct")]
            for r in original
        ]
    )
    quotas = (n // 4, n // 4, n // 2)
    slots = np.repeat(np.arange(3), quotas)
    layer_ids, chosen_slots = linear_sum_assignment(costs[:, slots])
    optimum = costs[layer_ids, slots[chosen_slots]].mean()

    per_doc = rows(folder / "document_nll.csv")
    published = {(r["split"], r["plan"]): r for r in rows(folder / "comparison.csv")}
    output = []
    for split in ("validation", "test"):
        by_plan = {
            plan: sorted(
                (r for r in per_doc if r["split"] == split and r["plan"] == plan),
                key=lambda r: r["tokens_sha256"],
            )
            for plan in METHODS
        }
        anchor = by_plan["early"]
        for plan, docs in by_plan.items():
            tiers = [TIERS.index(r[f"{plan}_tier"]) for r in layers]
            if tuple(tiers.count(j) for j in range(3)) != quotas:
                raise ValueError(f"Precision count mismatch in {model}/{plan}")
            local = float(costs[np.arange(n), tiers].mean())
            if plan == "dp" and not math.isclose(local, optimum, abs_tol=1e-10):
                raise ValueError(
                    f"Assigned error exceeds independent minimum in {model}"
                )
            hashes = [r["tokens_sha256"] for r in docs]
            if (
                len(docs) != 8
                or len(set(hashes)) != 8
                or hashes != [r["tokens_sha256"] for r in anchor]
            ):
                raise ValueError(f"Unmatched documents in {model}/{split}/{plan}")
            if any(int(r["scored_tokens"]) != 1023 for r in docs):
                raise ValueError(f"Incorrect score length in {model}/{split}/{plan}")
            mean_nll = math.fsum(float(r["nll_sum"]) for r in docs) / 8184
            ppl = math.exp(mean_nll)
            ref = published[split, plan]
            for key, value in (("mean_nll", mean_nll), ("ppl", ppl)):
                if not math.isclose(float(ref[key]), value, rel_tol=1e-10):
                    raise ValueError(f"Inconsistent {key} in {model}/{split}/{plan}")
            better = sum(
                float(r["nll_sum"]) < float(a["nll_sum"])
                for r, a in zip(docs, anchor, strict=True)
            )
            measured = sum(r["source_kind"] == "new" for r in docs)
            reused = sum(r["source_kind"] == "reused" for r in docs)
            if measured + reused != 8 or (better, measured, reused) != (
                int(ref["better_docs_vs_early"]),
                int(ref["new_documents"]),
                int(ref["reused_documents"]),
            ):
                raise ValueError(
                    f"Inconsistent document counts in {model}/{split}/{plan}"
                )
            output.append(
                dict(
                    model=model,
                    split=split,
                    plan=plan,
                    local_error_pct=local,
                    mean_nll=mean_nll,
                    ppl=ppl,
                    scored_tokens=8184,
                    better_docs_vs_early=better,
                    new_documents=measured,
                    reused_documents=reused,
                )
            )
    return output


if __name__ == "__main__":
    data = [r for model, source in SOURCES.items() for r in summarize(model, source)]
    with (REPORT / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
