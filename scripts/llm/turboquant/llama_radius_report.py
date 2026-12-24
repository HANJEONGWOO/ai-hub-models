# SPDX-License-Identifier: BSD-3-Clause
"""Audit raw next-token losses, selections and paired Llama KV comparisons."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from compare_cross_model_budgets import digest, read
from llama_radius_figure import MODELS, OFFSETS, PLANS, REPORT, SPLITS, plot
from report_local_kv_scores import export_csv


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def verify_model(root: Path, report: Path, model: str) -> tuple[list[dict], list[dict]]:
    """Check every observed NLL, matching masks, input hashes and validation freeze."""
    out = report / model
    archive = root / model
    selection = read(out / "selection.json")
    winner = selection["winner"]
    plans = read(out / "plans.json")["plans"]
    inputs = read(report / "data_manifest.json")["windows"]
    identity = read(out / "scoring_identity.json")
    sha = digest(out / "scoring_identity.json")
    for filename in ("plans.json", "scoring_identity.json", "selection.json"):
        if digest(out / filename) != digest(archive / filename):
            raise ValueError(f"Mismatched archive artifact {filename}")
    if (
        selection["evaluation"] != sha
        or selection["config_hash"] != plans[winner]["config_hash"]
        or digest(out / "plans.json") != identity["plans_sha256"]
        or digest(report / "data_manifest.json") != identity["data_manifest_sha256"]
        or digest(root / "data_manifest.json") != identity["data_manifest_sha256"]
        or any(
            digest(Path(__file__).with_name(name)) != expected
            for name, expected in identity["code_sha256"].items()
        )
    ):
        raise ValueError("Invalid scoring or selection provenance")
    records = rows(out / "document_nll.csv")
    lookup = {(r["split"], r["plan"], r["file"]): r for r in records}
    aggregated = rows(out / "comparison.csv")
    totals = {(r["split"], r["plan"]): r for r in aggregated}
    if (
        len(records) != len(lookup)
        or len(lookup) != len(PLANS) * 16
        or len(aggregated) != len(totals)
        or len(totals) != len(PLANS) * 2
        or [r["raw_sha256"] for r in records if r["split"] == "validation"]
        != selection["validation_raw_sha256"]
    ):
        raise ValueError(f"Duplicate, changed or missing records for {model}")
    summary, comparisons = [], []
    draws = np.random.default_rng(42).integers(0, 8, size=(20_000, 8))
    for split in SPLITS:
        by_plan = {}
        frozen = digest(out / "selection.json") if split == "test" else None
        for name in PLANS:
            plan = plans[name]
            losses = []
            for doc in inputs[split]:
                file = doc["file"]
                row = lookup[split, name, file]
                path = archive / "nll" / split / name / (Path(file).stem + ".json")
                raw = read(path)
                nll = raw["nll_sum"] / 1023
                if (
                    digest(path) != row["raw_sha256"]
                    or raw["tokens_sha256"] != doc["tokens_sha256"]
                    or raw["tokens_sha256"] != digest(root / "assets" / file)
                    or raw["config_hash"] != plan["config_hash"]
                    or raw["evaluation"] != sha
                    or raw["selection_sha256"] != frozen
                    or raw["scored_tokens"] != 1023
                    or not math.isclose(nll, raw["mean_nll"], rel_tol=1e-12)
                    or not math.isclose(math.exp(nll), float(row["ppl"]), rel_tol=1e-12)
                    or any(
                        str(raw[k]) != row[k]
                        for k in (
                            "split",
                            "plan",
                            "file",
                            "scored_tokens",
                            "nll_sum",
                            "tokens_sha256",
                            "config_hash",
                            "evaluation",
                        )
                    )
                ):
                    raise ValueError(f"Changed or inconsistent raw score {path}")
                losses.append(nll)
            by_plan[name] = np.asarray(losses)
            avg = math.fsum(losses) / 8
            aggregate = totals[split, name]
            if (
                int(aggregate["scored_tokens"]) != 8184
                or aggregate["config_hash"] != plan["config_hash"]
                or not math.isclose(avg, float(aggregate["mean_nll"]), rel_tol=1e-12)
                or not math.isclose(
                    math.exp(avg), float(aggregate["ppl"]), rel_tol=1e-12
                )
                or not math.isclose(
                    avg * 8184, float(aggregate["nll_sum"]), rel_tol=1e-12
                )
            ):
                raise ValueError(f"Incorrect aggregation {model}/{split}/{name}")
            summary.append(
                dict(
                    model=model,
                    split=split,
                    plan=name,
                    validation_winner=winner,
                    delta_high=OFFSETS.get(name),
                    high=len(plan["high_layers"]),
                    medium=len(plan["medium_layers"]),
                    low=len(plan["low_layers"]),
                    mean_k=plan["key_average_bits"],
                    mean_v=plan["value_average_bits"],
                    allocated_cache_bytes=plan["allocated_cache_bytes"],
                    local_error_pct=plan["local_error_pct"],
                    mean_nll=avg,
                    ppl=math.exp(avg),
                    scored_tokens=8184,
                    config_hash=plan["config_hash"],
                )
            )
        if split == "validation":
            best = min(
                OFFSETS,
                key=lambda n: (
                    float(totals[split, n]["mean_nll"]),
                    abs(OFFSETS[n]),
                    OFFSETS[n],
                ),
            )
            if best != winner or any(
                selection["validation"][n] != float(totals[split, n]["mean_nll"])
                for n in OFFSETS
            ):
                raise ValueError("Validation choice cannot be reproduced")
        for reference in ("fixed", "early", "k4v4"):
            for name in PLANS:
                if name == reference:
                    continue
                gap = by_plan[name] - by_plan[reference]
                lo, hi = np.quantile(gap[draws].mean(axis=1), [0.025, 0.975])
                comparisons.append(
                    dict(
                        model=model,
                        split=split,
                        plan=name,
                        reference=reference,
                        validation_winner=winner,
                        nll_delta=float(gap.mean()),
                        ppl_change_pct=100 * math.expm1(float(gap.mean())),
                        better=int((gap < 0).sum()),
                        tied=int((gap == 0).sum()),
                        worse=int((gap > 0).sum()),
                        ci95_low=lo,
                        ci95_high=hi,
                    )
                )
    return summary, comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    args = parser.parse_args()
    scores, contrasts = [], []
    for mid in MODELS:
        summaries, comparisons = verify_model(args.root, args.report_dir, mid)
        scores.extend(summaries)
        contrasts.extend(comparisons)
        print(mid, "validated", len(summaries) * 8, "document scores")
    export_csv(args.report_dir / "summary.csv", scores)
    export_csv(args.report_dir / "paired_differences.csv", contrasts)
    plot(args.report_dir)
