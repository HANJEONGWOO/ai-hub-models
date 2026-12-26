# SPDX-License-Identifier: BSD-3-Clause
"""Replay the budget search on all 70 overlapping halves of validation only."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path
from statistics import fmean

from dp_sweep_search import METHODS, run_search
from model_identity import QWEN_SHAPES

REPORT = Path(__file__).parent / "experiments/dp_sweep_gpu"
MODELS = ("qwen3_1_7b", "qwen3_4b", "qwen3_8b")
TARGETS = 1023


def _validation(
    model: str, documents: Iterable[dict]
) -> tuple[list[str], dict[str, dict[str, float]]]:
    """Require a complete paired validation grid before drawing any subsets."""
    n = QWEN_SHAPES[model][0]
    grid: dict[str, dict[str, float]] = {f"h{h:02d}": {} for h in range(n // 3 + 1)}
    hashes: dict[str, str] = {}
    configs: dict[str, str] = {}
    for row in documents:
        if row["split"] != "validation" or row["plan"] in ("early", "fixed"):
            continue
        name, file, sha = row["plan"], row["file"], row["tokens_sha256"]
        if name not in grid or not file or file in grid[name]:
            raise ValueError(f"Unexpected or duplicate validation window {name}/{file}")
        if not sha or hashes.setdefault(file, sha) != sha:
            raise ValueError(f"Unpaired validation tokens for {file}")
        if "config_hash" in row:
            cfg = row["config_hash"]
            if not cfg or configs.setdefault(name, cfg) != cfg:
                raise ValueError(f"Changed validation mask for {name}")
        total = float(row["nll_sum"])
        if (
            float(row["scored_tokens"]) != TARGETS
            or total < 0
            or not math.isfinite(total)
            or not math.isclose(total / TARGETS, float(row["mean_nll"]), rel_tol=1e-12)
        ):
            raise ValueError(f"Invalid validation score for {name}/{file}")
        grid[name][file] = total
    if (
        len(hashes) != 8
        or len(set(hashes.values())) != 8
        or any(scores.keys() != hashes.keys() for scores in grid.values())
    ):
        raise ValueError("Expected eight distinct paired validation windows per mask")
    return sorted(hashes), grid


def analyze(model: str, documents: Iterable[dict]) -> tuple[list[dict], list[dict]]:
    """Measure search regret on four documents and transfer to the remaining four.

    The reference for held_delta_nll is chosen by exhaustive search on the
    same selection subset. The complementary subset never chooses the mask.
    """
    files, grid = _validation(model, documents)

    def pooled(name: str, group: Iterable[str]) -> float:
        return math.fsum(grid[name][file] for file in group)

    full = min(grid, key=lambda name: (pooled(name, files) / (8 * TARGETS), name))
    details = []
    for selected in combinations(files, 4):
        scores = {name: pooled(name, selected) / (4 * TARGETS) for name in grid}
        results = run_search(scores)
        reference = results["exhaustive"]["winner"]
        held = [file for file in files if file not in selected]
        reference_sum = pooled(reference, held)
        for method, info in results.items():
            winner = info["winner"]
            details.append(
                dict(
                    model=model,
                    method=method,
                    selection_files=" ".join(selected),
                    held_files=" ".join(held),
                    winner=winner,
                    subset_exhaustive_winner=reference,
                    hit=info["hit"],
                    probes=info["count"],
                    regret_ppl_pct=info["delta_ppl_pct"],
                    full_winner=full,
                    full_winner_hit=winner == full,
                    held_delta_nll=(pooled(winner, held) - reference_sum)
                    / (4 * TARGETS),
                )
            )
    summary = []
    for method in METHODS:
        part = [record for record in details if record["method"] == method]
        counts = Counter(r["winner"] for r in part)
        summary.append(
            dict(
                model=model,
                method=method,
                subsets=len(part),
                hits=sum(r["hit"] for r in part),
                mean_probes=fmean(r["probes"] for r in part),
                mean_regret_ppl_pct=fmean(r["regret_ppl_pct"] for r in part),
                max_regret_ppl_pct=max(r["regret_ppl_pct"] for r in part),
                winner_counts=json.dumps(
                    {name: counts[name] for name in grid}, separators=(",", ":")
                ),
                full_winner=full,
                full_winner_hits=sum(r["full_winner_hit"] for r in part),
                mean_held_delta_nll=fmean(r["held_delta_nll"] for r in part),
            )
        )
    return summary, details


def report(report_dir: Path, *, details: bool = False) -> None:
    from report_local_kv_scores import export_csv

    summary, subsets = [], []
    for model in MODELS:
        with (report_dir / model / "document_nll.csv").open(newline="") as stream:
            rows, trace = analyze(model, csv.DictReader(stream))
        summary.extend(rows)
        subsets.extend(trace)
    export_csv(report_dir / "stability.csv", summary)
    if details:
        export_csv(report_dir / "stability_subsets.csv", subsets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    report(args.report_dir, details=args.details)
