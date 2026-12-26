# SPDX-License-Identifier: BSD-3-Clause
"""Summarize DP layer budgets, validation queries and paired test metrics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from dp_sweep_stability import MODELS
from dp_sweep_stability import report as stability_report
from dp_sweep_summary import DOCS, PRIMARY, SPLITS, _rows, validated
from report_local_kv_scores import export_csv

REPORT = Path(__file__).parent / "experiments/dp_sweep_gpu"


def quality(means: dict, key: str) -> dict:
    return {
        s + "_" + label: val
        for s in SPLITS
        for label, val in (("nll", means[s, key]), ("ppl", math.exp(means[s, key])))
    }


def compare(folder: Path) -> tuple[list[dict], ...]:
    mid = folder.name
    plans, means, test, search = validated(folder)
    windows = json.loads((folder / "windows.json").read_text())
    hashes = {(s, d["file"]): d["tokens_sha256"] for s in SPLITS for d in windows[s]}
    if len(hashes) != len(SPLITS) * DOCS:
        raise ValueError(f"Missing or duplicate windows for {mid}")
    for row in _rows(folder / "document_nll.csv"):
        if hashes.get((row["split"], row["file"])) != row["tokens_sha256"]:
            raise ValueError(f"Unpaired token stream for {mid}/{row['file']}")
    winner = search[PRIMARY]["winner"]
    full = search["exhaustive"]["winner"]
    for prefix, key in (("selected", winner), ("exhaustive", full)):
        if json.loads((folder / f"{prefix}_plan.json").read_text()) != plans[key]:
            raise ValueError("Selection disagrees with validation replay")

    budgets, methods, pairs, documents = [], [], [], []
    for key, p in sorted(plans.items()):
        n = len(p["tiers"])
        h = p["h"]
        if (
            key != f"h{h:02d}"
            or (p["high_count"], p["medium_count"], p["low_count"])
            != (h, n - 3 * h, 2 * h)
            or sum(sum(pair) for pair in p["bits"]) != 8 * n
        ):
            raise ValueError(f"Invalid DP budget {mid}/{key}")
        budgets.append(
            dict(
                model=mid,
                plan=key,
                **{
                    k: p[k]
                    for k in (
                        "h",
                        "high_count",
                        "medium_count",
                        "low_count",
                        "key_average_bits",
                        "value_average_bits",
                        "allocated_cache_bytes",
                        "high_layers",
                        "medium_layers",
                        "low_layers",
                        "config_hash",
                        "local_error_pct",
                    )
                },
                ctf_selected=key == winner,
                exhaustive_selected=key == full,
                **quality(means, key),
            )
        )
    for method, info in search.items():
        methods.append(
            dict(
                model=mid,
                method=method,
                grid_size=len(plans),
                **{
                    k: info[k]
                    for k in (
                        "winner",
                        "exhaustive_winner",
                        "count",
                        "hit",
                        "regret_nll",
                        "delta_ppl_pct",
                    )
                },
                visited=" ".join(info["visited"]),
                rounds=info["rounds"],
                **quality(means, info["winner"]),
            )
        )
    draws = np.random.default_rng(42).integers(DOCS, size=(20000, DOCS))
    files = sorted(windows["test"], key=lambda d: d["file"])
    for label, ref in (
        ("dp_ctf_vs_full", full),
        ("early", "early"),
        ("fixed", "fixed"),
        ("all_medium", "h00"),
    ):
        gap = test[winner] - test[ref]
        lo, hi = np.quantile(gap[draws].mean(axis=1), [0.025, 0.975])
        delta = means["test", winner] - means["test", ref]
        if not math.isclose(delta, float(gap.mean()), abs_tol=1e-12):
            raise ValueError("Paired test and pooled NLL disagree")
        pairs.append(
            dict(
                model=mid,
                contrast=label,
                plan=winner,
                reference_plan=ref,
                **quality(means, winner),
                **{"reference_" + k: v for k, v in quality(means, ref).items()},
                validation_delta_nll=means["validation", winner]
                - means["validation", ref],
                test_delta_nll=delta,
                test_delta_ppl_pct=100 * math.expm1(delta),
                ci_low=lo,
                ci_high=hi,
                wins=int(sum(gap < 0)),
                ties=int(sum(gap == 0)),
                losses=int(sum(gap > 0)),
            )
        )
        for i, doc in enumerate(files):
            documents.append(
                dict(
                    model=mid,
                    contrast=label,
                    plan=winner,
                    reference_plan=ref,
                    file=doc["file"],
                    title=doc["canonical_title"],
                    tokens_sha256=doc["tokens_sha256"],
                    test_nll=test[winner][i],
                    reference_nll=test[ref][i],
                    delta_nll=gap[i],
                )
            )
    return budgets, methods, pairs, documents


def report(root: Path) -> None:
    data = [compare(root / mid) for mid in MODELS]
    for name, tables in zip(
        ("summary", "search", "paired", "test_deltas"),
        zip(*data, strict=True),
        strict=True,
    ):
        export_csv(root / (name + ".csv"), [row for table in tables for row in table])
    stability_report(root, details=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    report(parser.parse_args().report_dir)
