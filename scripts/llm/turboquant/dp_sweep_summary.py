# SPDX-License-Identifier: BSD-3-Clause
"""Validate the DP budget grid, pooled NLL and validation search decisions."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from dp_sweep_search import run_search

REPORT = Path(__file__).parent / "experiments/dp_sweep_gpu"
PRIMARY = "coarse_to_fine"
SPLITS = ("validation", "test")
DOCS, TARGETS = 8, 1023


def _rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _scores(folder: Path, plans: dict) -> tuple[dict, dict]:
    """Require one result per (split, plan, file), identical token hashes across plans."""
    groups = {(s, p): {} for s in SPLITS for p in (*plans, "early", "fixed")}
    table = _rows(folder / "comparison.csv")
    published = {(r["split"], r["plan"]): r for r in table}
    if len(table) != len(published) or published.keys() != groups.keys():
        raise ValueError(f"Missing or duplicate comparison in {folder}")
    for row in _rows(folder / "document_nll.csv"):
        key = row["split"], row["plan"]
        file = row["file"]
        if key not in groups or not file or file in groups[key]:
            raise ValueError(f"Unexpected or duplicate window {key}/{file}")
        total = float(row["nll_sum"])
        if (
            int(row["scored_tokens"]) != TARGETS
            or not math.isfinite(total)
            or total < 0
            or not math.isclose(total / TARGETS, float(row["mean_nll"]), rel_tol=1e-12)
            or row.get("config_hash") != published[key].get("config_hash")
        ):
            raise ValueError(f"Invalid window score {key}/{file}")
        groups[key][file] = (row["tokens_sha256"], total)

    seen, means, test = set(), {}, {}
    for split in SPLITS:
        anchor = groups[split, "early"]
        files = sorted(anchor)
        hashes = [anchor[f][0] for f in files]
        if (
            len(files) != DOCS
            or len(set(hashes)) != DOCS
            or not all(hashes)
            or seen.intersection(hashes)
        ):
            raise ValueError(f"Incomplete, repeated or overlapping windows in {split}")
        seen.update(hashes)
        for plan in (*plans, "early", "fixed"):
            key = split, plan
            docs = groups[key]
            if sorted(docs) != files or [docs[f][0] for f in files] != hashes:
                raise ValueError(f"Unpaired windows for {key}")
            totals = [docs[f][1] for f in files]
            count, total = DOCS * TARGETS, math.fsum(totals)
            mean = total / count
            result = published[key]
            if (
                not math.isclose(float(result["mean_nll"]), mean, rel_tol=1e-12)
                or not math.isclose(float(result["ppl"]), math.exp(mean), rel_tol=1e-12)
                or int(result.get("scored_tokens", count)) != count
                or not math.isclose(
                    float(result.get("nll_sum", total)), total, rel_tol=1e-12
                )
            ):
                raise ValueError(f"Incorrect pooled loss for {key}")
            if plan in plans:
                p = plans[plan]
                if (
                    not math.isclose(
                        float(result["local_error_pct"]),
                        p["local_error_pct"],
                        abs_tol=1e-10,
                    )
                    or result.get("config_hash", p["config_hash"]) != p["config_hash"]
                ):
                    raise ValueError(f"Plan mismatch for {key}")
            means[key] = mean
            if split == "test":
                test[plan] = np.asarray(totals) / TARGETS
    return means, test


def validated(folder: Path) -> tuple:
    plans = json.loads((folder / "plans.json").read_text())
    means, test = _scores(folder, plans)
    search = run_search({k: means["validation", k] for k in plans})
    if search != json.loads((folder / "search.json").read_text()):
        raise ValueError(f"Search decisions differ in {folder}")
    return plans, means, test, search
