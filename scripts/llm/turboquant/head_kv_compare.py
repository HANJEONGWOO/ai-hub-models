# SPDX-License-Identifier: BSD-3-Clause
"""Pool teacher-forced scores and bootstrap paired CL1024 document differences."""

from __future__ import annotations

import math

import numpy as np

SPLITS = ("validation", "test")
PLANS = ("early", "fixed", "head", "head_weighted")
PAIRS = (
    ("head", "fixed"),
    ("head", "early"),
    ("head_weighted", "fixed"),
    ("head_weighted", "early"),
    ("head_weighted", "head"),
)
DOCS = 8
TARGETS = 1023
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 42


def summarize(documents: list[dict], plans: dict) -> tuple[list[dict], list[dict]]:
    """Compare each candidate minus its reference. Negative deltas favor the candidate."""
    if set(plans) != set(PLANS):
        raise ValueError("Expected Early, Fixed and both KV-head plans")
    cohorts: dict[tuple[str, str], dict[str, dict]] = {
        (split, plan): {} for split in SPLITS for plan in PLANS
    }
    for row in documents:
        key = (row["split"], row["plan"])
        file = row["file"]
        if key not in cohorts or not file or file in cohorts[key]:
            raise ValueError(f"Duplicate or unexpected score: {key}/{file}")
        total = float(row["nll_sum"])
        if (
            float(row["scored_tokens"]) != TARGETS
            or not math.isfinite(total)
            or total < 0
            or not math.isclose(float(row["mean_nll"]), total / TARGETS, rel_tol=1e-12)
        ):
            raise ValueError(f"Invalid CL1024 token count or NLL: {key}/{file}")
        cohorts[key][file] = row

    # Reuse draws across comparisons. Every window has the same number of
    # scored targets, so a mean of paired document gaps is token-weighted.
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        DOCS, size=(BOOTSTRAP_DRAWS, DOCS)
    )
    comparison, paired = [], []
    seen = set()
    for split in SPLITS:
        anchor = cohorts[split, "early"]
        files = sorted(anchor)
        hashes = [anchor[f]["tokens_sha256"] for f in files]
        if (
            len(files) != DOCS
            or not all(hashes)
            or len(set(hashes)) != DOCS
            or seen.intersection(hashes)
        ):
            raise ValueError(f"Missing, repeated or overlapping windows in {split}")
        seen.update(hashes)
        losses = {}
        for name in PLANS:
            rows = cohorts[split, name]
            if (
                sorted(rows) != files
                or [rows[f]["tokens_sha256"] for f in files] != hashes
            ):
                raise ValueError(f"Unpaired documents in {split}/{name}")
            totals = np.array([float(rows[f]["nll_sum"]) for f in files])
            losses[name] = totals / TARGETS
            total = math.fsum(totals)
            mean = total / (DOCS * TARGETS)
            plan = plans[name]
            comparison.append(
                dict(
                    split=split,
                    plan=name,
                    scored_tokens=DOCS * TARGETS,
                    nll_sum=total,
                    mean_nll=mean,
                    ppl=math.exp(mean),
                    local_error_pct=plan["local_error_pct"],
                    mean_head_error_pct=plan["mean_head_error_pct"],
                    config_hash=plan.get("config_hash"),
                    allocated_cache_bytes=plan.get("allocated_cache_bytes"),
                )
            )
        for name, ref in PAIRS:
            gaps = losses[name] - losses[ref]
            delta = math.fsum(gaps) / DOCS
            lo, hi = np.quantile(gaps[draws].mean(axis=1), [0.025, 0.975])
            paired.append(
                dict(
                    split=split,
                    plan=name,
                    reference=ref,
                    delta_nll=delta,
                    ci_low=float(lo),
                    ci_high=float(hi),
                    delta_ppl_pct=100 * math.expm1(delta),
                    wins=int((gaps < 0).sum()),
                    ties=int((gaps == 0).sum()),
                    losses=int((gaps > 0).sum()),
                    documents=DOCS,
                    bootstrap_draws=BOOTSTRAP_DRAWS,
                    bootstrap_seed=BOOTSTRAP_SEED,
                )
            )
    return comparison, paired
