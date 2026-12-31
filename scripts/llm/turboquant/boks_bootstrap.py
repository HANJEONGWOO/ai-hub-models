# SPDX-License-Identifier: BSD-3-Clause
"""Paired document bootstrap for BOKS Phase 1 fixed selections."""

from __future__ import annotations

import numpy as np
from boks_search import METHODS, RANDOM

SEED = 42
RESAMPLES = 20_000


def _seed_mean(values: dict[str, np.ndarray]) -> np.ndarray:
    # Centering keeps identical seed results bit-identical for win/tie counts.
    a, b, c = (values[key] for key in RANDOM)
    return a + ((b - a) + (c - a)) / 3


def paired(mid: str, split: str, values: dict[str, np.ndarray]) -> list[dict]:
    """Compare every method with A and F with each remaining competitor.

    Inputs are aligned mean NLLs for equal-length documents. All comparisons
    share the same bootstrap indices. Bmean averages the three fixed seed
    NLLs and their PPLs separately within each draw. The intervals quantify
    uncertainty over documents only, conditional on the selected masks.
    """
    if set(values) != set(METHODS):
        raise ValueError(f"Expected document NLLs for {METHODS}")
    docs = {m: np.asarray(values[m], dtype=np.float64) for m in METHODS}
    n = docs["A"].size
    if not n or any(
        x.shape != (n,) or not np.isfinite(x).all() or np.any(x <= 0)
        for x in docs.values()
    ):
        raise ValueError("Expected aligned vectors of positive finite document NLLs")

    indices = np.random.default_rng(SEED).integers(n, size=(RESAMPLES, n))
    # Entry zero holds the original sample, excluded from the percentiles.
    nll = {m: np.r_[x.mean(), x[indices].mean(axis=1)] for m, x in docs.items()}
    ppl = {m: np.exp(x) for m, x in nll.items()}
    for estimates in (docs, nll, ppl):
        estimates["Bmean"] = _seed_mean(estimates)

    pairs = [(m, "A") for m in docs if m != "A"]
    pairs.extend(("F", m) for m in docs if m not in {"A", "F"})
    rows = []
    for method, reference in pairs:
        diff = docs[method] - docs[reference]
        row = dict(
            model=mid,
            split=split,
            method=method,
            reference=reference,
            documents=n,
            wins=int((diff < 0).sum()),
            losses=int((diff > 0).sum()),
            ties=int((diff == 0).sum()),
            seed=SEED,
            resamples=RESAMPLES,
        )
        for metric, estimates in (("nll", nll), ("ppl", ppl)):
            delta = estimates[method] - estimates[reference]
            for suffix, effect in (
                ("delta", delta),
                ("improvement_pct", -100 * delta / estimates[reference]),
            ):
                name = f"{metric}_{suffix}"
                lo, hi = np.percentile(effect[1:], [2.5, 97.5])
                row[name] = float(effect[0])
                row[name + "_lo"] = float(lo)
                row[name + "_hi"] = float(hi)
        rows.append(row)
    return rows
