# SPDX-License-Identifier: BSD-3-Clause
"""Fixed-budget document allocation on a replayed Qwen3 calibration grid."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from boks_design import COUNTS, GROUPS

CODES = tuple(i for i in range(256) if i.bit_count() <= 2)
SIZES = (2, 4, 8, 16, 32, 64)
PILOT = 2
Results = dict[str, tuple[np.ndarray, np.ndarray]]


def _weights(mid: str, pilot: np.ndarray) -> dict[str, np.ndarray]:
    """Choose weights from group definitions and the first two paired losses only."""
    groups = GROUPS[mid]
    depth = np.array(
        [
            min(min(g[0]) for i, g in enumerate(groups) if code & (1 << i))
            for code in CODES[1:]
        ]
    )
    variance = (pilot[1:] - pilot[0]).var(axis=1, ddof=1)
    by_depth = np.bincount(depth, weights=variance)[depth] / np.bincount(depth)[depth]
    return {
        "uniform": np.ones_like(variance),
        "depth": (sum(COUNTS[mid]) - depth).astype(np.float64),
        "variance": variance,
        "hybrid": 0.5 * (variance + by_depth),
    }


def _schedule(
    weights: np.ndarray, limit: int, stop: int
) -> Iterator[tuple[int, np.ndarray]]:
    """Apportion integer extras by Sainte-Laguë, including shared DP cell costs."""
    priority = weights.copy()
    counts = np.full(len(weights) + 1, PILOT)
    spent = PILOT * len(counts)
    for n in SIZES:
        budget = n * len(counts)
        if n == limit:
            # Complete census leaves only one feasible allocation.
            counts.fill(limit)
            spent = budget
        while spent < budget:
            # An additional document costs two cells when it also extends DP.
            # For a single remaining cell there is always a shorter prefix:
            # equal counts imply that spent is a multiple of len(counts).
            eligible = priority
            if spent + 1 == budget:
                eligible = np.where(counts[1:] < counts[0], priority, -np.inf)
            i = int(eligible.argmax())  # Exact ties use ascending code.
            if not np.isfinite(eligible[i]):
                raise ValueError("No affordable calibration extension")
            counts[i + 1] += 1
            spent += 1
            if counts[i + 1] > counts[0]:
                counts[0] += 1
                spent += 1
            extra = counts[i + 1] - PILOT
            if counts[i + 1] == limit:
                priority[i] = -np.inf
            elif weights[i] == 0:
                # After all positive weights hit the cap, balance zero weights.
                priority[i] = -extra
            else:
                priority[i] = weights[i] / (2 * extra + 1)
        if counts.sum() != budget or counts[0] != counts[1:].max():
            raise ValueError("Incorrect DP or document accounting")
        yield n, counts.copy()
        if n == stop:
            return


def _replay(
    mid: str, codes: list[int], ordered: np.ndarray, stop: int
) -> dict[int, Results]:
    if mid not in GROUPS or tuple(codes) != CODES:
        raise ValueError("Expected sorted DP, eight singles and 28 group pairs")
    if ordered.ndim != 2 or ordered.shape[0] != len(codes):
        raise ValueError("Expected one calibration row per placement")
    limit = ordered.shape[1]
    if limit not in SIZES or stop not in SIZES or stop > limit:
        raise ValueError("Invalid calibration size or budget")

    # Only the pilot can influence the allocation. The read gate fetches
    # each newly requested cell once per policy, including DP extensions.
    pilot = np.asarray(ordered[:, :PILOT], dtype=np.float64)
    if not np.isfinite(pilot).all():
        raise ValueError("Missing pilot score")
    results: dict[int, Results] = {}
    columns = np.arange(limit)
    for name, weights in _weights(mid, pilot).items():
        observed = np.zeros(ordered.shape, dtype=np.float64)
        observed[:, :PILOT] = pilot
        previous = np.full(len(codes), PILOT)
        for n, counts in _schedule(weights, limit, stop):
            requested = columns < counts[:, None]
            rows, cols = np.nonzero(requested & (columns >= previous[:, None]))
            observed[rows, cols] = ordered[rows, cols]
            if not np.isfinite(observed).all():
                raise ValueError("Missing requested calibration score")
            # Each candidate uses its own matched DP prefix, even when DP
            # was evaluated on more documents for a different candidate.
            delta = np.where(requested, observed - observed[0], 0.0)
            results.setdefault(n, {})[name] = (delta.sum(axis=1) / counts, counts)
            previous = counts
    return results


def allocate_all(mid: str, codes: list[int], ordered: np.ndarray) -> dict[int, Results]:
    """Return nested checkpoints through the available calibration pool size."""
    return _replay(mid, codes, ordered, ordered.shape[-1])


def allocate(mid: str, codes: list[int], ordered: np.ndarray, n: int) -> Results:
    """Stop at exactly 37*n requests per policy. Return paired scores and counts."""
    return _replay(mid, codes, ordered, n)[n]
