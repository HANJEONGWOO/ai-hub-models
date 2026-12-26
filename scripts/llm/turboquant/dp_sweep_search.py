# SPDX-License-Identifier: BSD-3-Clause
"""Replay alternative budget searches on a full validation NLL curve."""

from __future__ import annotations

import math
from collections.abc import Iterable
from numbers import Real

METHODS = ("exhaustive", "coarse_to_fine", "binary", "local", "two_best")


def _plan(h: int) -> str:
    return f"h{h:02d}"


def _simulate(method: str, scores: dict[str, float]) -> dict:
    """Only values in seen are available to a search when choosing its next query."""
    hi = len(scores) - 1
    seen: dict[int, float] = {}
    rounds: list[list[str]] = []

    def probe(indices: Iterable[int]) -> None:
        fresh = []
        for h in indices:
            if h not in seen:
                seen[h] = float(scores[_plan(h)])
                fresh.append(_plan(h))
        if fresh:
            rounds.append(fresh)

    def rank(h: int) -> tuple[float, int]:
        return seen[h], h

    if method == "exhaustive":
        probe(range(hi + 1))
    elif method == "binary":
        # A rising adjacent pair excludes the right interval only for unimodal
        # losses. Always retain the best probe, even if its interval was dropped.
        lo = 0
        while lo < hi:
            mid = (lo + hi) // 2
            probe((mid, mid + 1))
            if seen[mid] <= seen[mid + 1]:
                hi = mid
            else:
                lo = mid + 1
    else:
        probe((0, (hi + 1) // 2, hi))
        if method == "coarse_to_fine":
            while True:
                best = min(seen, key=rank)
                left = max((h for h in seen if h < best), default=best)
                right = min((h for h in seen if h > best), default=best)
                if best - left <= 1 and right - best <= 1:
                    break
                # Round half steps away from the incumbent. probe() skips
                # any adjacent endpoint that has already been evaluated.
                probe(((left + best) // 2, (right + best + 1) // 2))
        else:
            top = sorted(seen, key=rank)[: 1 if method == "local" else 2]
            probe(h for b in top for h in (b - 1, b + 1) if 0 <= h <= hi)

    winner = min(seen, key=rank)
    return {
        "winner": _plan(winner),
        "mean_nll": seen[winner],
        "count": len(seen),
        "visited": [_plan(h) for h in seen],
        "rounds": rounds,
    }


def run_search(scores: dict[str, float]) -> dict[str, dict]:
    """Count distinct masks queried by each method, independently of other methods.

    Input is token-pooled validation NLL for h00..h09 or h00..h12. Ties prefer
    fewer High layers. Regret is measured against the lowest validation NLL
    across all DP budgets in this model's grid.
    """
    if len(scores) not in (10, 13) or set(scores) != {
        _plan(h) for h in range(len(scores))
    }:
        raise ValueError("Expected complete validation grid h00..h09 or h00..h12")
    for key, value in scores.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"Invalid validation NLL for {key}")

    # Compute the reference gaps only after all independent traces are frozen.
    results = {name: _simulate(name, scores) for name in METHODS}
    full = results["exhaustive"]
    for result in results.values():
        gap = result["mean_nll"] - full["mean_nll"]
        result.update(
            exhaustive_winner=full["winner"],
            hit=result["winner"] == full["winner"],
            regret_nll=gap,
            delta_ppl_pct=100 * math.expm1(gap),
        )
    return results
