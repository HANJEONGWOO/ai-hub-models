# SPDX-License-Identifier: BSD-3-Clause
"""Calibrate only on purchased cells of the historical 37-placement BOKS panel."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from boks_design import GROUPS
from kvcal_predict import CODES, SINGLES, _design

SIZES = (8, 16, 32, 48, 64)
METHODS = (
    "dp",
    "mean",
    "single",
    "greedy",
    "direct",
    "depth",
    "marginal",
    "random",
    "late",
    "harmful",
    "early",
)
# Maximum placements per document, not the realized observation count.
MAXIMUM = dict(zip(METHODS, (0, 37, 9, 16, 15, 37, 37, 15, 15, 15, 15), strict=True))
MATCHED = ("direct", "random", "late", "harmful", "early")


@dataclass(frozen=True)
class Decision:
    code: int
    reads: tuple[int, ...]
    candidates: tuple[int, ...] = ()
    probes: tuple[int, ...] = ()
    scores: tuple[float, ...] = ()


def _depth(mid: str, means: np.ndarray) -> int:
    """Pool existing DC-KV leave-one-document-out predictions without the residual.

    For the linear depth rule, averaging the N leave-one-out training means
    weights each document 1/N. This also covers the new 48-document prefix.
    """
    delta = means - means[0]
    score = np.zeros_like(delta)
    for pair in (False, True):
        _, base, target, q, endpoint, w = _design(mid, pair)
        contrast = delta[endpoint] - delta[q]
        value = delta[base] + (w[:, 0] * contrast).sum(axis=1)
        np.add.at(score, target, value / (2 if pair else 1))
    return CODES[score.argmin()]


def _top(values: dict[int, float]) -> tuple[int, ...]:
    return tuple(
        sorted((c for c in values if values[c] < 0), key=lambda c: (values[c], c))
    )


def decide(
    mid: str,
    cal: dict[int, np.ndarray],
    docs: np.ndarray,
    method: str,
    *,
    count: int = 2,
) -> tuple[Decision, ...]:
    """One independent search. Random returns equiprobable paths, never a pooled fit.

    Singletons/candidates/probes are one-hot BOKS codes. Only value() can
    access losses. Its keys record exactly the placements used by each path.
    """
    if (
        mid not in GROUPS
        or method not in METHODS
        or docs.ndim != 1
        or not len(docs)
        or docs.dtype.kind not in "iu"
        or docs.min() < 0
        or docs.max() >= 64
        or len(np.unique(docs)) != len(docs)
        or count not in range(6)
        or (method != "early" and count != 2)
    ):
        raise ValueError("Invalid calibration experiment")
    seen: dict[int, float] = {}

    def value(code: int) -> float:
        if code not in seen:
            if code not in CODES:
                raise ValueError("Code outside the direct BOKS panel")
            x = cal[code][docs]
            if x.shape != docs.shape or not np.isfinite(x).all():
                raise ValueError("Invalid purchased losses")
            seen[code] = float(x.mean(dtype=np.float64))
        return seen[code]

    if method == "dp":
        return (Decision(0, ()),)
    if method in ("mean", "depth"):
        means = np.array([value(c) for c in CODES])
        code = CODES[means.argmin()] if method == "mean" else _depth(mid, means)
        return (Decision(code, tuple(seen)),)

    baseline = value(0)
    single = {i: value(i) - baseline for i in SINGLES}
    if method == "marginal":
        # Baseline plus each of the seven other singletons.
        effects = {
            i: (single[i] + sum(value(i | j) - value(j) for j in SINGLES if j != i)) / 8
            for i in SINGLES
        }
        return (
            Decision(
                sum(_top(effects)[:2]),
                tuple(seen),
                SINGLES,
                (),
                tuple(effects.values()),
            ),
        )
    better = _top(single)
    if method == "greedy" and better:
        first = better[0]
        options = [first] + [first | j for j in SINGLES if j != first]
        # Keep the first step unless another group strictly improves it.
        best = min(options, key=lambda c: (value(c), c != first, c))
        return (Decision(best, tuple(seen), (first,)),)
    if method == "single" or len(better) < 3:
        slots = better[:2]
        return (
            Decision(
                sum(slots), tuple(seen), slots, (), tuple(single[i] for i in slots)
            ),
        )
    if method == "direct":
        # Same gate as PGME. If exactly three improve, include the fourth
        # ranked singleton as specified, so all six pairs can be queried.
        top = tuple(sorted(SINGLES, key=lambda i: (single[i], i))[:4])
        best = min(
            (i | j for i, j in combinations(top, 2)), key=lambda c: (value(c), c)
        )
        return (Decision(best, tuple(seen), top),)

    candidates = better[:3]
    pool = [i for i in SINGLES if i not in candidates]
    depth = {i: min(GROUPS[mid][i.bit_length() - 1][0]) for i in pool}
    if method == "random":
        alternatives = list(combinations(pool, 2))
    else:
        priority = (
            depth
            if method == "early"
            else {i: -depth[i] if method == "late" else -single[i] for i in pool}
        )
        alternatives = [tuple(sorted(pool, key=lambda i: (priority[i], i))[:count])]
    initial = seen.copy()
    paths = []
    for probes in alternatives:
        # Random is a mixture of independent decisions conditional on Step 1.
        seen = initial.copy()
        scores = {
            i: (single[i] + sum(value(i | p) - value(p) for p in probes))
            / (1 + len(probes))
            for i in candidates
        }
        chosen = sum(sorted(candidates, key=lambda i: (scores[i], i))[:2])
        if len(seen) != 9 + 3 * len(probes) or chosen in seen or chosen & sum(probes):
            raise AssertionError("Unpaid observations or probe in final mask")
        paths.append(
            Decision(chosen, tuple(seen), candidates, probes, tuple(scores.values()))
        )
    return tuple(paths)
