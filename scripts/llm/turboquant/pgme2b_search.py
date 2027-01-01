# SPDX-License-Identifier: BSD-3-Clause
"""Calibration-only PGME with separate uncertainty gates and candidate ranks."""

from __future__ import annotations

import numpy as np
import pgme_search as phase1
from boks_design import GROUPS
from pgme2a_design import MID
from pgme_search import SINGLES, Decision

SIZES = (32, 48, 64)
PRIMARY = ("dp", "early", "gate", "lcb")
METHODS = (*PRIMARY, "single", "direct", "marginal", "greedy", "mean")
SENSITIVITY = ("gate0.5", "lcb0.5", "gate2", "lcb2")
DEPTH = {i: min(GROUPS[MID][i.bit_length() - 1][0]) for i in SINGLES}
PROBE_ORDER = tuple(sorted(SINGLES, key=lambda c: (DEPTH[c], c)))


def stats(cal: dict, docs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use within-document differences and sample variance, in G1...G8 order."""
    if (
        docs.ndim != 1
        or docs.dtype.kind not in "iu"
        or len(docs) < 2
        or docs.min() < 0
        or docs.max() >= 64
    ):
        raise ValueError("Expected a calibration subset of at least two documents")
    d = np.stack([cal[i][docs] for i in SINGLES]) - cal[0][docs]
    if not np.isfinite(d).all():
        raise ValueError("Invalid single-group loss")
    sd = d.std(axis=1, dtype=np.float64, ddof=1)
    return d.mean(axis=1, dtype=np.float64), sd, sd / np.sqrt(len(docs))


def decide(cal: dict, docs: np.ndarray, method: str) -> Decision:
    """Charge each observed placement once. Only candidate-probe pairs are queried."""
    if method not in (*METHODS, *SENSITIVITY):
        raise ValueError(method)
    if method not in ("gate", "lcb", *SENSITIVITY):
        return phase1.decide(MID, cal, docs, method)[0]
    if len(np.unique(docs)) != len(docs):
        raise ValueError("Repeated document in original calibration order")
    family = "gate" if method.startswith("gate") else "lcb"
    weight = float(method[len(family) :] or 1.0)
    mu, _, se = stats(cal, docs)
    reads = [0, *SINGLES]
    bound = mu - weight * se
    effect = dict(zip(SINGLES, mu, strict=True))
    beneficial = tuple(
        sorted((i for i in SINGLES if effect[i] < 0), key=lambda i: (effect[i], i))
    )
    k = min(len(beneficial), 2)
    if np.count_nonzero(bound < 0) < 3:
        slots = beneficial[:k]
        return Decision(
            sum(slots), tuple(reads), slots, (), tuple(float(effect[i]) for i in slots)
        )
    rank = mu if family == "gate" else bound
    candidates = tuple(SINGLES[j] for j in np.argsort(rank, kind="stable")[:3])
    probes = tuple(i for i in PROBE_ORDER if i not in candidates)[:2]
    scores = {}
    for i in candidates:
        total = effect[i]
        for p in probes:
            reads.append(i | p)
            total += (cal[i | p][docs] - cal[p][docs]).mean(dtype=np.float64)
        scores[i] = float(total / 3)
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("Invalid conditional effect")
    code = sum(sorted(candidates, key=lambda i: (scores[i], i))[:k])
    if code & sum(probes) or len(set(reads)) != 15 or (k == 2 and code in reads):
        raise AssertionError("Invalid PGME observation path")
    return Decision(code, tuple(reads), candidates, probes, tuple(scores.values()))


def selections(cal: dict, orders: np.ndarray) -> dict:
    """The nested prefixes are exactly the historical document orders."""
    if orders.shape != (100, 64) or not np.all(
        np.sort(orders, axis=1) == np.arange(64)
    ):
        raise ValueError("Invalid calibration permutations")
    trials = {}
    for n in SIZES:
        subsets = orders[:, :n] if n < 64 else np.arange(64)[None, :]
        batch = {
            m: [decide(cal, idx, m) for idx in subsets]
            for m in (*METHODS, *SENSITIVITY)
        }
        for suffix in ("", "0.5", "2"):
            for a, b in zip(batch["gate" + suffix], batch["lcb" + suffix], strict=True):
                if (
                    len(a.reads) != len(b.reads)
                    or a.code.bit_count() != b.code.bit_count()
                ):
                    raise AssertionError("Unequal cost or cardinality")
        trials[n] = batch
    return trials


def bootstrap(cal: dict, indices: np.ndarray) -> dict:
    """Vectorized decision replay only on the *complete* calibration panel.

    No test losses are passed here. All method-specific read counts are from
    decide(), not from the pooled CPU matrix used to accelerate resampling.
    """
    if (
        indices.ndim != 2
        or indices.shape[1] < 2
        or indices.dtype.kind not in "iu"
        or indices.min() < 0
        or indices.max() >= 64
    ):
        raise ValueError("Invalid document resample")
    codes = np.asarray(phase1.CODES)
    singles = np.asarray(SINGLES)
    size = len(indices)
    rows = np.arange(size)
    # Keep all placements in ascending code order for deterministic minima.
    means = np.stack([cal[c][indices].mean(1, dtype=np.float64) for c in codes], axis=1)
    by_code = {c: means[:, j] for j, c in enumerate(codes)}
    raw = np.stack([cal[i] - cal[0] for i in SINGLES])
    mu = np.stack([raw[i][indices].mean(1, dtype=np.float64) for i in range(8)], axis=1)
    se = np.stack(
        [raw[i][indices].std(1, dtype=np.float64, ddof=1) for i in range(8)], axis=1
    ) / np.sqrt(indices.shape[1])
    bound = mu - se
    k = np.minimum((mu < 0).sum(1), 2)
    order = np.argsort(mu, axis=1, kind="stable")
    single = np.where(k >= 1, singles[order[:, 0]], 0) + np.where(
        k == 2, singles[order[:, 1]], 0
    )
    result = {
        "dp": np.zeros(size, dtype=int),
        "mean": codes[means.argmin(1)],
        "single": single,
    }
    pair_codes = np.array([c for c in codes if c.bit_count() == 2])
    pair_means = means[:, np.isin(codes, pair_codes)]
    first = singles[order[:, 0]]
    best = pair_codes[
        np.where(
            (pair_codes[None, :] & first[:, None]) != 0, pair_means, np.inf
        ).argmin(1)
    ]

    def values(c: np.ndarray) -> np.ndarray:
        return means[rows, np.searchsorted(codes, c)]

    result["greedy"] = np.where(
        k == 0, 0, np.where(values(best) < values(first), best, first)
    )
    top4 = singles[order[:, :4]].sum(1)
    direct = pair_codes[
        np.where(
            (pair_codes[None, :] & top4[:, None]) == pair_codes[None, :],
            pair_means,
            np.inf,
        ).argmin(1)
    ]
    result["direct"] = np.where((mu < 0).sum(1) >= 3, direct, single)
    marginal = np.stack(
        [
            (
                by_code[i]
                - by_code[0]
                + sum(by_code[i | j] - by_code[j] for j in SINGLES if j != i)
            )
            / 8
            for i in SINGLES
        ],
        axis=1,
    )
    top = np.argsort(marginal, axis=1, kind="stable")[:, :2]
    result["marginal"] = np.where(
        np.take_along_axis(marginal, top, axis=1) < 0, singles[top], 0
    ).sum(1)
    for m in ("early", "gate", "lcb"):
        active = ((mu if m == "early" else bound) < 0).sum(1) >= 3
        candidates = singles[
            np.argsort(bound, axis=1, kind="stable")[:, :3]
            if m == "lcb"
            else order[:, :3]
        ]
        # Sort selected groups by numeric code before the stable score sort.
        candidates.sort(axis=1)
        depths = np.asarray(PROBE_ORDER)
        unavailable = (depths[None, :] & candidates.sum(1)[:, None]) != 0
        probes = depths[np.argsort(unavailable, axis=1, kind="stable")[:, :2]]
        scores = np.stack(
            [
                values(i)
                - by_code[0]
                + sum(values(i | p) - values(p) for p in probes.T)
                for i in candidates.T
            ],
            axis=1,
        )
        picked = np.take_along_axis(
            candidates, np.argsort(scores, axis=1, kind="stable"), axis=1
        )
        result[m] = np.where(
            active,
            (picked[:, :2] * (np.arange(2)[None, :] < k[:, None])).sum(1),
            single,
        )
    return result
