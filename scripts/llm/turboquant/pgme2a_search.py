# SPDX-License-Identifier: BSD-3-Clause
"""Scores for fixed candidates, with a per-method log of purchased calibration cells."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from pgme2a_design import CANDIDATES, PAIRS, PROBES, TARGETS, legacy

METHODS = (
    "dp",
    "single",
    "direct",
    "marginal",
    "original",
    "A",
    "B",
    "C",
    "G7",
    "G8",
    "early",
    "late",
    "harmful",
    "random",
    *(n for n in PAIRS if "+" in n),
)
ALTERNATIVES = ("DP", *TARGETS)
# When i and j are selected the only other index is 3 - i - j.
PAIR_INDEX = np.array([3, 2, 1])
GROUPS = tuple(f"G{i}" for i in range(1, 9))


@dataclass(frozen=True)
class Decisions:
    # One independent decision per calibration sample.
    choice: np.ndarray
    reads: tuple[str, ...]
    scores: np.ndarray
    probes: tuple[str, ...]


def decide(means: dict[str, np.ndarray], method: str) -> Decisions:
    """Evaluate a method with a common probe set over a vector of samples.

    The adaptive Harmful policy first acquires all probe singles and then calls
    this on subgroups with the same selected probes. Random is an external
    mixture of ten separately scored paths, never an average of their scores.
    """
    reads = {}

    def get(key: str) -> np.ndarray:
        if key not in reads:
            x = means[key]
            if x.ndim != 1 or not np.isfinite(x).all():
                raise ValueError("Invalid calibration NLL")
            reads[key] = x
        return reads[key]

    if method == "dp":
        count = len(next(iter(means.values())))
        return Decisions(np.zeros(count, dtype=int), (), np.empty((count, 0)), ())
    if method == "direct":
        scores = np.column_stack([get(k) for k in TARGETS])
        return Decisions(1 + scores.argmin(axis=1), tuple(reads), scores, ())
    probes = ()
    if method == "marginal":
        # Eight backgrounds for each fixed target. Do not charge the ten
        # pairs of two non-targets: their losses are never needed.
        def marginal(i: str) -> np.ndarray:
            index = 1 << (int(i[1:]) - 1)
            return (
                get(i)
                - get("DP")
                + sum(
                    get(legacy(index | (1 << j))) - get(g)
                    for j, g in enumerate(GROUPS)
                    if g != i
                )
            ) / 8

        scores = np.column_stack([marginal(i) for i in CANDIDATES])
    else:
        if method in PAIRS:
            probes = PAIRS[method]
        elif method in PROBES:
            probes = (method,)
        elif method != "single":
            raise ValueError(f"Unknown method {method}")
        base = get("DP")
        effects = [get(i) - base for i in CANDIDATES]
        for p in probes:
            background = get(p)
            for j, i in enumerate(CANDIDATES):
                effects[j] = effects[j] + (get(p + "+" + i) - background)
        scores = np.column_stack(effects) / (1 + len(probes))
        if set(reads).intersection(TARGETS) or len(reads) != 4 * (1 + len(probes)):
            raise AssertionError("Direct pair leakage or incorrect probe cost")
    # Stable ties pick the lower group number first, even for positive scores.
    excluded = np.argsort(scores, axis=1, kind="stable")[:, 2]
    return Decisions(PAIR_INDEX[excluded], tuple(reads), scores, probes)


def harmful_paths(
    means: dict[str, np.ndarray],
) -> Iterator[tuple[np.ndarray, Decisions]]:
    """Only read the two selected probe by candidate rows for a given sample."""
    strength = np.column_stack([means[p] - means["DP"] for p in PROBES])
    priority = np.sort(np.argsort(-strength, kind="stable")[:, :2], axis=1)
    for name, pair in PAIRS.items():
        selected = np.flatnonzero(
            (priority == [PROBES.index(k) for k in pair]).all(axis=1)
        )
        if selected.size:
            required = (
                "DP",
                *CANDIDATES,
                *PROBES,
                *(p + "+" + i for p in pair for i in CANDIDATES),
            )
            decision = decide({k: means[k][selected] for k in required}, name)
            yield selected, Decisions(decision.choice, required, decision.scores, pair)


def run(means: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, list]]:
    """Results indexed by method, calibration sample, and independent option."""
    choices = {}
    paths = {}
    index = np.arange(len(means["DP"]))
    for name in METHODS:
        if name == "random":
            continue
        if name == "harmful":
            batch = list(harmful_paths(means))
        else:
            batch = [(index, decide(means, name))]
        chosen = np.full(len(index), -1, dtype=int)
        for rows, decision in batch:
            chosen[rows] = decision.choice
        if (chosen < 0).any():
            raise AssertionError("Missing calibration draws")
        choices[name] = chosen[:, None]
        paths[name] = batch
    choices["random"] = np.column_stack([choices[k] for k in PAIRS])
    return choices, paths
