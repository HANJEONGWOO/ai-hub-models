# SPDX-License-Identifier: BSD-3-Clause
"""One round. Only requested, split-local NLLs are visible to each search."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from boks_design import PAIRS, contrast, infer, keys

SEEDS = (42, 43, 44)
RANDOM = tuple("B" + str(seed) for seed in SEEDS)
METHODS = ("A", *RANDOM, "C", "D", "E", "F")
Score = Callable[[str, list[int], str], dict[int, float]]


def shortlist(loss: dict[int, float]) -> list[int]:
    return [0, *sorted((x for x in loss if x), key=lambda x: (loss[x], x))[:5]]


def quadratic(obs: dict[int, float]) -> dict[int, float]:
    """Binary 0/1 cost interpolating the 37 direct observations."""
    base = obs[0]
    u = [obs[1 << i] - base for i in range(8)]
    v = {
        (i, j): math.fsum([obs[(1 << i) | (1 << j)], -obs[1 << i], -obs[1 << j], base])
        for i, j in PAIRS
    }
    estimate = {}
    for code in range(256):
        on = [i for i in range(8) if code & (1 << i)]
        estimate[code] = math.fsum(
            [
                base,
                *(u[i] for i in on),
                *(b for (i, j), b in v.items() if i in on and j in on),
            ]
        )
    if any(abs(estimate[c] - f) > 1e-12 for c, f in obs.items()):
        raise ValueError("Quadratic interpolation failed")
    return estimate


def search(score: Score) -> dict:
    histories = {m: [] for m in METHODS}
    candidates = {"A": [0]}

    def cal(m: str, codes: list[int], stage: str) -> dict:
        todo = list(dict.fromkeys(codes))
        histories[m].extend(c for c in todo if c not in histories[m])
        return score("calibration", todo, stage)

    design = cal("F", keys(), "orthogonal")
    histories["E"] = list(histories["F"])
    best = min(design, key=lambda c: (design[c], c))
    fit = infer(design)
    pair = cal("F", fit["square"], "square")
    candidates["F"] = list(dict.fromkeys([0, best, *fit["square"]]))
    candidates["E"] = list(dict.fromkeys([0, best, fit["main"]]))
    if not set(candidates["E"]) <= set(candidates["F"]) or len(histories["F"]) > 36:
        raise ValueError("Unexpected main or square budget")

    # Best improvement over fresh one-bit neighbors, deterministic G1..G8
    # order on the last partial neighborhood. Revisited neighbors are free.
    current = 0
    observed = cal("C", [0], "greedy")
    steps = []
    while len(observed) < 36:
        neighbors = [current ^ (1 << i) for i in range(8)]
        add = [k for k in neighbors if k not in observed][: 36 - len(observed)]
        observed.update(cal("C", add, "greedy"))
        nxt = min(
            [current, *[k for k in neighbors if k in observed]],
            key=lambda c: (observed[c], c),
        )
        if observed[nxt] >= observed[current]:
            nxt = current
        steps.append(dict(start=current, new=add, end=nxt, nll=observed[nxt]))
        if current == nxt:
            break
        current = nxt
    candidates["C"] = shortlist(observed)

    direct = cal(
        "D",
        [0, *(1 << i for i in range(8)), *((1 << i) | (1 << j) for i, j in PAIRS)],
        "pairwise",
    )
    predicted = quadratic(direct)
    candidates["D"] = shortlist(predicted)
    for seed, m in zip(SEEDS, RANDOM, strict=True):
        samples = np.random.default_rng(seed).choice(
            np.arange(1, 256), size=35, replace=False
        )
        candidates[m] = shortlist(cal(m, [0, *samples.tolist()], m))
    if any(len(c) > 6 or 0 not in c for c in candidates.values()):
        raise ValueError("Invalid validation budget")
    val = {}
    winner = {}
    for m in ("A", "E", "F", "C", "D", *RANDOM):
        values = score("validation", candidates[m], "val_" + m)
        val.update(values)
        winner[m] = min(values, key=lambda c: (values[c], c))
    return dict(
        order=histories,
        shortlist=candidates,
        winner=winner,
        design_best=best,
        fit=fit,
        contrasts=dict(
            calibration=contrast(pair, fit["square"]),
            validation=contrast(val, fit["square"]),
        ),
        greedy=steps,
        predicted=[predicted[i] for i in range(256)],
    )


def tests(selected: dict, score: Score) -> None:
    for s in ("test", "heldout"):
        score(s, list(dict.fromkeys(selected[m] for m in METHODS)), "fixed")
