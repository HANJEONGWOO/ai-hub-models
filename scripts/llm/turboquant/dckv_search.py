# SPDX-License-Identifier: BSD-3-Clause
"""One round of depth-conditioned KV calibration. G1 is the least significant bit."""

from __future__ import annotations

import math

from boks_design import GROUPS
from boks_search import METHODS as PRIOR_METHODS
from boks_search import Score, shortlist

METHODS = (*PRIOR_METHODS, "G", "H", "I")
SPLITS = ("test", "heldout", "new")
EXPECTED = {
    "qwen3_1_7b": [52, 56, 76, 84, 108, 116, 120, 124],
    "qwen3_4b": [35, 67, 97, 131, 193, 194, 226],
}


def split(mid: str) -> tuple[list[int], list[int]]:
    groups = GROUPS[mid]
    order = sorted(range(len(groups)), key=lambda i: (min(groups[i][0]), i))
    k = max(j for j in range(len(groups) + 1) if (1 << j) + len(groups) - j <= 36)
    return order[:k], order[k:]


def plan(mid: str) -> dict:
    early, late = split(mid)
    mask = sum(1 << i for i in early)
    bases = [c for c in range(256) if c & mask == c]
    measure = bases + [1 << i for i in late]
    if len(bases) != 32 or len(set(measure)) != 35:
        raise ValueError("Unexpected Phase 1 budget")
    return dict(early=early, late=late, mask=mask, bases=bases, measure=measure)


def predict(mid: str, observed: dict[int, float]) -> dict:
    p = plan(mid)
    if set(observed) != set(p["measure"]) or not all(
        math.isfinite(x) for x in observed.values()
    ):
        raise ValueError("Only the 35 calibration observations are permitted")
    beta = [observed[1 << i] - observed[0] for i in p["late"]]
    effect = [
        math.fsum(b for i, b in zip(p["late"], beta, strict=True) if c & (1 << i))
        for c in range(256)
    ]
    pred = {c: observed.get(c, observed[c & p["mask"]] + effect[c]) for c in range(256)}
    score = {
        a: min(v for c, v in pred.items() if c & p["mask"] == a) for a in p["bases"]
    }
    anchors = [
        0,
        *sorted((a for a in p["bases"] if a), key=lambda a: (score[a], a))[:4],
    ]
    return dict(
        **p,
        beta=beta,
        effect=effect,
        predicted=list(pred.values()),
        ranks=sorted(pred, key=lambda c: (pred[c], c)),
        scores=[score[a] for a in p["bases"]],
        anchors=anchors,
        flat=shortlist(pred),
    )


def adjust(p: dict, values: dict[int, float]) -> tuple[dict[int, float], int]:
    if set(values) != set(p["anchors"]) or not all(
        math.isfinite(x) for x in values.values()
    ):
        raise ValueError("Only validation representatives may calibrate predictions")
    corrected = {
        c: values[c & p["mask"]] + p["effect"][c]
        for c in range(256)
        if c & p["mask"] in values
    }
    # Exclude just I's own five observations. Other methods' archives cannot
    # change which sixth observation the standalone search would request.
    extra = min(corrected.keys() - values.keys(), key=lambda c: (corrected[c], c))
    return corrected, extra


def search(mid: str, score: Score) -> dict:
    cal = score("calibration", plan(mid)["measure"], "depth")
    p = predict(mid, cal)
    values = score("validation", p["anchors"], "anchor")
    corrected, extra = adjust(p, values)
    short = {"G": p["flat"], "H": p["anchors"], "I": [*p["anchors"], extra]}
    val = {
        **values,
        **score("validation", [extra], "corrected"),
        **score("validation", p["flat"], "flat"),
    }
    if any(not math.isfinite(x) for x in val.values()):
        raise ValueError("Nonfinite validation score")
    winner = {m: min(cs, key=lambda c: (val[c], c)) for m, cs in short.items()}
    return dict(
        **p,
        shortlist=short,
        winner=winner,
        extra=extra,
        validation=[corrected.get(c) for c in range(256)],
    )


def evaluate(winner: dict, score: Score) -> None:
    codes = list(dict.fromkeys(winner[m] for m in METHODS))
    for s in SPLITS:
        score(s, codes, "fixed")
