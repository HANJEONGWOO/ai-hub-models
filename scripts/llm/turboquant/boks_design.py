# SPDX-License-Identifier: BSD-3-Clause
"""Fixed-budget BOKS Phase 1 masks and signed foldover contrasts.

Group indices are zero-based. Bit 0 of a configuration code applies G1.
Every contrast is an NLL change, so negative values favor the intervention.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from scipy.linalg import hadamard

GROUPS = {
    "qwen3_1_7b": (
        ((10, 8), "HL", "LH"),
        ((7, 9), "HL", "LH"),
        ((6, 11), "HL", "LH"),
        ((5, 12), "HL", "LH"),
        ((4, 13), "HL", "LH"),
        ((3, 14, 15), "HLL", "MMM"),
        ((2, 16, 17), "HLL", "MMM"),
        ((26, 27), "ML", "LM"),
    ),
    "qwen3_4b": (
        ((10, 12), "HM", "MH"),
        ((11, 13), "HL", "LH"),
        ((30, 29), "HL", "LH"),
        ((35, 34), "HL", "LH"),
        ((25, 26), "ML", "LM"),
        ((8, 14, 15), "HLL", "MMM"),
        ((6, 16, 17), "HLL", "MMM"),
        ((2, 3, 7), "MMM", "HLL"),
    ),
}

COUNTS = {"qwen3_1_7b": (9, 1, 18), "qwen3_4b": (10, 6, 20)}
BITS = {"H": (8, 4), "M": (4, 4), "L": (4, 2)}
PERMUTATION = (0, 1, 2, 4, 3, 6, 7, 5)
PAIRS = tuple(combinations(range(8), 2))


def kv_bytes(mask: str) -> int:
    """CL1024, 8 KV heads, d=128, packed codes and two FP16 vector scales."""
    vector_bytes = sum(128 * sum(BITS[state]) // 8 + 4 for state in mask)
    return 1024 * 8 * vector_bytes


def plans(mid: str, baseline: str) -> dict[int, str]:
    """Use the layer order in each group exactly as supplied, even if descending."""
    if (
        mid not in GROUPS
        or len(baseline) != sum(COUNTS[mid])
        or tuple(baseline.count(c) for c in "HML") != COUNTS[mid]
    ):
        raise ValueError("Expected the fixed DP+CTF starting counts")
    groups = GROUPS[mid]
    used: set[int] = set()
    for positions, before, after in groups:
        if (
            len(set(positions)) != len(positions)
            or used.intersection(positions)
            or not all(0 <= p < len(baseline) for p in positions)
            or "".join(baseline[p] for p in positions) != before
            or len(after) != len(before)
            or kv_bytes(before) != kv_bytes(after)
        ):
            raise ValueError("Groups overlap, change budget or disagree with DP+CTF")
        used.update(positions)
    result = {}
    for code in range(256):
        states = list(baseline)
        for i, (positions, _, after) in enumerate(groups):
            if code & (1 << i):
                for pos, state in zip(positions, after, strict=True):
                    states[pos] = state
        result[code] = "".join(states)
    if len(set(result.values())) != 256 or {
        kv_bytes(mask) for mask in result.values()
    } != {len(baseline) * 1024 * 8 * (128 + 4)}:
        raise ValueError("Expected 256 distinct 4-bit placements with equal cache size")
    return result


def designs() -> tuple[np.ndarray, np.ndarray]:
    h = hadamard(8, dtype=np.int64)
    hb = h[:, PERMUTATION]
    hb[:, 0] *= -1
    return np.vstack((h, -h)), np.vstack((hb, -hb))


def keys() -> list[int]:
    """Design A followed by B, each in original Sylvester row order."""
    return ((np.vstack(designs()) > 0) @ (1 << np.arange(8))).tolist()


def audit() -> dict:
    """Check orthogonality and signatures. Distinct signatures can still alias."""
    a, b = designs()
    x = np.vstack((a, b))
    z = np.column_stack([x[:, i] * x[:, j] for i, j in PAIRS])
    signatures = {(i ^ j, PERMUTATION[i] ^ PERMUTATION[j]) for i, j in PAIRS}
    # Compare columns up to overall sign. A pair aliases three other pairs
    # in each individual foldover. The two alias partitions differ.
    unique = np.unique(z * z[0], axis=1).shape[1]
    rank = int(np.linalg.matrix_rank(z))
    full_rank = int(np.linalg.matrix_rank(np.column_stack((np.ones(32), x, z))))
    if (
        any(not np.array_equal(d.T @ d, 16 * np.eye(8)) for d in (a, b))
        or len(set(keys())) != 32
        or len(signatures) != 28
        or unique != 28
        or rank != 14
        or full_rank != 23
    ):
        raise ValueError("Unexpected foldover design, pair signatures or ranks")
    return dict(
        permutation=list(PERMUTATION),
        rows=keys(),
        gram_a=(a.T @ a).tolist(),
        gram_b=(b.T @ b).tolist(),
        unique_signatures=unique,
        pair_rank=rank,
        full_rank=full_rank,
    )


def _consensus(a: float, b: float) -> float:
    if a * b <= 0:
        return 0.0
    return math.copysign(min(abs(a), abs(b)), a)


def _read(loss: dict[int, float], codes: list[int]) -> list[float]:
    if any(c not in loss or not math.isfinite(loss[c]) for c in codes):
        raise ValueError("Missing or non-finite NLL for a required placement")
    return [float(loss[c]) for c in codes]


def infer(loss: dict[int, float]) -> dict:
    """Use only the 32 designated losses, regardless of other cached results."""
    design = audit()
    values = _read(loss, design["rows"])
    a, b = designs()

    def signed(x: np.ndarray, start: int, divisor: int) -> float:
        # fsum cancels large common offsets and preserves exact contrast ties.
        return math.fsum(int(t) * values[start + r] for r, t in enumerate(x)) / divisor

    main = 0
    effects = []
    for i in range(8):
        da = signed(a[:, i], 0, 8)
        db = signed(b[:, i], 16, 8)
        d = _consensus(da, db)
        effects.append(
            dict(i=i, delta_a=da, delta_b=db, delta=d, agree=da * db > 0, apply=d < 0)
        )
        if d < 0:
            main |= 1 << i
    pairs = []
    for i, j in PAIRS:
        ba = signed(a[:, i] * a[:, j], 0, 16)
        bb = signed(b[:, i] * b[:, j], 16, 16)
        bij = _consensus(ba, bb)
        pairs.append(
            dict(
                i=i,
                j=j,
                b_a=ba,
                b_b=bb,
                b=bij,
                estimate=4 * bij,
                agree=ba * bb > 0,
                signature_a=i ^ j,
                signature_b=PERMUTATION[i] ^ PERMUTATION[j],
                sign_b=-1 if i == 0 else 1,
            )
        )
    strongest = max(pairs, key=lambda r: abs(r["b"]))
    fallback = strongest["b"] == 0
    if fallback:
        i, j = sorted(sorted(range(8), key=lambda k: abs(effects[k]["delta"]))[:2])
    else:
        i, j = strongest["i"], strongest["j"]
    for row in pairs:
        row["selected"] = (row["i"], row["j"]) == (i, j)
    off = main & ~((1 << i) | (1 << j))
    square = [off, off | (1 << j), off | (1 << i), off | (1 << i) | (1 << j)]
    return dict(
        main=main,
        pair=[i, j],
        square=square,
        main_effects=effects,
        interactions=pairs,
        fallback=fallback,
    )


def contrast(loss: dict[int, float], square: list[int]) -> dict:
    """Measure changes conditional on the other group at settings 0 and 1."""
    f00, f01, f10, f11 = _read(loss, square)
    di0, di1 = f10 - f00, f11 - f01
    dj0, dj1 = f01 - f00, f11 - f10
    return dict(
        f00=f00,
        f01=f01,
        f10=f10,
        f11=f11,
        di0=di0,
        di1=di1,
        dj0=dj0,
        dj1=dj1,
        flip_i=di0 * di1 < 0,
        flip_j=dj0 * dj1 < 0,
        actual=math.fsum((f11, -f10, -f01, f00)),
    )
