# SPDX-License-Identifier: BSD-3-Clause
"""Fixed Phase 2-A interventions. String IDs keep new probes out of BOKS bit codes."""

from __future__ import annotations

from itertools import combinations

from boks_design import BITS, GROUPS, kv_bytes
from pgme_inputs import HERE

MID = "qwen3_4b"
BASE = "cb04540475220134a68bd608ea98a71a06fb24fc"
OUT = HERE / "experiments/pgme_kv_phase2a"
PHASE1 = "8840c85d0df1f330dcc9f224076f628cc1aae676c46a28a95bc02861f611a5d5"
CANDIDATES = ("G2", "G4", "G6")
PROBES = ("G7", "G8", "A", "B", "C")
NEW = PROBES[2:]
NAMES = {("G7", "G8"): "original", ("G7", "A"): "early", ("B", "C"): "late"}
PAIRS = {NAMES.get(pair, "+".join(pair)): pair for pair in combinations(PROBES, 2)}
TARGETS = tuple("+".join(pair) for pair in combinations(CANDIDATES, 2))
TEST = ("DP", *CANDIDATES, *TARGETS)
FRESH = tuple(name for p in NEW for name in (p, *(f"{p}+{i}" for i in CANDIDATES)))
EDITS = {
    **{f"G{i}": spec for i, spec in enumerate(GROUPS[MID], 1)},
    "A": ((4, 18, 19), "HLL", "MMM"),
    "B": ((10, 20, 21), "HLL", "MMM"),
    "C": ((30, 31, 32), "HLL", "MMM"),
}
LAYERS = {name: spec[0] for name, spec in EDITS.items()}
SIZES = (8, 16, 32, 48, 64)
CACHE_BYTES = 38928384


def legacy(code: int) -> str:
    """Probe first, otherwise increasing group number."""
    return (
        "+".join(
            i
            for i in (*PROBES[:2], *(f"G{j}" for j in range(1, 7)))
            if code & (1 << (int(i[1:]) - 1))
        )
        or "DP"
    )


def masks(base: str) -> dict[str, str]:
    if len(base) != 36 or kv_bytes(base) != CACHE_BYTES:
        raise ValueError("Wrong DP geometry")
    active = [l for i in (*CANDIDATES, *PROBES) for l in LAYERS[i]]
    if len(active) != len(set(active)):
        raise ValueError("Overlapping candidate or probe")
    table = {}
    for name in (*(legacy(i) for i in range(256) if i.bit_count() <= 2), *FRESH):
        mask = list(base)
        if name != "DP":
            for g in name.split("+"):
                indices, before, after = EDITS[g]
                if "".join(mask[i] for i in indices) != before:
                    raise ValueError(f"{g}: mismatched source state")
                for i, v in zip(indices, after, strict=True):
                    mask[i] = v
        value = "".join(mask)
        if kv_bytes(value) != CACHE_BYTES or sum(sum(BITS[c]) for c in value) != 8 * 36:
            raise ValueError("Unexpected cache budget")
        table[name] = value
    if len(set(table.values())) != 49 or not set(TEST) <= table.keys():
        raise ValueError("Duplicate/missing masks")
    return table
