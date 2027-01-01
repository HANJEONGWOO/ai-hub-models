# SPDX-License-Identifier: BSD-3-Clause
"""Read the committed calibration experiment, with independent split access."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from boks_design import GROUPS, kv_bytes
from pgme_search import CODES

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "experiments/kv_calibration_generalization"
OUT = HERE / "experiments/pgme_kv_phase1"
BASE = "9502e433302397dc2efb9ebde1380d37b53e68d4"
ARCHIVE = "b9a50f5a75d2c3ad57c1f4b155ea1eae38e1e2c9e28d0873634f1da728c3486e"
MODELS = tuple(GROUPS)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(name: str) -> list[dict]:
    with (SOURCE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def audit() -> tuple[np.ndarray, dict, dict]:
    path = SOURCE / "outputs.json"
    if sha(path) != ARCHIVE:
        raise ValueError("Unexpected calibration archive")
    registry = json.loads(path.read_bytes())
    for name, digest in registry["files"].items():
        if name.endswith(".csv") and sha(SOURCE / name) != digest:
            raise ValueError(f"Changed source {name}")
    for name, key in (("data/manifest.json", "manifest"), ("policy.json", "policy")):
        if sha(SOURCE / name) != registry["sources"][key]:
            raise ValueError(name)
    perms = rows("permutations.csv")
    orders = np.array([list(map(int, x["order"].split())) for x in perms])
    if [int(x["seed"]) for x in perms] != list(range(100)) or not np.array_equal(
        orders, np.stack([np.random.default_rng(s).permutation(64) for s in range(100)])
    ):
        raise ValueError("Different historical permutations")

    documents = rows("documents.csv")
    plans = {}
    common = []
    for mid in MODELS:
        docs = [
            {k: v for k, v in x.items() if k != "model"}
            for x in documents
            if x["model"] == mid
        ]
        if (
            len(docs) != 96
            or any(
                len({d[k] for d in docs}) != 96
                for k in ("document_sha256", "tokens_sha256", "file")
            )
            or (common and docs != common)
        ):
            raise ValueError("Duplicated documents or model-dependent split")
        common = docs
        for key, n in (("calibration", 64), ("test", 32)):
            if [int(d["number"]) for d in docs if d["split"] == key] != list(range(n)):
                raise ValueError("Missing document")
        specs = {int(x["code"]): x for x in rows("placements.csv") if x["model"] == mid}
        if (
            tuple(sorted(specs)) != CODES
            or len({v["config_hash"] for v in specs.values()}) != 37
        ):
            raise ValueError("Missing/duplicated placement")
        start = specs[0]["mask"]
        for code, plan in specs.items():
            mask = list(start)
            for j, (layers, before, after) in enumerate(GROUPS[mid]):
                if "".join(start[l] for l in layers) != before:
                    raise ValueError("Incorrect starting mask")
                if code & (1 << j):
                    for layer, state in zip(layers, after, strict=True):
                        mask[layer] = state
            if (
                "".join(mask) != plan["mask"]
                or kv_bytes(plan["mask"]) != int(plan["cache_bytes"])
                or int(plan["cache_bytes"]) != kv_bytes(start)
                or not math.isclose(float(plan["k_bits"]) + float(plan["v_bits"]), 8)
            ):
                raise ValueError("Budget or layer mismatch")
        plans[mid] = specs
    return orders, plans, registry["files"]


def panel(split: str) -> dict[str, dict[int, np.ndarray]]:
    n = {"calibration": 64, "test": 32}[split]
    docs = {
        (x["model"], x["file"]): int(x["number"])
        for x in rows("documents.csv")
        if x["split"] == split
    }
    data = {mid: {c: np.full(n, np.nan) for c in CODES} for mid in MODELS}
    for row in rows("document_nll.csv"):
        if row["split"] != split:
            continue
        mid = row["model"]
        j = docs[mid, row["file"]]
        a = data[mid][int(row["code"])]
        x = float(row["nll"])
        if (
            not np.isnan(a[j])
            or int(row["scored_tokens"]) != 1023
            or x != float(row["nll_sum"]) / 1023
            or not math.isclose(math.exp(x), float(row["ppl"]), rel_tol=1e-13)
        ):
            raise ValueError("Bad or repeated document loss")
        a[j] = x
    for model in data.values():
        for series in model.values():
            if not np.isfinite(series).all():
                raise ValueError("Missing cell")
            series.flags.writeable = False
    return data
