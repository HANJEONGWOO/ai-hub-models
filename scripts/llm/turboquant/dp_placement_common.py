# SPDX-License-Identifier: BSD-3-Clause
"""Build paired K6/V2 controls and record per-document scores at CL1024."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest
from cross_model_plans import _freeze_json, layer_bits
from report_local_kv_scores import export_csv

from qai_hub_models.models.templates.llm.turboquant.cache import TurboQuantKVCache
from qai_hub_models.models.templates.llm.turboquant.config import (
    get_profile,
    mixed_kv_allocation_plan,
)

CONTROLS = {"odd": "interleaved", "boundary": "boundary"}
METHODS = (*CONTROLS, "fixed", "ctf")


def controls(n: int) -> dict[str, list]:
    return {name: layer_bits(n, 6, placement) for name, placement in CONTROLS.items()}


def plan(method: str, bits: list) -> dict:
    """Only the two static PU-K8 controls can use K8/V2. Each V is then V2."""
    n = len(bits)
    b = [list(p) for p in bits]
    k8 = [i for i, (k, _) in enumerate(b) if k == 8]
    v4 = [i for i, (_, v) in enumerate(b) if v == 4]
    if n not in (28, 32, 36) or sum(k + v for k, v in b) != 8 * n:
        raise ValueError("Unexpected model or budget")
    if method in CONTROLS:
        expected = (
            list(range(1, n, 2))
            if method == "odd"
            else [*range(n // 4), *range(3 * n // 4, n)]
        )
        if k8 != expected or b != [[8 if i in expected else 4, 2] for i in range(n)]:
            raise ValueError("Odd/Boundary must be half K8/V2, half K4/V2")
    elif any(pair not in ([8, 4], [4, 4], [4, 2]) for pair in b) or (
        method == "fixed" and len(k8) != n // 4
    ):
        raise ValueError("Unexpected DP precision mix")
    config = mixed_kv_allocation_plan(b)
    profile = get_profile(config["profile"], layer_plan=config)
    size = TurboQuantKVCache(profile, n, 8, 128, 1024).memory_report(1024)
    if (
        size.allocated_bytes != n * 8 * 132 * 1024
        or profile.config_hash() != config["config_hash"]
    ):
        raise ValueError("Cache size or config mismatch")
    return dict(
        bits=b,
        k8_layers=k8,
        v4_layers=v4,
        config_hash=config["config_hash"],
        k_mean=4 + 4 * len(k8) / n,
        v_mean=2 + 2 * len(v4) / n,
        cache_bytes=size.allocated_bytes,
    )


def tokens(folder: Path, docs: list) -> dict:
    if len(docs) != 8 or any(
        len({d[k] for d in docs}) != 8
        for k in ("file", "tokens_sha256", "document_sha256")
    ):
        raise ValueError("Expected eight distinct windows")
    result = {}
    for doc in docs:
        path = folder / doc["file"]
        checked(path, doc["tokens_sha256"])
        ids = np.fromfile(path, dtype="<i4")
        if ids.shape != (1024,) or doc["scored_tokens"] != 1023:
            raise ValueError("Invalid CL1024 window")
        result[doc["file"]] = ids
    return result


def record(
    mid: str, method: str, p: dict, doc: dict, source: str, path: Path, stats: dict
) -> dict:
    avg = stats["nll_sum"] / 1023
    if (
        stats["scored_tokens"] != 1023
        or not math.isfinite(avg)
        or avg <= 0
        or not math.isclose(avg, stats["mean_nll"], rel_tol=1e-12)
    ):
        raise ValueError("Invalid loss")
    return dict(
        model=mid,
        method=method,
        file=doc["file"],
        title=doc["title"].strip("= "),
        tokens_sha256=doc["tokens_sha256"],
        scored_tokens=1023,
        nll_sum=stats["nll_sum"],
        mean_nll=avg,
        ppl=math.exp(avg),
        **{k: p[k] for k in ("config_hash", "k_mean", "v_mean", "cache_bytes")},
        source=source,
        raw_sha256=digest(path),
    )


def finish(root: Path, mid: str, plans: dict, docs: list, rows: dict) -> None:
    _freeze_json(root / mid / "plans.json", plans)
    data = []
    for method in METHODS:
        group = [rows[method, d["file"]] for d in docs]
        ppl = math.exp(math.fsum(x["nll_sum"] for x in group) / (8 * 1023))
        print(mid, method, "PPL", ppl, flush=True)
        data.extend(group)
    export_csv(root / mid / "document_nll.csv", data)
