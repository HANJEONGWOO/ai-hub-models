# SPDX-License-Identifier: BSD-3-Clause
"""Use a scalar distortion table, keeping the original quota DP and layer plans."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_placement_common import plan, tokens
from dp_placement_inputs import ARCHIVE, DP, OUT, ROOT
from dp_placement_report import MODELS
from projection_path import STATES
from report_local_kv_scores import export_csv
from select_mixed_layers import OPTIONS, choose

EPSILON = 1e-12
METHODS = ("attention", "projection")
RUN = ARCHIVE / "output_projection_20261229"
SMALL = MODELS[0]


def assign(errors: np.ndarray) -> dict:
    """Only the three deployable states enter the solver, with the original tie break."""
    n = len(errors)
    if (
        n not in (28, 32, 36)
        or errors.shape != (n, 3)
        or not np.isfinite(errors).all()
        or np.any(errors < 0)
    ):
        raise ValueError("Expected finite N x 3 nonnegative errors")
    costs = [
        [
            float(row[STATES.index(pair)]) if pair in STATES else math.inf
            for pair in OPTIONS
        ]
        for row in errors
    ]
    result = {}
    for h in range(n // 3 + 1):
        bits = choose(costs, h, n - 2 * h)
        if tuple(bits.count(pair) for pair in STATES) != (2 * h, n - 3 * h, h):
            raise ValueError("Incorrect precision counts")
        result[f"h{h:02d}"] = plan("ctf", list(bits))
    return result


def archived(mid: str) -> tuple[dict, np.ndarray, dict]:
    """Check input windows, calibration SSE, grids and DP masks before measurement."""
    qwen = mid.startswith("qwen")
    relative = ARCHIVE / "relative_kv_20261124"
    if qwen:
        source = (
            relative if mid == SMALL else ARCHIVE / "adjacent_kv_scaling_20261124" / mid
        )
        where = relative
        folder = DP / mid
        meta = read(folder / "calibration_identity.json")
        checked(folder / "plans.json", meta["plans_sha256"])
        checked(source / "relative_scores.json", meta["calibration_scores_sha256"])
        docs = read(folder / "windows.json")["calibration"]
        expected = read(folder / "plans.json")
    else:
        source = where = ARCHIVE / "llama_kv_attention_20261208" / mid
        reference = ROOT / mid / "identity.json"
        checked(reference, read(OUT / "manifest.json")[mid]["identity_sha256"])
        meta = read(reference)
        checked(source / "relative_scores.json", meta["calibration_sha256"])
        expected = meta["grid"]
        docs = read(source / "data_manifest.json")["windows"]["calibration"]
        docs = [{**doc, "scored_tokens": doc["tokens"] - 1} for doc in docs]
    data = tokens(where / "assets", docs)
    score = read(source / "relative_scores.json")
    checked(source / "relative_scoring_identity.json", score["scoring_identity"])
    if score["epsilon"] != EPSILON or score["states"] != [list(p) for p in OPTIONS]:
        raise ValueError("Calibration state order or epsilon changed")
    blocks = []
    for d in docs:
        f = d["file"]
        path = source / "calibration" / Path(f).with_suffix(".json")
        checked(path, score["documents_sha256"][f])
        raw = read(path)
        if (
            raw["identity"] != score["scoring_identity"]
            or raw["tokens_sha256"] != d["tokens_sha256"]
            or raw["states"] != score["states"]
            or raw["reference_passes"] != 1
        ):
            raise ValueError(f"Changed calibration input at {mid}/{f}")
        blocks.append(
            np.column_stack(
                (
                    raw["reference_energy"],
                    np.array(raw["error_sums"])[:, [OPTIONS.index(s) for s in STATES]],
                )
            )
        )
    blocks = np.stack(blocks)
    errors = relative_error(blocks)
    np.testing.assert_allclose(
        errors,
        np.array(score["relative_errors"])[:, [OPTIONS.index(s) for s in STATES]],
        rtol=1e-13,
        atol=0,
    )
    baseline = assign(errors)
    if set(baseline) != set(expected) or any(
        expected[k]["bits"] != v["bits"]
        or expected[k]["config_hash"] != v["config_hash"]
        for k, v in baseline.items()
    ):
        raise ValueError("The previous DP allocation did not reproduce")
    return data, blocks, baseline


def relative_error(stats: np.ndarray) -> np.ndarray:
    if (
        stats.ndim != 3
        or stats.shape[0] != 8
        or stats.shape[2] != 4
        or not np.isfinite(stats).all()
        or (stats < 0).any()
        or (stats[:, :, 0] <= 0).any()
    ):
        raise ValueError("Invalid calibration statistics")
    pooled = stats.sum(axis=0, dtype=np.float64)
    return pooled[:, 1:] / (pooled[:, :1] + EPSILON)


def publish_plans(dst: Path, baseline: dict, measured: dict) -> dict:
    plans = {}
    rows = {}
    for method, stats in measured.items():
        pooled = stats.sum(axis=0, dtype=np.float64)
        errors = relative_error(stats)
        plans[method] = assign(errors)
        for i, layer in enumerate(errors):
            for j, (k, v) in enumerate(STATES):
                item = rows.setdefault((i, k, v), dict(layer=i, k=k, v=v))
                item[method + "_sse"] = pooled[i, j + 1]
                item[method + "_energy"] = pooled[i, 0]
                item[method + "_error"] = layer[j]
    if "attention" in plans and plans["attention"] != baseline:
        raise ValueError("Baseline DP plans changed")
    if any(grid["h00"] != baseline["h00"] for grid in plans.values()):
        raise ValueError("K4/V4 must match at H=0")
    export_csv(dst / "errors.csv", list(rows.values()))
    _freeze_json(dst / "plans.json", plans)
    return {f: digest(dst / f) for f in ("plans.json", "errors.csv")}
