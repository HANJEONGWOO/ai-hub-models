# SPDX-License-Identifier: BSD-3-Clause
"""Audit the published value-centroid experiment without GPU weights."""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
OUT = TOOLS / "experiments/value_centroids_gpu"
METHODS = ("baseline", "layer", "head")
STATES = ("K4/V2", "K4/V4", "K8/V4")


def read_csv(filename: str) -> list[dict]:
    with (OUT / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_frozen_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    fit = importlib.import_module("value_centroid_fit")
    run = json.loads((OUT / "run.json").read_bytes())
    centroids = json.loads((OUT / "centroids.json").read_bytes())
    assert centroids["config_hash"] == run["config_hash"]
    assert centroids["calibration_tokens"] == [
        d["tokens_sha256"] for d in run["windows"]["calibration"]
    ]
    for filename, field in [
        ("centroids_fp16.npz", "fp16_sha256"),
        ("moments.npz", "moments_sha256"),
    ]:
        assert hashlib.sha256((OUT / filename).read_bytes()).hexdigest() == run[field]
    with (
        np.load(OUT / "moments.npz") as stats,
        np.load(OUT / "centroids_fp16.npz") as arrays,
    ):
        for state in STATES:
            code = state.lower().replace("/", "")
            levels = 1 << int(state[-1])
            saved = centroids["tables"][state]
            for method, shape in zip(
                METHODS, [(levels,), (28, levels), (28, 8, levels)], strict=True
            ):
                table = arrays[f"{code}_{method}"]
                assert table.dtype == np.float16 and table.shape == shape
                np.testing.assert_array_equal(table, saved[method])
                np.testing.assert_array_equal(table, -table[..., ::-1])
                assert (np.diff(table) > 0).all() and np.isfinite(table).all()
            for i, layer in enumerate(stats[code]):
                shared, heads = fit.fitted_luts(layer)
                np.testing.assert_array_equal(shared, saved["layer"][i])
                np.testing.assert_array_equal(heads, saved["head"][i])
        for method in ("layer", "head"):
            size = sum(
                arrays[f"k{k}v{v}_{method}"][i].nbytes
                for i, (k, v) in enumerate(run["bits"])
            )
            assert size == run["lut_bytes"][method]


def test_attention_metrics() -> None:
    run = json.loads((OUT / "run.json").read_bytes())
    data = read_csv("head_sums.csv")
    assert len(data) == 2 * 28 * 8 * 3
    summary = read_csv("attention.csv")
    assert len(summary) == 2 * 4 * 3
    for row in summary:

        def active(entry: dict, row: dict = row) -> bool:
            k, v = run["bits"][int(entry["layer"])]
            state = f"K{k}/V{v}" if row["kv"] == "H09" else row["kv"]
            return entry["split"] == row["split"] and entry["kv"] == state

        items = [x for x in data if active(x)]
        assert len(items) == len({(x["layer"], x["kv_head"]) for x in items}) == 28 * 8
        error = math.fsum(float(x[row["method"] + "_sse"]) for x in items)
        energy = math.fsum(float(x["reference_energy"]) for x in items)
        assert float(row["mse"]) == pytest.approx(
            error / (8 * 28 * 16 * 1024 * 128), rel=1e-12
        )
        assert float(row["relative_mse_pct"]) == pytest.approx(
            100 * error / (energy + 1e-12), rel=1e-12
        )


def test_h09_attribution() -> None:
    raw = read_csv("head_sums.csv")
    parts = read_csv("h09_contribution.csv")
    assert len(parts) == 6
    for split in ("calibration", "test"):
        active = [r for r in raw if r["split"] == split and r["in_h09"] == "True"]
        assert len(active) == 224
        by_state = [r for r in parts if r["split"] == split]
        assert sum(
            float(r["share_of_total_sse_reduction_pct"]) for r in by_state
        ) == pytest.approx(100)
        for row in by_state:
            heads = [r for r in active if r["kv"] == row["kv"]]
            assert len(heads) == int(row["kv_heads"]) == 8 * int(row["layer_count"])
            for m in METHODS:
                assert float(row[m + "_sse"]) == pytest.approx(
                    math.fsum(float(r[m + "_sse"]) for r in heads), rel=1e-12
                )
            for m in ("baseline", "layer"):
                assert int(row["heads_better_vs_" + m]) == sum(
                    float(r["head_mse"]) < float(r[m + "_mse"]) for r in heads
                )


def test_paired_quality() -> None:
    meta = json.loads((OUT / "run.json").read_text())
    manifest = meta["windows"]
    ids = {s: {d["tokens_sha256"] for d in manifest[s]} for s in manifest}
    assert len(ids["calibration"] | ids["test"]) == 16
    docs = read_csv("document_nll.csv")
    assert len(docs) == 24
    assert {x["config_hash"] for x in docs} == {meta["config_hash"]}
    assert meta["kv_bytes"] == 30277632
    summary = read_csv("nll.csv")
    assert {r["method"] for r in summary} == set(METHODS)
    for row in summary:
        paired = [r for r in docs if r["method"] == row["method"]]
        assert {r["tokens_sha256"] for r in paired} == ids["test"]
        assert all(int(r["scored_tokens"]) == 1023 for r in paired)
        mean = math.fsum(float(r["nll_sum"]) for r in paired) / 8184
        assert float(row["mean_nll"]) == pytest.approx(mean, rel=1e-13)
        assert float(row["ppl"]) == pytest.approx(math.exp(mean), rel=1e-13)


def test_paired_intervals() -> None:
    scores = {
        (r["method"], r["file"]): float(r["nll_sum"]) / 1023
        for r in read_csv("document_nll.csv")
    }
    files = sorted({file for _, file in scores})
    assert len(files) == 8
    indices = np.random.default_rng(42).integers(0, 8, (20000, 8))
    pairs = read_csv("paired.csv")
    assert {(p["method"], p["control"]) for p in pairs} == {
        ("layer", "baseline"),
        ("head", "baseline"),
        ("head", "layer"),
    }
    for p in pairs:
        diffs = np.array(
            [scores[p["method"], f] - scores[p["control"], f] for f in files]
        )
        np.testing.assert_allclose(
            [float(p["lower_95"]), float(p["upper_95"])],
            np.quantile(diffs[indices].mean(1), [0.025, 0.975]),
            atol=1e-13,
        )
        assert float(p["delta_nll"]) == pytest.approx(diffs.mean(), abs=1e-13)
        assert int(p["better_docs"]) == (diffs < 0).sum()
        assert int(p["worse_docs"]) == (diffs > 0).sum()
