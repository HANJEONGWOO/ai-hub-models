# SPDX-License-Identifier: BSD-3-Clause
"""CPU tests for the V centroid deployment comparison."""

from __future__ import annotations

import csv
import hashlib
import importlib
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def report(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("placement_centroid_report")


def _write(path: Path, data: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def test_original_h09(report: ModuleType, tmp_path: Path) -> None:
    result = report.collect(tmp_path, report.SMALL)
    for table in ("attention", "paired", "nll"):
        for old in report.rows(report.ORIGINAL / (table + ".csv")):
            if table == "attention" and (old["kv"], old["split"]) != ("H09", "test"):
                continue
            new = result["summary" if table == "nll" else table]
            (row,) = [
                r
                for r in new
                if (r["method"], r.get("control"))
                == (old["method"], old.get("control"))
            ]
            for key in row.keys() & old.keys() - {"method", "control"}:
                assert float(row[key]) == pytest.approx(float(old[key]), abs=1e-12)


@pytest.fixture
def measured(tmp_path: Path, report: ModuleType) -> Path:
    """Create fitted-score stand-ins on the four additional archived test sets."""
    source = report.rows(report.DP / "document_nll.csv")
    root = tmp_path / "inputs"
    for model, (layers, heads) in zip(
        report.MODELS[1:], [(36, 32), (36, 32), (28, 24), (32, 32)], strict=True
    ):
        folder = root / model
        folder.mkdir(parents=True)
        (folder / "centroids.json").write_bytes(b"{}")
        scores = []
        attention = []
        for method, sign in zip(report.METHODS[1:], (0, 1, -1), strict=True):
            attention.append(
                dict(
                    model=model,
                    method=method,
                    sse=100 + sign,
                    energy=200,
                    elements=8 * layers * heads * 1024 * 128,
                )
            )
            data = [r for r in source if r["model"] == model and r["method"] == "ctf"]
            for j, base in enumerate(data):
                total = float(base["nll_sum"]) + sign * (j + 1)
                scores.append(
                    {
                        **base,
                        "method": method,
                        "nll_sum": total,
                        "mean_nll": total / 1023,
                        "ppl": math.exp(total / 1023),
                        "centroids_sha256": hashlib.sha256(b"{}").hexdigest(),
                    }
                )
        np.random.default_rng(10).shuffle(scores)
        _write(folder / "document_nll.csv", scores)
        _write(folder / "attention.csv", attention)
    return root


def test_five_models(report: ModuleType, measured: Path, tmp_path: Path) -> None:
    out = tmp_path / "report"
    report.publish(measured, out)
    assert len(report.rows(out / "document_nll.csv")) == 160
    assert len(report.rows(out / "summary.csv")) == 20
    for r in report.rows(out / "attention.csv"):
        if r["method"] == "head" and r["model"] != report.SMALL:
            assert float(r["relative_mse_pct"]) == 49.5
            assert float(r["reduction_vs_ctf_pct"]) == 1.0
    comparisons = report.rows(out / "paired.csv")
    assert len(comparisons) == 30
    delta = -np.arange(1, 9) / 1023
    resamples = np.random.default_rng(42).choice(delta, (20000, 8))
    for r in comparisons:
        if r["model"] == report.SMALL:
            continue
        if r["control"] == "baseline" and r["method"] == "head":
            assert int(r["better_docs"]) == 8
            assert float(r["delta_nll"]) == pytest.approx(delta.mean())
            assert float(r["ppl_reduction_pct"]) == pytest.approx(
                100 * (1 - math.exp(delta.mean()))
            )
            np.testing.assert_allclose(
                [float(r[k]) for k in ("lower_95", "upper_95")],
                np.percentile(resamples.mean(1), [2.5, 97.5]),
                atol=1e-13,
            )
        if r["model"] == report.MODELS[-1] and r["method"] == "baseline":
            assert int(r["equal_docs"]) == 8


@pytest.mark.parametrize(
    ("filename", "field", "bad"),
    [
        ("document_nll", "tokens_sha256", "different"),
        ("document_nll", "scored_tokens", 1024),
        ("document_nll", "config_hash", "other"),
        ("document_nll", "centroids_sha256", "stale"),
        ("document_nll", "nll_sum", 0),
        ("document_nll", "ppl", 1),
        ("attention", "energy", 1),
        ("attention", "elements", 1024),
        ("attention", "sse", math.nan),
    ],
)
def test_invalid_rows(
    report: ModuleType, measured: Path, filename: str, field: str, bad: object
) -> None:
    model = report.MODELS[1]
    path = measured / model / (filename + ".csv")
    records = report.rows(path)
    records[0][field] = bad
    _write(path, records)
    with pytest.raises(ValueError, match=model):
        report.collect(measured, model)


def test_rebuild_published_results(report: ModuleType, tmp_path: Path) -> None:
    """Check the fitted FP16 values and the real matched rows on a CPU-only host."""
    source = report.REPORTS / "placement_centroids_gpu"
    report.archive(source, tmp_path)
    report.publish(tmp_path, tmp_path)
    details = report.rows(tmp_path / "by_precision.csv")
    for total in report.rows(tmp_path / "attention.csv"):
        if total["method"] == "baseline":
            continue
        selected = [
            row
            for row in details
            if (row["model"], row["method"]) == (total["model"], total["method"])
        ]
        for key in ("sse", "energy"):
            assert sum(float(r[key]) for r in selected) == pytest.approx(
                float(total[key]), rel=1e-12
            )
        assert sum(
            float(r["share_of_total_sse_reduction_pct"]) for r in selected
        ) == pytest.approx(100)
    for filename in (
        "summary.csv",
        "document_nll.csv",
        "paired.csv",
        "attention.csv",
        "by_precision.csv",
    ):
        for actual, expected in zip(
            report.rows(tmp_path / filename),
            report.rows(source / filename),
            strict=True,
        ):
            assert actual.keys() == expected.keys()
            for name, value in actual.items():
                if name in {
                    "method",
                    "kv",
                    "control",
                    "file",
                    "title",
                    "model",
                    "config_hash",
                    "centroids_sha256",
                    "tokens_sha256",
                }:
                    assert value == expected[name]
                else:
                    assert float(value) == pytest.approx(
                        float(expected[name]), rel=1e-11, abs=1e-12
                    )
