# SPDX-License-Identifier: BSD-3-Clause
"""Reproduce the five-model allocation comparison on a CPU-only host."""

import csv
import importlib
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


def records(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_rebuild_projection_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    source = TOOLS / "experiments/output_projection_gpu"
    store = importlib.import_module("projection_archive")
    report = importlib.import_module("projection_report")
    store.archive(source, tmp_path, verify_sources=False)
    report.publish(tmp_path, tmp_path)
    assert len(records(tmp_path / "budgets.csv")) == 57
    assert len(records(tmp_path / "document_nll.csv")) == 2 * 57 * 2 * 8
    assert len(records(tmp_path / "errors.csv")) == 160 * 3
    gains = records(tmp_path / "depth_gains.csv")
    assert len(gains) == 5 * 4 * 2
    for mid in report.MODELS:
        all_h = [r for r in records(tmp_path / "budgets.csv") if r["model"] == mid]
        assert records(tmp_path / mid / "budgets.csv") == all_h
        for method in report.METHODS:
            quarters = [r for r in gains if r["model"] == mid and r["method"] == method]
            assert sum(float(r["medium_pct"]) for r in quarters) / 4 == pytest.approx(
                100 * float(all_h[0][method + "_error"])
            )
    for src in source.glob("*.csv"):
        for old, new in zip(records(src), records(tmp_path / src.name), strict=True):
            assert old.keys() == new.keys()
            for field, value in old.items():
                if value != new[field]:
                    assert float(new[field]) == pytest.approx(
                        float(value), abs=1e-12, rel=1e-11
                    )

    union = {(r["model"], r["config_hash"]): r for r in records(tmp_path / "union.csv")}
    for row in records(tmp_path / "budgets.csv"):
        left = union[row["model"], row["attention_hash"]]
        right = union[row["model"], row["projection_hash"]]
        # Each mask must be at least as good as its counterpart under its own objective.
        assert float(left["attention_error"]) <= float(right["attention_error"]) + 1e-14
        assert (
            float(right["projection_error"]) <= float(left["projection_error"]) + 1e-14
        )
        if row["h"] == "0":
            assert left == right
            assert row["changed_layers"] == "0"
            for stage in ("validation", "test"):
                assert (
                    row["attention_" + stage + "_nll"]
                    == row["projection_" + stage + "_nll"]
                )
