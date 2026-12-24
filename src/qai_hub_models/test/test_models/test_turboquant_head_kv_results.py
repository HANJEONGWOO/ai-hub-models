# SPDX-License-Identifier: BSD-3-Clause
"""Reproduce the head allocation and pooled quality from published CPU-readable files."""

import csv
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
REPORTS = TOOLS / "experiments"


def rows(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def assert_table(path: Path, expected: list[dict]) -> None:
    for row, calc in zip(rows(path), expected, strict=True):
        assert row.keys() == calc.keys()
        for key, value in calc.items():
            if isinstance(value, float):
                assert float(row[key]) == pytest.approx(value, abs=1e-12)
            else:
                assert row[key] == str(value)


@pytest.mark.parametrize("model", ["qwen3_1_7b", "qwen3_4b", "qwen3_8b"])
def test_head_study(model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    solver = importlib.import_module("head_kv_plans")
    metrics = importlib.import_module("head_kv_compare")
    report = REPORTS / "head_kv_gpu" / model
    previous = REPORTS / "gain_kv_gpu" / model
    stats = json.loads((report / "head_scores.json").read_text())
    energy = np.array(stats["reference_energy"])
    sse = np.array(stats["error_sums"])
    layer_scores = rows(previous / "layers.csv")
    expected = [
        [float(r[f"{tier}_error_pct"]) for tier in solver.TIERS] for r in layer_scores
    ]
    assert len(stats["documents_sha256"]) == 8
    np.testing.assert_allclose(
        100 * sse.sum(axis=1) / (energy.sum(axis=1)[:, None] + 1e-12),
        expected,
        rtol=1e-10,
    )
    plans = solver.build_plans(
        model, energy, sse, json.loads((previous / "plans.json").read_text())
    )
    frozen = json.loads((report / "plans.json").read_text())
    for name, plan in plans.items():
        assert plan["config_hash"] == frozen[name]["config_hash"]
        assert plan["bits"] == frozen[name]["bits"]
        assert plan["tiers"] == frozen[name]["tiers"]
    assert_table(report / "heads.csv", solver.head_rows(energy, sse, plans))
    windows = json.loads((report / "windows.json").read_text())
    assert len({d["document_sha256"] for docs in windows.values() for d in docs}) == 24
    docs = rows(report / "document_nll.csv")
    old = {
        (r["split"], r["plan"], r["file"]): r
        for r in rows(previous / "document_nll.csv")
    }
    tokens = {
        (s, d["file"]): d["tokens_sha256"] for s, ds in windows.items() for d in ds
    }
    for row in docs:
        s, name, file = row["split"], row["plan"], row["file"]
        assert tokens[s, file] == row["tokens_sha256"]
        assert row["config_hash"] == plans[name]["config_hash"]
        if name in ("early", "fixed"):
            prior = old[s, "dp" if name == "fixed" else "early", file]
            assert row["raw_sha256"] == prior["raw_sha256"]
            assert float(row["nll_sum"]) == float(prior["nll_sum"])
    parity = json.loads((report / "fixed_parity.json").read_text())
    control = old["validation", "dp", parity["file"]]
    assert parity["nll_sum"] == float(control["nll_sum"])
    assert parity["baseline_sha256"] == control["raw_sha256"]
    assert set(parity["canonical_max_abs"].values()) == {0.0}
    comparison, paired = metrics.summarize(docs, plans)
    assert_table(report / "comparison.csv", comparison)
    assert_table(report / "paired.csv", paired)
