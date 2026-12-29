# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for pooled objectives, validation-only selection and paired results."""

import importlib
import json
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def report(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("projection_report")


def test_identical_archived_grid(report: ModuleType, tmp_path: Path) -> None:
    """Use the original Qwen3-1.7B sweep on both sides as a negative control."""
    mid = report.MODELS[0]
    src = report.EXPERIMENTS / "dp_sweep_gpu" / mid
    dst = tmp_path / mid
    dst.mkdir()
    plans = report.read(src / "plans.json")
    masks = {
        name: dict(
            bits=p["bits"],
            k8_layers=p["k8_layers"],
            v4_layers=p["v4_layers"],
            k_mean=p["key_average_bits"],
            v_mean=p["value_average_bits"],
            config_hash=p["config_hash"],
            cache_bytes=p["allocated_cache_bytes"],
        )
        for name, p in plans.items()
    }
    search = report.read(src / "search.json")
    trace = {
        key: {k: v[k] for k in ("winner", "mean_nll", "count", "visited", "rounds")}
        for key, v in search.items()
    }
    for name, obj in (("plans", masks), ("selection", trace)):
        (dst / (name + ".json")).write_text(
            json.dumps(dict.fromkeys(report.METHODS, obj))
        )
    docs = [
        dict(r, model=mid, method=method)
        for r in report.rows(src / "document_nll.csv")
        if r["plan"] in masks
        for method in report.METHODS
    ]
    report._export(dst / "document_nll.csv", docs)
    data = []
    for row in report.rows(src / "layers.csv"):
        for tier, (k, v) in zip(("low", "medium", "high"), report.TIERS, strict=True):
            sse = float(row[tier + "_error_pct"])
            item = dict(layer=row["layer"], k=k, v=v)
            for m in report.METHODS:
                item[m + "_sse"] = sse
                item[m + "_energy"] = 100
                item[m + "_error"] = sse / 100
            data.append(item)
    report._export(dst / "errors.csv", data)
    tables = report.collect(tmp_path, mid)
    assert len(tables["budgets"]) == len(tables["union"]) == 10
    assert len(tables["placements"]) == 280
    assert len(tables["document_delta"]) == 8 * len(tables["paired"])
    assert all(row["delta_rho"] == 0 for row in tables["spearman"])
    assert all(row["changed_layers"] == 0 for row in tables["budgets"])
    assert all(row["ctf_h"] == row["exhaustive_h"] == 9 for row in tables["search"])
    for row in tables["paired"]:
        if row["control"] == "attention":
            assert row["equal_docs"] == 8
            assert row["lower_95"] == row["upper_95"] == row["delta_nll"] == 0
    assert tables["summary"][0]["boundary_ppl"] == pytest.approx(19.7741, abs=0.00005)
    assert tables["summary"][0]["projection_ppl"] == pytest.approx(19.3136, abs=0.00005)
    with pytest.raises(ValueError, match="duplicate"):
        report._losses(
            mid,
            dict.fromkeys(report.METHODS, masks),
            report._windows(mid),
            [*docs, docs[0]],
        )
    docs[0]["tokens_sha256"] = "wrong"
    with pytest.raises(ValueError, match="window"):
        report._losses(
            mid, dict.fromkeys(report.METHODS, masks), report._windows(mid), docs
        )


def test_paired_documents(report: ModuleType) -> None:
    docs = {str(j): dict(title="Test", tokens_sha256=str(j)) for j in range(8)}
    a = {k: 1023 * (1 + int(k)) for k in docs}
    b = {k: v + int(k) - 4 for k, v in a.items()}
    result = dict(document_delta=[], paired=[])
    row = report._compare(
        result, "fixture", "test", docs, a, b, "attention", 2, 3, "ctf"
    )
    delta = (np.arange(8) - 4) / 1023
    sample = np.random.default_rng(42).choice(delta, size=(20000, 8))
    np.testing.assert_allclose(
        [row["lower_95"], row["upper_95"]],
        np.percentile(sample.mean(axis=1), [2.5, 97.5]),
    )
    assert row["ppl_reduction_pct"] == pytest.approx(-100 * math.expm1(delta.mean()))
    assert (row["better_docs"], row["equal_docs"], row["worse_docs"]) == (4, 1, 3)
    assert row["ppl_reduction_lower_95_pct"] < row["ppl_reduction_upper_95_pct"]


def test_spearman_same_masks(report: ModuleType) -> None:
    rows = [
        dict(
            origin=origin,
            attention_error=i,
            projection_error=4 - i,
            validation_nll=i,
            test_nll=4 - i,
        )
        for i, origin in enumerate(("both", "attention", "projection", "both"))
    ]
    for row in report._correlations("fixture", rows):
        assert row["candidates"] == (4 if row["cohort"] == "union" else 3)
        expected = 1 if row["split"] == "validation" else -1
        assert row["attention_rho"] == expected
        assert row["projection_rho"] == -expected
