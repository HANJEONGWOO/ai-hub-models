# SPDX-License-Identifier: BSD-3-Clause
"""Accounting for the KVEF model, token and head summaries."""

import importlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def report(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[4] / "scripts/llm/turboquant")
    )
    return importlib.import_module("kvef_report")


def test_paired_delta_sign_and_scale(report: ModuleType) -> None:
    a = np.arange(8, dtype=np.float64)
    r = report.paired(a, a - 0.125)
    assert r["lower95"] == r["upper95"] == r["delta_nll"] == -0.125
    assert r["improved"] == 8
    assert r["ppl_reduction_pct"] == pytest.approx(100 * (1 - np.exp(-0.125)))
    with pytest.raises(ValueError, match="same eight"):
        report.paired(a, a[:-1])


def test_histogram_buckets(report: ModuleType) -> None:
    h = np.zeros((2, 8, 40), dtype=int)
    h[:, :, 24] = 3
    h[:, :, 25] = 5
    h[:, :, 34] = 7
    h[:, :, 35] = 11
    np.testing.assert_array_equal(
        report.frequencies(h), np.tile([3, 12, 11], (2, 8, 1))
    )


def test_relative_error_and_interactions(report: ModuleType) -> None:
    fields = [
        "value_mse",
        "output_mse",
        "output_sse",
        "output_energy",
        "individual",
        "interaction",
        "paired_interaction",
        "value_only_mse",
        "fixed_a_mse",
        "error_cosine",
    ]
    arr = np.tile([1, 1, 4, 5, 4, -1, -0.75, 3, 1, 0.1], (len(report.METHODS), 2, 1))
    arr[:, 1, 3] = 15
    arr[1, :, 2] = 3
    data = report.local_scores(arr, fields)
    assert data[0]["output_relative_mse"] == pytest.approx(8 / 20)
    assert data[1]["output_relative_mse_reduction_pct"] == pytest.approx(25.0)
    assert data[0]["other_interaction"] == -0.25
    arr[0, 0, 4] += 0.1
    with pytest.raises(ValueError, match="decomposition"):
        report.local_scores(arr, fields)
