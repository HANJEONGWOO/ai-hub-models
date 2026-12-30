# SPDX-License-Identifier: BSD-3-Clause
"""Unit checks for budget accounting and paired JKQ reports."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def report(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("jkq_report")


@pytest.mark.parametrize(
    ("layers", "high"), [(28, 9), (36, 10), (36, 11), (28, 5), (32, 0)]
)
def test_memory(report: ModuleType, layers: int, high: int) -> None:
    mask = {
        "bits": [(8, 4)] * high
        + [(4, 4)] * (layers - 3 * high)
        + [(4, 2)] * (2 * high),
        "cache_bytes": layers * 8 * 132 * 1024,
        "k8_layers": list(range(high)),
    }
    base = report.memory("baseline", mask)["request_bytes"]
    same = report.memory("pu8_4", mask)["request_bytes"]
    assert same == base + (layers - high) * 8 * 256
    for name in ("first", "fixed", "jkq2", "jkq4", "jkq8", "uniform2"):
        assert same == report.memory(name, mask)["request_bytes"]
    for name in ("joint_only", "mean"):
        assert base == report.memory(name, mask)["request_bytes"]
    assert (
        report.memory("oracle1", mask)["request_bytes"]
        == base + (layers - high) * 8 * 190
    )


def test_selection_and_pairing(report: ModuleType) -> None:
    val = {k: np.ones((8, 1023)) for k in report.PRIMARY}
    assert report.choose(val)["winner"] == "jkq2"
    val["jkq8"][7, 0] = 0
    val["baseline"] = np.zeros((8, 1023))
    assert report.choose(val)["winner"] == "jkq8"
    a = np.arange(8, dtype=float)
    stats = report.paired(a, a - 0.125)
    assert stats["improved"] == 8 and stats["lower95"] == stats["upper95"] == -0.125
    assert stats["ppl_reduction_pct"] == pytest.approx(100 * (1 - np.exp(-0.125)))


def test_pooled_output_uses_energy(report: ModuleType) -> None:
    fields = [
        "key_mse",
        "difference_mse",
        "residual_mse",
        "kl",
        "mse",
        "sse",
        "energy",
        "mass2",
        "mass4",
        "mass8",
        "clip_rate",
        "shift_rms",
        "norm_delta",
        "index_change",
        "shift_kl",
        "shift_sse",
        "shift_energy",
        "shift_max_abs",
    ]
    observations = np.ones((2, len(fields)))
    observations[:, fields.index("energy")] = [1, 9]
    out = report.aggregate(observations, fields)
    assert out["output_relative_mse"] == pytest.approx(0.2)


def test_position_attribution(report: ModuleType) -> None:
    a = np.ones((8, 1023), dtype=np.float32)
    b = a.copy()
    b[0, 2] += 1
    b[7, -1] += 3
    bins = report.positions(a, b)
    assert bins[0]["delta_nll"] == 0
    assert sum(x["targets"] for x in bins) == a.size
    assert sum(x["contribution_to_delta_nll"] for x in bins) == pytest.approx(
        4 / a.size
    )
