# SPDX-License-Identifier: BSD-3-Clause
"""Four-path gain signs, token aggregation and paired document inference."""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def stats(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("cfkv_stats")


@pytest.fixture
def data(stats: ModuleType) -> dict[str, np.ndarray]:
    # Both positive, both negative, +/-, -/+, zero/+ and zero/zero.
    x = np.array([[1, -1, 3], [-4, 0, 0]], dtype=np.float32)
    y = np.array([[2, -2, -1], [1, 3, 0]], dtype=np.float32)
    d = {"L00": np.full_like(x, 4), "L10": np.full_like(y, 3)}
    d.update(L01=d["L00"] - x, L11=d["L10"] - y)
    d["position"] = np.tile(np.arange(3), (2, 1))
    d["head_variance"] = np.ones_like(x)
    for name in stats.HEAD_FEATURES:
        feature = np.stack((np.minimum(x, y), -y), -1)
        d[name] = feature
        d[name + "_mean"] = feature.mean(-1)
        d[name + "_std"] = feature.std(-1)
        d[name + "_max"] = feature.max(-1)
    return d


def test_two_orders_and_robust_gains(stats: ModuleType, data: dict) -> None:
    g = stats.derive(data)
    total = data["L00"] - data["L11"]
    np.testing.assert_array_equal(g["G0"] + g["H1"], total)
    np.testing.assert_array_equal(g["G1"] + g["H0"], total)
    np.testing.assert_array_equal(g["H0"], np.ones_like(total))
    np.testing.assert_array_equal(g["R1"], [[1, -2, -1], [-4, 0, 0]])
    np.testing.assert_array_equal(g["R0"], (g["G0"] + g["G1"]) / 2)
    np.testing.assert_array_equal(g["R05"], (g["R0"] + g["R1"]) / 2)


def test_statistics(stats: ModuleType, data: dict) -> None:
    out: dict = {}
    stats.analyze("q", "test", ["a", "b"], data, out)
    (row,) = out["summary"]
    assert row["both_positive"] == row["both_negative"] == 1
    assert row["tied"] == row["reversal"] == 2
    assert row["reversal_pct"] == pytest.approx(100 / 3)
    assert row["direct"] + row["history"] == pytest.approx(row["total"])
    assert row["interaction"] == pytest.approx(row["H1"] - row["H0"])
    assert row["U"] == pytest.approx(1 / 6)
    assert row["potential_pct"] == pytest.approx(100 * (1 - math.exp(-1 / 6)))
    assert row["targets"] == 6
    assert row["L01_ppl"] == pytest.approx(math.exp(25 / 6))
    assert [d["file"] for d in out["documents"]] == ["a", "b"]
    assert [d["lambda"] for d in out["potential"]] == [0, 0.5, 1]
    assert out["potential"][-1]["U"] == row["U"]
    assert all(
        d["model"] == "q" and d["split"] == "test"
        for rows in out.values()
        for d in rows
    )

    # Sampling both documents in pairs keeps their constant contrast exact.
    ci = {r["metric"]: r for r in out["paired"]}
    assert ci["H0"]["lower95"] == ci["H0"]["upper95"] == 1
    assert ci["U_lambda1"]["lower95"] == 0
    assert ci["U_lambda1"]["upper95"] == pytest.approx(1 / 3)
    assert ci["potential_pct_lambda1"]["upper95"] == pytest.approx(
        100 * (1 - math.exp(-1 / 3))
    )

    cols = {(r["feature"], r["head"]): r for r in out["correlations"]}
    assert len(cols) == 2 + 5 * (2 + 3)
    for method in ("pearson", "spearman"):
        assert cols["score_error", 0][method] == pytest.approx(1)
        assert cols["head_variance", None][method] is None
    # Position has 3 tied ranks, R1 has a pair of ties.
    expected = np.corrcoef([1.5, 3.5, 5.5] * 2, [6, 2, 3, 1, 4.5, 4.5])[0, 1]
    assert cols["position", None]["spearman"] == pytest.approx(expected)


def test_catch_misaligned_records(stats: ModuleType, data: dict) -> None:
    with pytest.raises(ValueError, match="unique"):
        stats.analyze("q", "test", ["a", "a"], data, {})
    with pytest.raises(ValueError, match="Stored G0"):
        stats.analyze("q", "test", ["a", "b"], dict(data, G0=data["L00"]), {})
    with pytest.raises(ValueError, match="aligned"):
        stats.derive(dict(data, L11=data["L11"][:1]))
    data["L01"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        stats.derive(data)
