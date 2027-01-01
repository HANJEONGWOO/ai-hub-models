# SPDX-License-Identifier: BSD-3-Clause
"""PGME document pairing, changed-layer bounds and fixed-target split halves."""

from __future__ import annotations

import importlib
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from scipy.stats import spearmanr

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
CODES = [c for c in range(256) if c.bit_count() <= 2]


@pytest.fixture
def diagnostics(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    module = importlib.import_module("pgme_redundancy")
    monkeypatch.setattr(module, "RESAMPLES", 64)
    return module


def test_pgme_redundancy_bootstrap(diagnostics: ModuleType) -> None:
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(2, 3, 12))
    x[-1] = 0.1
    rho = diagnostics._paired_correlations(x, y)
    assert np.isnan(rho[:, 2]).all()
    draws = np.random.default_rng(diagnostics.SEED).integers(
        12, size=(diagnostics.RESAMPLES, 12)
    )
    expected = np.array(
        [
            [np.corrcoef(x[k, ix], y[k, ix])[0, 1] for k in range(2)]
            for ix in np.vstack([np.arange(12), draws])
        ]
    )
    np.testing.assert_allclose(rho[:, :2], expected, atol=1e-12)
    stats = diagnostics._summary(rho)
    assert (stats["count"], stats["valid"]) == (3, 2)
    boot = expected[1:].mean(axis=1)
    assert stats["se"] == pytest.approx(boot.std(ddof=1))
    np.testing.assert_allclose(
        [stats["lo"], stats["hi"]], np.percentile(boot, [2.5, 97.5])
    )


@pytest.mark.parametrize(
    ("mid", "counts"), [("qwen3_1_7b", [0, 147, 21]), ("qwen3_4b", [28, 94, 46])]
)
def test_pgme_redundancy_positions(
    diagnostics: ModuleType, mid: str, counts: list[int]
) -> None:
    rng = np.random.default_rng(2)
    loss = {c: rng.normal(size=64) for c in CODES}
    out: dict[str, list[dict]] = defaultdict(list)
    diagnostics._redundancy(mid, "calibration", loss, out)
    summary = out["redundancy_summary"]
    assert [r["position"] for r in summary] == ["early", "mixed", "late"]
    assert [r["count"] for r in summary] == counts
    if not counts[0]:
        assert summary[0]["mean"] is None
        assert summary[0]["se"] is None
    rows = out["redundancy"]
    assert len({(r["i"], r["j"], r["probe"]) for r in rows}) == 168
    # G7 starts before G1+G2 but extends beyond both candidates.
    row = next(r for r in rows if (r["i"], r["j"], r["probe"]) == (1, 2, 7))
    assert row["position"] == "mixed"
    assert row["pearson"] == pytest.approx(
        np.corrcoef(loss[1] - loss[2], loss[65] - loss[66])[0, 1]
    )
    first = np.mean([r["pearson"] for r in rows if r["probe_rank"] <= 2])
    last = np.mean([r["pearson"] for r in rows if r["probe_rank"] >= 5])
    diff = next(r for r in out["redundancy_depth"] if r["group"] == "first_minus_last")
    assert diff["count"] == 28
    assert diff["mean"] == pytest.approx(first - last)


def test_pgme_split_half_fixed_effects(diagnostics: ModuleType) -> None:
    rng = np.random.default_rng(3)
    # Known main effects and pairwise interactions give an independent check
    # of all background denominators and the probe exclusion for G7 and G8.
    main = rng.normal(size=(8, 64))
    pairs = list(combinations(range(8), 2))
    interaction = rng.normal(size=(28, 64))
    per_group = np.zeros((8, 8, 64))
    cal = {0: rng.normal(size=64)}
    for i in range(8):
        cal[1 << i] = cal[0] + main[i]
    for (i, j), effect in zip(pairs, interaction, strict=True):
        cal[(1 << i) | (1 << j)] = cal[0] + main[i] + main[j] + effect
        per_group[i, j] = per_group[j, i] = effect
    early = main.copy()
    for i in range(8):
        probes = [p for p in (7, 6, 5) if p != i][:2]
        early[i] += per_group[i, probes].sum(axis=0) / 3
    expected = dict(
        single=main,
        marginal=main + per_group.sum(axis=1) / 8,
        interaction=interaction,
        early=early,
    )
    orders = np.array([rng.permutation(64) for _ in range(100)])
    test = {c: np.zeros(32) for c in CODES}
    out: dict[str, list[dict]] = defaultdict(list)
    diagnostics.analyze("qwen3_4b", cal, test, orders, out)
    assert len(out["reproducibility"]) == 400
    assert len(out["reproducibility_summary"]) == 8
    assert all(
        r["valid"] == 0 for r in out["redundancy_summary"] if r["split"] == "test"
    )
    for row in out["reproducibility"]:
        if row["seed"] not in (0, 49, 99):
            continue
        order = orders[row["seed"]]
        effects = expected[row["method"]]
        assert row["targets"] == len(effects)
        a = effects[:, order[:32]].mean(axis=1)
        b = effects[:, order[32:]].mean(axis=1)
        assert row["pearson"] == pytest.approx(np.corrcoef(a, b)[0, 1])
        assert row["spearman"] == pytest.approx(spearmanr(a, b).statistic)
    with pytest.raises(ValueError, match="permutations"):
        diagnostics.analyze("qwen3_4b", cal, test, orders * 0, out)
