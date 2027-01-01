# SPDX-License-Identifier: BSD-3-Clause
"""PGME Phase 2-B policy invariants and the archived CPU preflight."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def search(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("pgme2b_search")


def panel() -> dict[int, np.ndarray]:
    return {c: np.ones(64, dtype=float) for c in range(256) if c.bit_count() <= 2}


def test_paired_se_and_lcb_candidates(search: ModuleType) -> None:
    x = panel()
    docs = np.arange(4)
    base: np.ndarray = np.arange(4, dtype=float) + 3
    for v in x.values():
        v[:4] = base
    for c in (1, 2, 4):
        x[c][:4] -= 0.125
    x[32][:4] += np.array([-1.0, 1.0, 1.0, -1.0])
    mu, sd, se = search.stats(x, docs)
    assert mu[5] == 0 and sd[5] == pytest.approx(np.sqrt(4 / 3))
    assert se[5] == pytest.approx(1 / np.sqrt(3))
    assert not np.any(sd[:3])
    gate = search.decide(x, docs, "gate")
    lcb = search.decide(x, docs, "lcb")
    assert gate.candidates == (1, 2, 4) and lcb.candidates == (32, 1, 2)
    assert gate.probes == lcb.probes == (128, 64)
    # All pair and probe means match. G6's high variance can get it into
    # the pool but cannot give it an advantage in the final score.
    assert gate.code == lcb.code == 3
    assert len(gate.reads) == len(lcb.reads) == 15
    assert lcb.scores[0] == 0 and lcb.scores[1] == pytest.approx(-0.125 / 3)


@pytest.mark.parametrize("count", [0, 1, 2])
def test_gate_keeps_mean_cardinality(search: ModuleType, count: int) -> None:
    x = panel()
    for c in (1, 2, 4):
        x[c][::2] -= 0.5
        x[c][1::2] += 0.5
    for c in (1, 2)[:count]:
        x[c] -= 0.125
    for m in ("gate", "lcb"):
        d = search.decide(x, np.arange(32), m)
        assert d.code == (1 << count) - 1 and len(d.reads) == 15
        assert d.probes and d.code & sum(d.probes) == 0
        assert not any(c.bit_count() == 2 and not c & sum(d.probes) for c in d.reads)
    assert len(search.decide(x, np.arange(32), "early").reads) == 9


def test_fallback_and_no_unpaid_pair_reads(search: ModuleType) -> None:
    # Omit all pairs. A fallback path must need only the nine single observations.
    x = {c: v for c, v in panel().items() if c.bit_count() < 2}
    x[1] -= 0.125
    x[4] -= 0.25
    for m in ("gate", "lcb", *search.SENSITIVITY):
        d = search.decide(x, np.arange(64), m)
        assert d.code == 5 and d.candidates == (4, 1) and not d.probes
        assert set(d.reads) == set(x)
    x[2] -= 0.125
    for p in (64, 128):
        for i in (1, 2, 4):
            x[p | i] = np.ones(64)
    x[64 | 2] -= 0.75
    x[128 | 4] -= 0.75
    d = search.decide(x, np.arange(64), "lcb")
    assert d.code == 6 and d.code not in x and set(d.reads) == set(x)
    with pytest.raises(ValueError, match="Repeated document"):
        search.decide(x, np.array([0, 0]), "lcb")


def test_resampled_choices_vs_materialized_documents(search: ModuleType) -> None:
    rng = np.random.default_rng(456)
    x = {c: rng.normal(3, 0.3, 64) for c in panel()}
    draws = rng.integers(0, 64, (30, 32))
    result = search.bootstrap(x, draws)
    for i, draw in enumerate(draws):
        copied = {c: v[draw] for c, v in x.items()}
        for m in search.METHODS:
            assert result[m][i] == search.decide(copied, np.arange(32), m).code


def test_phase2b_real_preflight(search: ModuleType, tmp_path: Path) -> None:
    sel = importlib.import_module("pgme2b_select")
    with pytest.raises(ValueError, match="before any GPU"):
        sel.verify(tmp_path)
    sha = sel.prepare(tmp_path)
    assert sha == sel.verify(tmp_path)
    assert sel.read(tmp_path / "selection.json")["new_codes"] == [
        3,
        12,
        18,
        24,
        96,
        130,
        160,
    ]
    assert (tmp_path / "reproduction.csv").read_text().count(",True\n") == 9
    (tmp_path / "decisions.csv").write_text("changed")
    with pytest.raises(ValueError, match="decisions"):
        sel.verify(tmp_path)
