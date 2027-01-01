# SPDX-License-Identifier: BSD-3-Clause
"""Keep split identities, masks and exact token accounting on replay."""

import importlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def report(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    folder = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
    monkeypatch.syspath_prepend(str(folder))
    return importlib.import_module("pgme2b_report")


def test_phase2b_join_requires_disjoint_codes_and_identical_inputs(
    report: ModuleType,
) -> None:
    saved = {c: np.full((32, 1023), c + 0.5) for c in report.select.EXISTING}
    extra = {c: np.full((32, 1023), c + 0.5) for c in report.select.FRESH}
    docs = list(range(32))
    observed = report.combine(saved, extra, docs, docs)
    assert len(observed) == 14
    assert set(observed) == set(saved) | set(extra)
    assert all(np.all(samples == c + 0.5) for c, samples in observed.items())
    with pytest.raises(ValueError, match="Mismatched"):
        report.combine(saved, extra, docs, docs[::-1])
    with pytest.raises(ValueError, match="Mismatched"):
        report.combine(saved, extra | {34: saved[34]}, docs, docs)
    with pytest.raises(ValueError, match="Invalid Test"):
        report.combine(saved, extra | {3: extra[3][:, :-1]}, docs, docs)


def test_phase2b_protect_previous_archives(report: ModuleType, tmp_path: Path) -> None:
    for root in (
        report.prior.SOURCE,
        report.prior.OUT,
        report.select.PREVIOUS,
        tmp_path / "raw",
    ):
        with pytest.raises(ValueError, match="previous results"):
            report.run(tmp_path, root / "new-report")


def test_phase2b_replay_reviewed_observations(
    report: ModuleType, tmp_path: Path
) -> None:
    """The 14-mask archive must cover every original primary decision."""
    out = report.select.OUT
    report.run(out, tmp_path)
    docs = report._rows(tmp_path / "document_nll.csv")
    assert len({(r["code"], r["tokens_sha256"]) for r in docs}) == 448
    assert sum(r["source"] == "phase2b" for r in docs) == 224
    compared = report._rows(tmp_path / "paired.csv")
    checks = [r for r in compared if r["reference"] == "gate" and r["method"] == "lcb"]
    assert len(checks) == 6
    for row in checks:
        assert row["equal_cost"] == "True"
        assert (row["joint_delta_nll_lo"] == "") == (row["split"] == "new")
        if row["n"] == "64":
            assert float(row["delta_nll"]) == 0
    actual = report._rows(tmp_path / "summary.csv")
    assert len(actual) == 39 and sum(r["split"] == "new" for r in actual) == 12
    for row in report._rows(tmp_path / "test_coverage.csv"):
        assert row["seeds"] == row["covered"] and not row["missing_codes"]
