# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the Phase 2-A lock and replay with synthetic losses, never a model."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def scorer(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("pgme2a_gpu")


def test_pgme2a_batches(scorer: ModuleType) -> None:
    for split, count, keys in (
        ("calibration", 64, scorer.FRESH),
        ("test", 32, scorer.TEST),
    ):
        jobs = scorer.jobs(split, [{"file": str(j)} for j in range(count)])
        cells = [
            (key, d)
            for job in jobs
            for d in job["documents"]
            for key in job["placements"]
        ]
        assert set(cells) == {(name, str(i)) for name in keys for i in range(count)}
        assert len(cells) == (768 if split == "calibration" else 224)
    with pytest.raises(ValueError, match="document count"):
        scorer.jobs("test", [{"file": "duplicate"}] * 32)


def test_pgme2a_resume_integrity(scorer: ModuleType, tmp_path: Path) -> None:
    job = scorer.jobs("test", [{"file": str(i)} for i in range(32)])[0]
    fake = np.ones((7, 8, 1023))
    scorer.save(
        tmp_path,
        job["label"],
        {"loss": fake},
        dict(identity="a", seconds=1, peak_bytes=1, reserved_bytes=1, **job),
    )
    actual, _ = scorer.validate(tmp_path, job, "a")
    np.testing.assert_array_equal(actual, fake)
    with pytest.raises(ValueError, match="identity"):
        scorer.validate(tmp_path, job, "b")
    with pytest.raises(ValueError, match="Invalid GPU batch"):
        scorer.validate(tmp_path, dict(job, placements=job["placements"][::-1]), "a")
    (tmp_path / "test_00.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="test_00"):
        scorer.validate(tmp_path, job, "a")


def test_pgme2a_lock_and_replay(
    scorer: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    select = importlib.import_module("pgme2a_select")
    panel = importlib.import_module("pgme2a_design")
    orders = np.stack([np.random.default_rng(s).permutation(64) for s in range(100)])
    data = {
        name: np.ones(64)
        for name in panel.masks("HHMMHHHMHMHHMLLLLLLLLLLLLMLLLLHLLLLH")
    }
    monkeypatch.setattr(select, "calibration", lambda root: (data, orders))
    for name in ("raw/calibration_complete.json", "data/manifest.json"):
        path = tmp_path / name
        path.parent.mkdir()
        path.write_text("{}")
    original = select.freeze_test(tmp_path)
    assert select.freeze_test(tmp_path) == original
    assert json.loads((tmp_path / "selection.json").read_text())["base"] == panel.BASE
    data["A+G6"] -= 0.1
    with pytest.raises(ValueError, match="Existing results differ"):
        select.freeze_test(tmp_path)
    assert scorer.digest(tmp_path / "selection.json") == original
