# SPDX-License-Identifier: BSD-3-Clause
"""Phase 2-B scoring scope, CPU decision lock, and resumable token archives."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def scorer(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("pgme2b_gpu")


def test_pgme2b_scoring_scope(
    scorer: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = [{"file": f"test_{i:02d}.bin"} for i in range(32)]
    jobs = scorer.jobs(docs)
    cells = [
        (code, file)
        for job in jobs
        for code in job["placements"]
        for file in job["documents"]
    ]
    assert len(jobs) == 4
    assert len(cells) == 224
    assert set(cells) == {
        (code, doc["file"]) for code in (3, 12, 18, 24, 96, 130, 160) for doc in docs
    }
    with pytest.raises(ValueError, match="document count"):
        scorer.jobs(docs[1:] + docs[-1:])
    # Code 34 was already scored in Phase 2-A.
    monkeypatch.setattr(scorer.select, "FRESH", (3, 12, 18, 24, 96, 130, 34))
    with pytest.raises(ValueError, match="already scored"):
        scorer.jobs(docs)


def test_pgme2b_refuse_unverified_lock(
    scorer: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(scorer.select, "verify", lambda _: "a" * 64)
    (tmp_path / "selection.json").write_text("{}")
    with pytest.raises(ValueError, match=r"selection\.json"):
        scorer.run(tmp_path, tmp_path)
    assert not (tmp_path / "raw").exists()


def test_pgme2b_resume_and_order(
    scorer: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    docs = [{"file": str(i)} for i in range(32)]
    jobs = scorer.jobs(docs)
    spec = dict(documents=docs, jobs=jobs)
    folder = tmp_path / "raw"
    identity = scorer._freeze_json(folder / "test_protocol.json", spec)
    monkeypatch.setattr(scorer, "protocol", lambda _: spec)
    for i, job in enumerate(jobs):
        assert scorer.pending(folder, spec, identity) == jobs[i:]
        samples = np.broadcast_to(np.arange(7)[:, None, None] + i * 10, (7, 8, 1023))
        scorer.gpu.save(
            folder,
            job["label"],
            {"loss": samples},
            dict(identity=identity, seconds=1, peak_bytes=1, reserved_bytes=1, **job),
        )
    assert scorer.pending(folder, spec, identity) == []
    # Re-entering the measurement path only seals the existing batches.
    scorer.run(tmp_path, tmp_path / "absent-token-dir")
    losses, batches, metadata = scorer.read_raw(tmp_path)
    assert metadata == docs and len(batches) == 4
    for index, code in enumerate((3, 12, 18, 24, 96, 130, 160)):
        assert losses[code].shape == (32, 1023)
        np.testing.assert_array_equal(
            losses[code][:, 0], np.arange(32) // 8 * 10 + index
        )
    (folder / "test_02.json").unlink()
    with pytest.raises(ValueError, match="refusing to rescore"):
        scorer.pending(folder, spec, identity)


def test_pgme2b_archived_masks_and_windows(
    scorer: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Only the CPU selection file is synthetic. The model, masks and document
    # records must match the committed Phase 2-A protocol byte for byte.
    lock = scorer._freeze_json(tmp_path / "selection.json", {"fixture": True})
    monkeypatch.setattr(scorer.select, "verify", lambda _: lock)
    spec = scorer.protocol(tmp_path)
    assert spec["lock"] == lock
    assert len(spec["configurations"]) == 37
    assert len({v["config_hash"] for v in spec["configurations"].values()}) == 37
    assert {v["cache_bytes"] for v in spec["configurations"].values()} == {38_928_384}
    assert len({d["tokens_sha256"] for d in spec["documents"]}) == 32
    assert len({d["document_sha256"] for d in spec["documents"]}) == 32
    for code, row in spec["configurations"].items():
        mask = row["mask"]
        assert sum({"H": 12, "M": 8, "L": 6}[tier] for tier in mask) == 36 * 8, code
