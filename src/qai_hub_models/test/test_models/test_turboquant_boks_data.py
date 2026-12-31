# SPDX-License-Identifier: BSD-3-Clause
"""Protect BOKS held-out data identity without requiring the local training assets."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def data(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("boks_data")


def test_audit_excludes_every_previous_rq_window(data: ModuleType) -> None:
    docs = json.loads(data.PREVIOUS.read_bytes())["documents"]
    audit = {
        "excluded_canonical_titles": [d["canonical_title"] for d in docs],
        "excluded_hashes": [
            d[k] for d in docs for k in ("document_sha256", "tokens_sha256")
        ],
    }
    assert len(data._check_previous(audit)["documents"]) == 32
    for column in audit:
        with pytest.raises(ValueError, match="missing"):
            data._check_previous({**audit, column: audit[column][1:]})


def test_boks_split_cannot_change(
    data: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "heldout_00.bin"
    payload = tmp_path / "heldout" / name
    payload.parent.mkdir()
    ids = np.arange(1024, dtype="<i4")
    payload.write_bytes(ids.tobytes())
    doc = dict(file=name, tokens_sha256=data.digest(payload))
    inventory = tmp_path / "inventory.json"
    inventory.write_text("{}")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(dict(documents=[doc], inventory_sha256=data.digest(inventory)))
    )
    monkeypatch.setattr(data, "MANIFEST_SHA256", data.digest(manifest))
    windows, docs = data.load(tmp_path)
    assert docs == [doc] and list(windows) == [name]
    np.testing.assert_array_equal(windows[name], ids)
    inventory.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="Inventory"):
        data.load(tmp_path)
    inventory.unlink()
    assert data.load(tmp_path)[1] == [doc]
    payload.write_bytes(ids[::-1].tobytes())
    with pytest.raises(ValueError, match="Damaged"):
        data.load(tmp_path)
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        data.load(tmp_path)


def test_restore_rejects_foreign_manifest(data: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="BOKS manifest"):
        data.restore(tmp_path, data.PREVIOUS)
    assert not list(tmp_path.iterdir())
