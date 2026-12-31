# SPDX-License-Identifier: BSD-3-Clause
"""Check disjoint DCKV article selection and authentication without model files."""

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
    return importlib.import_module("dckv_data")


def test_history_includes_rq_and_boks(data: ModuleType) -> None:
    docs = [
        doc
        for source in (data.boks.PREVIOUS, data.PREVIOUS)
        for doc in json.loads(source.read_bytes())["documents"]
    ]
    audit = dict(
        excluded_canonical_titles=[d["canonical_title"] for d in docs],
        excluded_hashes=[
            d[k] for d in docs for k in ("document_sha256", "tokens_sha256")
        ],
        prior_token_files_sha256={
            str(i): d["tokens_sha256"] for i, d in enumerate(docs)
        },
    )
    assert len(data._check_previous(audit)["documents"]) == 32
    for key in ("excluded_canonical_titles", "excluded_hashes"):
        for seq in (audit[key][1:], audit[key][:-1]):
            with pytest.raises(ValueError, match="missing"):
                data._check_previous({**audit, key: seq})
    audit["prior_token_files_sha256"].pop("63")
    with pytest.raises(ValueError, match="BOKS"):
        data._check_previous(audit)


def test_exclude_prior_article_suffixes(data: ModuleType) -> None:
    class Tokenizer:
        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            assert not add_special_tokens
            return list(range(int(text), int(text) + 1026))

    rows = [
        dict(title="= Seen =", sha256="other", text="0"),
        dict(title="new title", sha256="seen", text="2000"),
        dict(title="new", sha256="unknown", text="4000"),
    ]
    inventory = dict(excluded_canonical_titles=["seen"], excluded_hashes=["seen"])
    grams: set[bytes] = set()
    assert data._exclude_articles(rows, Tokenizer(), inventory, grams) == 2
    assert np.arange(1010, 1026, dtype="<i4").tobytes() in grams
    assert np.arange(3010, 3026, dtype="<i4").tobytes() in grams
    assert np.arange(4000, 4016, dtype="<i4").tobytes() not in grams


def test_reject_prior_manifest(data: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="DCKV manifest"):
        data.restore(tmp_path, data.PREVIOUS)
    assert not list(tmp_path.iterdir())


def test_check_window_and_inventory(
    data: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = np.arange(1024, dtype="<i4")
    name = "heldout_00.bin"
    payload = tmp_path / "heldout" / name
    payload.parent.mkdir()
    payload.write_bytes(ids.tobytes())
    inventory = tmp_path / "inventory.json"
    inventory.write_text("{}")
    manifest = tmp_path / "manifest.json"
    doc = dict(file=name, tokens_sha256=data.digest(payload))
    manifest.write_text(
        json.dumps(dict(documents=[doc], inventory_sha256=data.digest(inventory)))
    )
    monkeypatch.setattr(data, "MANIFEST_SHA256", data.digest(manifest))
    windows, records = data.load(tmp_path)
    assert records == [doc]
    np.testing.assert_array_equal(windows[name], ids)
    inventory.write_text("changed")
    with pytest.raises(ValueError, match="Inventory"):
        data.load(tmp_path)
    inventory.unlink()
    assert data.load(tmp_path)[1] == [doc]
    payload.write_bytes(ids[::-1].tobytes())
    with pytest.raises(ValueError, match="Damaged"):
        data.load(tmp_path)
