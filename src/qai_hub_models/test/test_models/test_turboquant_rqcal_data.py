# SPDX-License-Identifier: BSD-3-Clause
"""Check the counterfactual new-test split without downloading model weights."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def rq(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    module = importlib.import_module("rqcal_data")
    monkeypatch.setattr(module, "COUNT", 2)
    return module


class Tokenizer:
    def __init__(self, shift: int = 0) -> None:
        self.shift = shift

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        start = int(text) * 2000 + self.shift
        return list(range(start, start + 1300))


def articles() -> list[dict]:
    return [
        dict(
            title=f"= Title {i} =",
            text=str(i),
            sha256=hashlib.sha256(str(i).encode()).hexdigest(),
        )
        for i in range(6)
    ]


def test_heldout_excludes_all_prior_identities(rq: ModuleType) -> None:
    # Each excluded article exercises an independent disjointness criterion.
    docs = articles()
    identical_window = np.arange(4256, 4256 + 1024, dtype="<i4")
    audit = {
        "excluded_canonical_titles": ["title 0"],
        "excluded_hashes": [
            docs[1]["sha256"],
            hashlib.sha256(identical_window.tobytes()).hexdigest(),
        ],
    }
    # The overlap precedes the actual window. Exclude the whole article.
    prefix = np.arange(6000, 6016, dtype="<i4").tobytes()
    tokenizers = dict.fromkeys(rq.MODELS, Tokenizer())
    selected, blobs = rq._select(docs, tokenizers, audit, {prefix})
    assert {d["title"] for d in selected} == {"= Title 4 =", "= Title 5 ="}
    assert [d["offset"] for d in selected] == [256] * 2
    assert all(len(v) == 4096 for v in blobs.values())
    assert (selected, blobs) == rq._select(docs[::-1], tokenizers, audit, {prefix})
    with pytest.raises(ValueError, match="Only 1 unused"):
        rq._select(docs[:-1], tokenizers, audit, {prefix})


def test_heldout_rejects_tokenizer_difference(rq: ModuleType) -> None:
    tokenizers = {rq.MODELS[0]: Tokenizer(), rq.MODELS[1]: Tokenizer(1)}
    with pytest.raises(ValueError, match="Tokenizer disagreement"):
        rq._select(
            articles(),
            tokenizers,
            {"excluded_canonical_titles": [], "excluded_hashes": []},
            set(),
        )


def test_load_verifies_frozen_windows(
    rq: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = {"excluded_canonical_titles": [], "excluded_hashes": []}
    tokenizers = dict.fromkeys(rq.MODELS, Tokenizer())
    docs, blobs = rq._select(articles(), tokenizers, audit, set())
    (tmp_path / "heldout").mkdir()
    for name, data in blobs.items():
        (tmp_path / "heldout" / name).write_bytes(data)
    inventory = tmp_path / "inventory.json"
    inventory.write_text(json.dumps(audit))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "models": list(rq.MODELS),
                "documents": docs,
                "context": 1024,
                "inventory_sha256": rq.digest(inventory),
            }
        )
    )
    monkeypatch.setattr(rq, "MANIFEST_SHA256", rq.digest(manifest))
    windows, stored_docs = rq.load(tmp_path)
    assert docs == stored_docs
    assert {n: arr.tobytes() for n, arr in windows.items()} == blobs
    inventory.write_text("{}")
    with pytest.raises(ValueError, match="Inventory hash mismatch"):
        rq.load(tmp_path)
    # A manifest-only restore relies on the pinned digest and token hashes.
    inventory.unlink()
    assert rq.load(tmp_path)[1] == docs
    (tmp_path / "heldout" / docs[0]["file"]).write_bytes(bytes(4096))
    with pytest.raises(ValueError, match="Invalid payload"):
        rq.load(tmp_path)
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="pinned"):
        rq.load(tmp_path)
