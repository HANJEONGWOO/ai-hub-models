# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only controls for PGME-KV's independent WikiText windows."""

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
    return importlib.import_module("pgme2a_data")


def test_new_test_manifest_is_independent(data: ModuleType) -> None:
    previous, old = data._previous()
    manifest = json.loads((data.OUT / "manifest.json").read_bytes())
    assert previous["source_sha256"] == manifest["source_sha256"]
    assert previous["tokenizers"] == manifest["tokenizers"]
    assert manifest["previous_experiment_sha256"] == data.prior.ARCHIVE
    assert manifest["previous_windows_excluded"] == len(old) == 96
    assert manifest["overlap_16grams"] == 0
    assert manifest["checked_16gram_count"] >= previous["checked_16gram_count"]
    docs = manifest["documents"]
    assert len(docs) == 32
    assert all(d["split"] == "test" and d["scored_tokens"] == 1023 for d in docs)
    assert len({data.canonical(d["title"]) for d in old + docs}) == 128
    for key in ("tokens_sha256", "document_sha256"):
        assert len({d[key] for d in old + docs}) == 128


def test_pgme_history_requires_token_payloads(
    data: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, old = data._previous()
    monkeypatch.setattr(data.dckv_data, "_check_previous", lambda _: None)
    payloads = {d["file"]: d["tokens_sha256"] for d in old}
    audit = dict(
        excluded_canonical_titles=[data.canonical(d["title"]) for d in old],
        excluded_hashes=[
            d[k] for d in old for k in ("document_sha256", "tokens_sha256")
        ],
        prior_token_files_sha256=payloads,
    )
    data._check_history(audit, old)
    payloads.pop(old[-1]["file"])
    with pytest.raises(ValueError, match="Missing previous window"):
        data._check_history(audit, old)


def test_pgme_reject_shared_context_at_either_end(
    data: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Tokenizer:
        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            assert not add_special_tokens
            return list(range(int(text), int(text) + 2048))

    monkeypatch.setattr(data, "N", 1)
    tokenizers = {m: Tokenizer() for m in data.rq.MODELS}
    corpus = [
        dict(title=f"= doc {n} =", text=str(n), sha256=str(n))
        for n in range(0, 20000, 4000)
    ]
    audit = {"excluded_hashes": ["4000"], "excluded_canonical_titles": ["doc 0"]}
    # Matching the first or last
    # 16 tokens of the scored window is enough to exclude the article.
    grams = {
        np.arange(i, i + 16, dtype="<i4").tobytes()
        for i in (8000 + 256, 12000 + 256 + 1024 - 16)
    }
    docs, windows = data._select(corpus, tokenizers, audit, grams)
    assert [d["title"] for d in docs] == ["= doc 16000 ="]
    assert windows["test_00.bin"] == np.arange(16256, 17280, dtype="<i4").tobytes()


def test_pgme_reject_changed_and_overlapping_windows(
    data: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(data, "N", 2)
    folder = tmp_path / "tokens"
    folder.mkdir()
    docs = []
    path = tmp_path / "manifest.json"
    for i in range(2):
        f = folder / f"test_{i:02d}.bin"
        f.write_bytes(np.arange(1024 * i, 1024 * (i + 1), dtype="<i4").tobytes())
        docs.append(
            dict(
                file=f.name,
                split="test",
                title=str(i),
                canonical_title=str(i),
                tokens=1024,
                scored_tokens=1023,
                document_sha256=str(i),
                tokens_sha256=data.digest(f),
            )
        )
    manifest = dict(model=data.MODEL, role="new_test", documents=docs)
    path.write_text(json.dumps(manifest))
    expected = data.digest(path)
    assert len(data.load(tmp_path, expected)) == 2
    second = folder / "test_01.bin"
    second.write_bytes(np.arange(1008, 2032, dtype="<i4").tobytes())
    with pytest.raises(ValueError, match="Invalid test window"):
        data.load(tmp_path, expected)
    docs[1]["tokens_sha256"] = data.digest(second)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Different PGME-KV"):
        data.load(tmp_path, expected)
    with pytest.raises(ValueError, match="Overlapping"):
        data.load(tmp_path, data.digest(path))
