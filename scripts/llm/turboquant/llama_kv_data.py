# SPDX-License-Identifier: BSD-3-Clause
"""Replay Qwen calibration article starts with the verified Llama tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from cross_model_plans import _freeze_json
from huggingface_hub import hf_hub_download
from niah_data import digest, document_rows
from refinement_data import ARCHIVE, LENGTH, publish
from tokenizers import Encoding, Tokenizer
from transformers import AutoTokenizer

REPORT = Path(__file__).resolve().parent / "experiments" / "llama_kv_attention_gpu"
SOURCE = "relative_kv_20261124"
SOURCE_SHA = "db726e9ff1b32bc182e48dfc1e3c6cd6d92cb0f4edc833e768d794cff3b90810"
MODELS = {
    "llama_v3_2_3b_instruct": (
        "meta-llama/Llama-3.2-3B-Instruct",
        "0cb88a4f764b7a12671c53f0838cd831a0843b95",
    ),
    "llama_v3_1_8b_instruct": (
        "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "0e9e39f249a16976918f6564b8830bc894c89659",
    ),
}
# Meta's file trees at the two commits both identify exactly this Git blob.
TOKENIZER_OID = "5cc5f00a5b203e90a27a3bd60d1ec393b07971e8"


def source_documents(archive: Path) -> tuple[dict, list[str]]:
    prior = archive / SOURCE
    path = prior / "data_manifest.json"
    if digest(path) != SOURCE_SHA:
        raise ValueError("Previous calibration manifest changed")
    raw = json.loads(path.read_bytes())
    qwen = raw["tokenizers"]["qwen3_1_7b"]
    qwen_path = Path(qwen["checkpoint"])
    for name, expected in qwen["files_sha256"].items():
        if digest(qwen_path / name) != expected:
            raise ValueError(f"Qwen tokenizer changed: {name}")
    tokenizer = AutoTokenizer.from_pretrained(
        qwen_path, local_files_only=True, use_fast=True
    )
    parquet = raw["parquet"]["train"]
    source_file = Path(parquet["path"])
    if digest(source_file) != parquet["sha256"]:
        raise ValueError("WikiText-2 train corpus changed")
    by_hash = {
        x["sha256"]: x
        for x in document_rows(
            pd.read_parquet(source_file, columns=["text"])["text"].tolist()
        )
    }
    docs, texts = [], []
    for row in raw["windows"]["calibration"]:
        article = by_hash[row["document_sha256"]]
        text = article["text"]
        if row["official_split"] != "train" or row["title"] != article["title"]:
            raise ValueError("Previous calibration article changed")
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        start = row["offset"]
        ids = enc["input_ids"]
        payload = np.asarray(ids[start : start + LENGTH], dtype="<i4").tobytes()
        if (
            len(ids) != row["document_tokens"]
            or len(payload) != 4 * LENGTH
            or hashlib.sha256(payload).hexdigest() != row["tokens_sha256"]
            or payload != (prior / "assets" / row["file"]).read_bytes()
        ):
            raise ValueError(f"Qwen source window changed: {row['file']}")
        char_start = enc["offset_mapping"][start][0]
        # Byte-level BPE can split a Unicode scalar. Verify this exact boundary
        # against the complete Qwen byte-token prefix, not only the offset map.
        prefix = tokenizer.decode(
            ids[:start], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if prefix != text[:char_start]:
            raise ValueError(f"Inexact original Qwen character boundary: {row['file']}")
        docs.append(
            {
                "file": row["file"],
                "title": row["title"],
                "document_sha256": row["document_sha256"],
                "official_split": row["official_split"],
                "source_char_start": char_start,
                "source_utf8_byte_start": len(prefix.encode("utf-8")),
                "qwen_token_offset": start,
                "qwen_tokens_sha256": row["tokens_sha256"],
            }
        )
        texts.append(text)
    if len(docs) != 8 or len({d["document_sha256"] for d in docs}) != 8:
        raise ValueError("Expected eight distinct calibration articles")
    return {
        "dataset": raw["dataset"],
        "revision": raw["revision"],
        "parquet_sha256": parquet["sha256"],
        "source_study": SOURCE,
        "source_manifest_sha256": SOURCE_SHA,
        "qwen_tokenizer_files_sha256": qwen["files_sha256"],
        "windows": {"calibration": docs},
    }, texts


def select_window(
    backend: Tokenizer, text: str, original: int, policy: str
) -> tuple[int, Encoding, int]:
    """Return a full window, retaining the requested start whenever possible."""
    initial = backend.encode(text[original:], add_special_tokens=False)
    available = len(initial.ids)
    if available >= LENGTH:
        return original, initial, available
    if policy == "shift-start":
        # Retokenize each suffix. The first token can change at a new text
        # boundary, so subtracting the token deficit is not sufficient.
        full = backend.encode(text, add_special_tokens=False)
        boundaries = sorted(
            {start for start, _ in full.offsets if start < original}, reverse=True
        )
        for start in boundaries:
            trial = backend.encode(text[start:], add_special_tokens=False)
            if len(trial.ids) >= LENGTH:
                return start, trial, available
    raise ValueError(
        f"Only {available} Llama tokens remain at character {original} and no full window is available under policy {policy}"
    )


def prepare_model(
    root: Path,
    report: Path,
    source: dict,
    texts: list[str],
    model: str,
    tokenizer_path: Path | None = None,
    short_window: str = "error",
) -> dict:
    repo, rev = MODELS[model]
    checkpoint_file = root / model / "checkpoint" / "tokenizer.json"
    if tokenizer_path is None and checkpoint_file.is_file():
        tokenizer_path = checkpoint_file
    if tokenizer_path is None:
        tokenizer_path = Path(
            hf_hub_download(
                repo,
                "tokenizer.json",
                revision=rev,
                local_dir=root / model / "tokenizer_assets",
            )
        )
    binary = tokenizer_path.read_bytes()
    oid = hashlib.sha1(f"blob {len(binary)}\0".encode() + binary).hexdigest()
    if oid != TOKENIZER_OID:
        raise ValueError(f"Tokenizer differs from Meta checkpoint {repo}@{rev}")
    backend = Tokenizer.from_file(str(tokenizer_path))
    windows, files = [], {}
    for row, text in zip(source["windows"]["calibration"], texts, strict=True):
        original = row["source_char_start"]
        try:
            start, enc, available = select_window(backend, text, original, short_window)
        except ValueError as error:
            raise ValueError(f"{row['title']}: {error}") from error
        tokens = enc.ids[:LENGTH]
        end = start + enc.offsets[LENGTH - 1][1]
        if enc.offsets[0][0] != 0:
            raise ValueError(f"Offset mismatch at start of {row['title']}")
        payload = np.asarray(tokens, dtype="<i4").tobytes()
        files[row["file"]] = payload
        windows.append(
            {
                **row,
                "qwen_source_char_start": original,
                "qwen_source_utf8_byte_start": row["source_utf8_byte_start"],
                "tokens_available_at_qwen_start": available,
                "source_char_start": start,
                "source_utf8_byte_start": len(text[:start].encode("utf-8")),
                "source_char_end": end,
                "source_utf8_byte_end": len(text[:end].encode("utf-8")),
                "tokens": len(tokens),
                "tokens_sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    manifest = {
        **{k: v for k, v in source.items() if k != "windows"},
        "model_id": model,
        "tokenizer": {
            "repository": repo,
            "revision": rev,
            "tokenizer_json_git_blob": oid,
            "tokenizer_json_sha256": hashlib.sha256(binary).hexdigest(),
            "library_version": version("tokenizers"),
        },
        "tokenization": "Encode the recorded article suffix as plain text with no added special tokens or chat template; take first 1024 real Llama token IDs.",
        "short_window_policy": short_window,
        "token_format": "little-endian signed int32",
        "windows": {"calibration": windows},
    }
    for name, payload in files.items():
        publish(root / model / "assets" / name, payload)
    for out in (root, report):
        _freeze_json(out / model / "data_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        help="Path to the exact tokenizer.json verified against Meta's Git blob",
    )
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument(
        "--short-window",
        choices=("error", "shift-start"),
        default="error",
        help="For a short source suffix, use the closest earlier full-article tokenizer boundary that supplies 1024 real tokens.",
    )
    args = parser.parse_args()
    manifest, articles = source_documents(args.archive)
    for out in (args.root, args.report_dir):
        _freeze_json(out / "calibration_source.json", manifest)
    print(
        "Original source offsets and Qwen token windows authenticated for eight articles.",
        flush=True,
    )
    if not args.source_only:
        for m in args.model or MODELS:
            result = prepare_model(
                args.root,
                args.report_dir,
                manifest,
                articles,
                m,
                args.tokenizer,
                args.short_window,
            )
            print(m, len(result["windows"]["calibration"]), "windows", flush=True)
