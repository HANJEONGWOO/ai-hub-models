# SPDX-License-Identifier: BSD-3-Clause
"""Freeze one CL1024 validation and held-out test set shared by both Llamas."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from cross_model_plans import _freeze_json
from llama_kv_data import MODELS, select_window
from llama_kv_data import REPORT as CALIBRATION
from niah_data import digest, document_rows, text_digest
from refinement_data import (
    ARCHIVE,
    LENGTH,
    archive_inventory,
    canonical,
    publish,
    spans,
)
from tokenizers import Tokenizer

REPORT = CALIBRATION.parent / "llama_radius_gpu"
PRIOR = ARCHIVE / "radius_kv_20261208"
SOURCE_SHA = "2663448e392d747f429c4d217b1a40bcfb43ec646817731b4b10ad9d82656c2f"
LLAMA = ARCHIVE / "llama_kv_attention_20261208"
SALT = "Llama-3B-8B/radius/test/20261222/"


def verified(path: Path, sha: str) -> Path:
    if digest(path) != sha:
        raise ValueError(f"Changed input: {path}")
    return path


def prepare(root: Path) -> None:
    source = verified(PRIOR / "data_manifest.json", SOURCE_SHA)
    prior = json.loads(source.read_bytes())
    q = prior["tokenizers"]["qwen3_1_7b"]
    qpath = verified(
        Path(q["checkpoint"]) / "tokenizer.json", q["files_sha256"]["tokenizer.json"]
    )
    qwen = Tokenizer.from_file(str(qpath))
    manifests = [
        verified(Path(p), s) for p, s in prior["prior_manifest_sha256"].items()
    ]
    manifests.append(source)
    previous = {
        verified(PRIOR / "assets" / d["file"], d["tokens_sha256"])
        for rows in prior["windows"].values()
        for d in rows
    }
    tokenizers, identities, calibration, blocked = [], {}, set(), set()
    for model in MODELS:
        folder = LLAMA / model
        path = verified(
            folder / "data_manifest.json",
            digest(CALIBRATION / model / "data_manifest.json"),
        )
        manifests.append(path)
        meta = json.loads(path.read_bytes())
        identities[model] = meta["tokenizer"]
        tok = verified(
            folder / "meta/tokenizer.json", meta["tokenizer"]["tokenizer_json_sha256"]
        )
        tokenizers.append(Tokenizer.from_file(str(tok)))
        for d in meta["windows"]["calibration"]:
            calibration.add(d["document_sha256"])
            payload = verified(folder / "assets" / d["file"], d["tokens_sha256"])
            blocked.update(spans(np.fromfile(payload, dtype="<i4")))
    inventory, titles, hashes, forbidden = archive_inventory(
        ARCHIVE, manifests, previous
    )
    train = prior["parquet"]["train"]
    parquet = verified(Path(train["path"]), train["sha256"])
    articles = document_rows(
        pd.read_parquet(parquet, columns=["text"])["text"].tolist()
    )
    by_hash = {a["sha256"]: a for a in articles}
    llama, other = tokenizers
    windows: dict[str, list[dict]] = {"validation": [], "test": []}
    files: dict[str, bytes] = {}

    def add(split: str, article: dict, original: int, **extra: object) -> None:
        text = article["text"]
        start, encoded, available = select_window(llama, text, original, "shift-start")
        ids = encoded.ids[:LENGTH]
        if (
            encoded.offsets[0][0] != 0
            or len(ids) != LENGTH
            or other.encode(text[start:], add_special_tokens=False).ids[:LENGTH] != ids
        ):
            raise ValueError(f"Llama tokenizer mismatch: {article['title']}")
        tokens = np.asarray(ids, dtype="<i4")
        grams = set(spans(tokens))
        if not grams.isdisjoint(blocked):
            raise ValueError(f"16-token overlap: {article['title']}")
        blocked.update(grams)
        end = start + encoded.offsets[LENGTH - 1][1]
        name = f"{split}_{len(windows[split]):02d}.bin"
        files[name] = tokens.tobytes()
        windows[split].append(
            dict(
                title=article["title"],
                document_sha256=article["sha256"],
                official_split="train",
                source_char_start=start,
                source_char_end=end,
                source_utf8_byte_start=len(text[:start].encode()),
                source_utf8_byte_end=len(text[:end].encode()),
                requested_char_start=original,
                requested_utf8_byte_start=len(text[:original].encode()),
                tokens_available_at_requested_start=available,
                file=name,
                tokens=LENGTH,
                scored_tokens=LENGTH - 1,
                tokens_sha256=hashlib.sha256(files[name]).hexdigest(),
                **extra,
            )
        )

    for doc in prior["windows"]["validation"]:
        article = by_hash[doc["document_sha256"]]
        encoded = qwen.encode(article["text"], add_special_tokens=False)
        offset = doc["offset"]
        start = encoded.offsets[offset][0]
        qids = np.asarray(encoded.ids[offset : offset + LENGTH], dtype="<i4")
        if (
            doc["official_split"] != "train"
            or qwen.decode(encoded.ids[:offset]) != article["text"][:start]
            or hashlib.sha256(qids.tobytes()).hexdigest() != doc["tokens_sha256"]
        ):
            raise ValueError(
                f"Cannot reconstruct Qwen validation input: {doc['title']}"
            )
        add("validation", article, start, qwen_token_offset=offset)

    for article in sorted(articles, key=lambda a: text_digest(SALT + a["text"])):
        title = canonical(article["title"])
        if title in titles or article["sha256"] in hashes:
            continue
        text = article["text"]
        enc = llama.encode(text, add_special_tokens=False)
        if len(enc.ids) < LENGTH or not blocked.isdisjoint(
            spans(np.asarray(enc.ids, dtype="<i4"))
        ):
            continue
        qids = np.asarray(qwen.encode(text, add_special_tokens=False).ids, dtype="<i4")
        if not forbidden.isdisjoint(spans(qids)):
            continue
        offset = min(256, len(enc.ids) - LENGTH)
        add("test", article, enc.offsets[offset][0], llama_token_offset=offset)
        titles.add(title)
        hashes.add(article["sha256"])
        blocked.update(spans(np.asarray(enc.ids, dtype="<i4")))
        forbidden.update(spans(qids))
        if len(windows["test"]) == 8:
            break

    cohort = [d for docs in windows.values() for d in docs]
    if (
        len(calibration | {d["document_sha256"] for d in cohort}) != 24
        or len({d["tokens_sha256"] for d in cohort}) != 16
        or any(len(docs) != 8 for docs in windows.values())
    ):
        raise ValueError(
            "Expected 24 disjoint calibration, validation and test articles"
        )
    manifest = {
        "dataset": prior["dataset"],
        "revision": prior["revision"],
        "train_parquet_sha256": train["sha256"],
        "source_manifest_sha256": SOURCE_SHA,
        "calibration_manifest_sha256": {
            model: digest(CALIBRATION / model / "data_manifest.json")
            for model in MODELS
        },
        "tokenizers": identities,
        "token_format": "little-endian signed int32",
        "tokenization": "First 1024 real tokens of each text suffix without inserted special tokens. Require identical IDs for both Llamas.",
        "validation_selection": "Previous Qwen radius validation documents at the same character boundary. Use closest earlier Llama token boundary only for short suffixes.",
        "test_selection": "First eight new WikiText-2 train articles by SHA256(salt + exact article) at offset min(256, token count - 1024). Independent for this experiment. Pretraining membership unknown.",
        "selection_salt": SALT,
        "test_exclusion": "Exclude historical titles and article hashes, historical Qwen 16-token spans, Llama calibration and validation 16-token spans, and overlaps between test articles.",
        "prior_manifest_count": len(inventory["prior_manifest_sha256"]),
        "prior_qwen_token_files": len(inventory["prior_token_files_sha256"]),
        "windows": windows,
    }
    for name, data in files.items():
        publish(root / "assets" / name, data)
    for folder in (root, REPORT):
        print(folder, _freeze_json(folder / "data_manifest.json", manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    prepare(parser.parse_args().root)
