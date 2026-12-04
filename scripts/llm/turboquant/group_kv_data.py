# SPDX-License-Identifier: BSD-3-Clause
"""Freeze matched validation windows and an unused test cohort before group allocation scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from cross_model_plans import _freeze_json
from niah_data import digest, document_rows, text_digest
from refinement_data import (
    ARCHIVE,
    LENGTH,
    archive_inventory,
    canonical,
    inventory_paths,
    publish,
    spans,
)
from transformers import AutoTokenizer

PRIOR = "relative_kv_20261124"
PRIOR_SHA = "db726e9ff1b32bc182e48dfc1e3c6cd6d92cb0f4edc833e768d794cff3b90810"
SALT = "Qwen3-1.7B/group-kv-budget/test/20261202/"
COUNT = 8


def freeze(root: Path, archive: Path, inventory_from: Path | None = None) -> dict:
    prior_dir = archive / PRIOR
    prior_file = prior_dir / "data_manifest.json"
    if digest(prior_file) != PRIOR_SHA:
        raise ValueError("Original validation manifest has changed")
    prior = json.loads(prior_file.read_bytes())
    validation = prior["windows"]["validation"]
    if len(validation) != COUNT:
        raise ValueError("Expected eight validation documents")
    payloads = {}
    for row in validation:
        path = prior_dir / "assets" / row["file"]
        content = path.read_bytes()
        if (
            len(content) != 4 * LENGTH
            or hashlib.sha256(content).hexdigest() != row["tokens_sha256"]
        ):
            raise ValueError(f"Validation token mismatch: {path}")
        payloads[row["file"]] = content
    output = root / "data_manifest.json"
    if inventory_from is None and output.exists():
        inventory_from = output
    if inventory_from is None:
        manifests, token_files = inventory_paths(archive, root)
    else:
        template = json.loads(inventory_from.read_bytes())
        manifests = list(map(Path, template["prior_manifest_sha256"]))
        token_files = set(map(Path, template["prior_token_files_sha256"]))
    if prior_file not in manifests:
        raise ValueError("Missing prior four-state study from exclusion inventory")
    inventory, titles, hashes, forbidden = archive_inventory(
        archive, manifests, token_files
    )
    if inventory_from is not None and any(
        inventory[key] != template[key]
        for key in ("prior_manifest_sha256", "prior_token_files_sha256")
    ):
        raise ValueError("Archived exclusion sources have changed")
    for row in validation:
        if (
            row["canonical_title"] not in titles
            or row["document_sha256"] not in hashes
            or not all(
                gram in forbidden
                for gram in spans(np.frombuffer(payloads[row["file"]], dtype="<i4"))
            )
        ):
            raise ValueError(
                f"Validation window absent from exclusion set: {row['file']}"
            )

    tokenizer_meta = prior["tokenizers"]["qwen3_1_7b"]
    checkpoint = Path(tokenizer_meta["checkpoint"])
    for name, expected in tokenizer_meta["files_sha256"].items():
        if digest(checkpoint / name) != expected:
            raise ValueError(f"Tokenizer input changed: {name}")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)

    def eligible(split: str) -> list[tuple[dict, np.ndarray]]:
        source = prior["parquet"][split]
        path = Path(source["path"])
        if digest(path) != source["sha256"]:
            raise ValueError(f"WikiText source changed: {path}")
        articles = document_rows(
            pd.read_parquet(path, columns=["text"])["text"].tolist()
        )
        picked, picked_titles, picked_hashes, picked_spans = [], set(), set(), set()
        for article in sorted(articles, key=lambda a: text_digest(SALT + a["text"])):
            title = canonical(article["title"])
            sha = article["sha256"]
            if (
                title in titles
                or title in picked_titles
                or sha in hashes
                or sha in picked_hashes
            ):
                continue
            ids = np.asarray(
                tokenizer.encode(article["text"], add_special_tokens=False), dtype="<i4"
            )
            if len(ids) < LENGTH or any(
                g in forbidden or g in picked_spans for g in spans(ids)
            ):
                continue
            picked.append((article, ids))
            picked_titles.add(title)
            picked_hashes.add(sha)
            picked_spans.update(spans(ids))
            if len(picked) == COUNT:
                break
        return picked

    split = "test"
    cohort = eligible(split)
    eligible_official_test = len(cohort)
    if eligible_official_test < COUNT:
        split = "train"
        cohort = eligible(split)
    if len(cohort) != COUNT:
        raise ValueError("Failed to find eight fresh articles for test")
    test = []
    for i, (article, ids) in enumerate(cohort):
        offset = min(256, len(ids) - LENGTH)
        filename = f"test_{i:02d}.bin"
        payloads[filename] = ids[offset : offset + LENGTH].tobytes()
        test.append(
            {
                "title": article["title"],
                "canonical_title": canonical(article["title"]),
                "document_sha256": article["sha256"],
                "document_tokens": len(ids),
                "official_split": split,
                "offset": offset,
                "file": filename,
                "tokens": LENGTH,
                "scored_tokens": LENGTH - 1,
                "tokens_sha256": hashlib.sha256(payloads[filename]).hexdigest(),
            }
        )
    manifest = {
        **{k: prior[k] for k in ("dataset", "revision", "parquet", "token_format")},
        **inventory,
        "tokenizers": {"qwen3_1_7b": tokenizer_meta},
        "validation_manifest_sha256": PRIOR_SHA,
        "official_test_eligible_up_to_eight": eligible_official_test,
        "selection_salt": SALT,
        "selection": "Use the eight original validation windows verbatim. For test, use eight eligible official-test documents, or eight new official-train documents if there are fewer than eight eligible on test. Rank by SHA256(salt + exact UTF-8 article); offset=min(256,length-1024).",
        "exclusion": "Reject any new article with an inventoried title, article hash or contiguous 16-token sequence from historical token files; also enforce disjoint titles, article hashes and full-article 16-token sequences between new test articles.",
        "scope": "Disjoint from recorded local experiments; model pretraining membership is unknown.",
        "windows": {"validation": validation, "test": test},
    }
    for name, content in payloads.items():
        publish(root / "assets" / name, content)
    _freeze_json(output, manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--inventory-from",
        type=Path,
        help="repeat with a frozen manifest's historical exclusion inventory",
    )
    args = parser.parse_args()
    frozen = freeze(args.root.resolve(), args.archive.resolve(), args.inventory_from)
    for role, rows in frozen["windows"].items():
        print(role, rows[0]["official_split"], [(r["file"], r["title"]) for r in rows])
    print("data_manifest_sha256", digest(args.root / "data_manifest.json"))
