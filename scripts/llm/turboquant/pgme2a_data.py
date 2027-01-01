# SPDX-License-Identifier: BSD-3-Clause
"""Freeze the Qwen3-4B PGME-KV independent test windows without scoring them."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import dckv_data
import numpy as np
import pgme_inputs as prior
import rqcal_data as rq
from cross_model_plans import _freeze_json
from niah_data import DEFAULT_SOURCE, digest, document_rows, text_digest
from refinement_data import canonical, publish, spans

ROOT = rq.ARCHIVE / "pgme_kv_phase2a/data"
OUT = prior.SOURCE.parent / "pgme_kv_phase2a/data"
MODEL = "qwen3_4b"
N = 32
SALT = "pgme-kv-phase2a-test-20270101/"


def _previous() -> tuple[dict, list[dict]]:
    index = prior.SOURCE / "outputs.json"
    manifest = prior.SOURCE / "data/manifest.json"
    documents = prior.SOURCE / "documents.csv"
    if digest(index) != prior.ARCHIVE:
        raise ValueError("Unexpected Calibration Generalization archive")
    registry = json.loads(index.read_bytes())
    if (
        digest(manifest) != registry["sources"]["manifest"]
        or digest(documents) != registry["files"]["documents.csv"]
    ):
        raise ValueError("Prior document inventory changed")
    with documents.open(encoding="utf-8", newline="") as f:
        old = [r for r in csv.DictReader(f) if r["model"] == MODEL]
    if len(old) != 96:
        raise ValueError("Expected 64 calibration and 32 prior test documents")
    return json.loads(manifest.read_bytes()), old


def _check_history(audit: dict, old: list[dict]) -> None:
    dckv_data._check_previous(audit)
    titles = set(audit["excluded_canonical_titles"])
    hashes = set(audit["excluded_hashes"])
    tokens = set(audit["prior_token_files_sha256"].values())
    for row in old:
        if (
            canonical(row["title"]) not in titles
            or not {row["tokens_sha256"], row["document_sha256"]} <= hashes
            or row["tokens_sha256"] not in tokens
        ):
            raise ValueError(f"Missing previous window {row['file']}")


def _inventory(root: Path, old: list[dict]) -> tuple[dict, set[bytes]]:
    path = root / "inventory.json"
    if path.exists():
        previous = json.loads(path.read_bytes())
        git = previous["prior_git_blobs"]
        docs = list(previous["prior_manifest_sha256"])
        arrays = list(previous["prior_token_files_sha256"])
    else:
        # Include every previous TurboQuant branch, including RQ, BOKS and DCKV.
        history = subprocess.check_output(
            ["git", "rev-list", "--objects", "--all", "--", "."],
            cwd=rq.SCRIPT,
            text=True,
        )
        git = {
            line[:40]: line[41:]
            for line in history.splitlines()
            if line.endswith((".csv", ".json"))
            and "/experiments/pgme_kv_phase2a/" not in line
        }
        docs, arrays = rq._paths(rq.ARCHIVE, ROOT)
    audit, grams = rq._audit(docs, arrays, git)
    _check_history(audit, old)
    _freeze_json(path, audit)
    return audit, grams


def _select(corpus: list, tokenizers: dict, audit: dict, grams: set[bytes]) -> tuple:
    # Match kvcal_data's exclusion scope and offset for each scored context.
    titles = set(audit["excluded_canonical_titles"])
    hashes = set(audit["excluded_hashes"])
    docs, windows = [], {}
    for article in sorted(corpus, key=lambda d: text_digest(SALT + d["text"])):
        title = canonical(article["title"])
        if title in titles or article["sha256"] in hashes:
            continue
        ids = np.asarray(
            tokenizers[MODEL].encode(article["text"], add_special_tokens=False),
            dtype="<i4",
        )
        if len(ids) < 1024:
            continue
        offset = min(256, len(ids) - 1024)
        window = ids[offset : offset + 1024]
        buf = window.tobytes()
        sha = hashlib.sha256(buf).hexdigest()
        if sha in hashes or any(g in grams for g in spans(window)):
            continue
        if not np.array_equal(
            ids,
            tokenizers[rq.MODELS[0]].encode(article["text"], add_special_tokens=False),
        ):
            raise ValueError("Tokenizer disagreement")
        name = f"test_{len(docs):02d}.bin"
        docs.append(
            dict(
                file=name,
                split="test",
                title=article["title"],
                canonical_title=title,
                document_sha256=article["sha256"],
                document_tokens=len(ids),
                offset=offset,
                tokens=1024,
                scored_tokens=1023,
                tokens_sha256=sha,
            )
        )
        windows[name] = buf
        titles.add(title)
        hashes.update([article["sha256"], sha])
        grams.update(spans(window))
        if len(docs) == N:
            return docs, windows
    raise ValueError(f"Only {len(docs)} disjoint test contexts")


def prepare(
    root: Path,
    restore: Path | None = None,
    parquet: Path = DEFAULT_SOURCE,
    checkpoints: list[Path] | None = None,
) -> str:
    import pandas as pd

    prev, old = _previous()
    if digest(parquet) != prev["source_sha256"]:
        raise ValueError("Unexpected WikiText-2 source")
    tokenizers, info = rq._tokenizers(checkpoints)
    if info != prev["tokenizers"]:
        raise ValueError("Different tokenizer files")
    corpus = document_rows(pd.read_parquet(parquet, columns=["text"])["text"].tolist())
    if restore is not None:
        if digest(restore) != digest(OUT / "manifest.json"):
            raise ValueError("Expected the archived Phase 2-A document manifest")
        manifest = json.loads(restore.read_bytes())
        needed = {x["document_sha256"] for x in manifest["documents"]}
        docs, payloads = _select(
            [r for r in corpus if r["sha256"] in needed],
            tokenizers,
            {"excluded_hashes": [], "excluded_canonical_titles": []},
            set(),
        )
        if (
            docs != manifest["documents"]
            or info != manifest["tokenizers"]
            or digest(parquet) != manifest["source_sha256"]
        ):
            raise ValueError("Restored test windows differ")
    else:
        audit, grams = _inventory(root, old)
        count = dckv_data._exclude_articles(corpus, tokenizers[MODEL], audit, grams)
        checked = len(grams)
        docs, payloads = _select(corpus, tokenizers, audit, grams)
        manifest = {
            **{
                k: prev[k]
                for k in (
                    "dataset",
                    "revision",
                    "official_split",
                    "source_sha256",
                    "scope",
                    "tokenizers",
                    "context",
                    "token_dtype",
                )
            },
            "experiment": OUT.parent.name,
            "model": MODEL,
            "role": "new_test",
            "selection_salt": SALT,
            "selection": "First 32 eligible articles by SHA256(salt + article). Offset min(256, length - 1024), no special tokens.",
            "exclusion": "Exclude canonical title, article SHA256 and window SHA256 already inventoried. Reject 1024-token windows sharing a 16-token span with any inventoried token array, any identified prior full train article, or any other chosen window.",
            "previous_experiment_sha256": prior.ARCHIVE,
            "previous_windows_excluded": len(old),
            "inventory_sha256": digest(root / "inventory.json"),
            "prior_git_blobs": len(audit["prior_git_blobs"]),
            "prior_manifests": len(audit["prior_manifest_sha256"]),
            "prior_token_files": len(audit["prior_token_files_sha256"]),
            "prior_unique_payloads": audit["prior_unique_payloads"],
            "excluded_titles": len(audit["excluded_canonical_titles"]),
            "prior_train_articles": count,
            "checked_16gram_count": checked,
            "overlap_16grams": 0,
            "identical_full_document_ids": True,
            "documents": docs,
        }
    for name, payload in payloads.items():
        publish(root / "tokens" / name, payload)
    return _freeze_json(root / "manifest.json", manifest)


def load(root: Path = ROOT, expected: str | None = None) -> dict[str, np.ndarray]:
    path = root / "manifest.json"
    if digest(path) != (expected or digest(OUT / "manifest.json")):
        raise ValueError("Different PGME-KV test manifest")
    manifest = json.loads(path.read_bytes())
    inv = root / "inventory.json"
    if inv.exists() and digest(inv) != manifest["inventory_sha256"]:
        raise ValueError("Historical inventory changed")
    _, old = _previous()
    titles = {canonical(x["title"]) for x in old}
    hashes = {x[k] for x in old for k in ("document_sha256", "tokens_sha256")}
    grams: set[bytes] = set()
    docs = manifest["documents"]
    if len(docs) != N or manifest["model"] != MODEL or manifest["role"] != "new_test":
        raise ValueError("Invalid test split")
    windows = {}
    for i, d in enumerate(docs):
        name = f"test_{i:02d}.bin"
        path = root / "tokens" / name
        title = canonical(d["title"])
        if (
            d["file"] != name
            or d["split"] != "test"
            or title != d["canonical_title"]
            or d["tokens"] != 1024
            or d["scored_tokens"] != 1023
            or path.stat().st_size != 4096
            or digest(path) != d["tokens_sha256"]
        ):
            raise ValueError(f"Invalid test window {name}")
        ids = np.fromfile(path, dtype="<i4")
        if (
            title in titles
            or d["document_sha256"] in hashes
            or d["tokens_sha256"] in hashes
            or any(g in grams for g in spans(ids))
        ):
            raise ValueError(f"Overlapping test document {name}")
        titles.add(title)
        hashes.update([d["document_sha256"], d["tokens_sha256"]])
        grams.update(spans(ids))
        windows[name] = ids
    return windows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--restore-manifest", type=Path)
    mode.add_argument("--verify-only", action="store_true")
    ap.add_argument("--parquet", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument(
        "--checkpoints", nargs=2, type=Path, metavar=("QWEN_1_7B", "QWEN_4B")
    )
    args = ap.parse_args()
    checksum = (
        digest(OUT / "manifest.json")
        if args.verify_only
        else prepare(args.root, args.restore_manifest, args.parquet, args.checkpoints)
    )
    print(checksum, len(load(args.root, checksum)))
