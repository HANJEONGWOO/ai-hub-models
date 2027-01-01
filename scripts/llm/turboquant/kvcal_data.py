# SPDX-License-Identifier: BSD-3-Clause
"""Freeze an ordered common Qwen corpus. No losses are read during sampling."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import dckv_data
import numpy as np
import rqcal_data as rq
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from niah_data import DEFAULT_SOURCE, document_rows, text_digest
from refinement_data import canonical, publish, spans

ROOT = rq.ARCHIVE / "kv_calibration_generalization_20261231"
OUT = rq.SCRIPT / "experiments/kv_calibration_generalization"
NEW_CAL, TEST = 56, 32
PREVIOUS = OUT.parent / "dckv_phase1/data/manifest.json"
SALT = "kvcal-37-common-qwen-20261231/"


def choose(corpus: list, tokenizers: dict, audit: dict, grams: set[bytes]) -> tuple:
    titles = set(audit["excluded_canonical_titles"])
    hashes = set(audit["excluded_hashes"])
    selected, payloads = [], {}
    for article in sorted(corpus, key=lambda a: text_digest(SALT + a["text"])):
        title = canonical(article["title"])
        if title in titles or article["sha256"] in hashes:
            continue
        ids = np.asarray(
            tokenizers[rq.MODELS[0]].encode(article["text"], add_special_tokens=False),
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
            tokenizers[rq.MODELS[1]].encode(article["text"], add_special_tokens=False),
        ):
            raise ValueError("Tokenizers disagree")
        i = len(selected)
        name = (
            f"calibration_{i + 8:02d}.bin"
            if i < NEW_CAL
            else f"test_{i - NEW_CAL:02d}.bin"
        )
        payloads[name] = buf
        selected.append(
            dict(
                file=name,
                split="calibration" if i < NEW_CAL else "test",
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
        titles.add(title)
        hashes.update([sha, article["sha256"]])
        grams.update(spans(window))
        if len(selected) == NEW_CAL + TEST:
            return selected, payloads
    raise ValueError(f"Only {len(selected)} disjoint windows")


def prepare(
    root: Path, restore: Path | None, parquet: Path, checkpoints: list[Path] | None
) -> str:
    import pandas as pd

    prev = dckv_data._manifest(PREVIOUS)
    if digest(parquet) != prev["source_sha256"]:
        raise ValueError("WikiText changed")
    tokenizers, info = rq._tokenizers(checkpoints)
    if info != prev["tokenizers"]:
        raise ValueError("Different tokenizer files")
    corpus = document_rows(pd.read_parquet(parquet, columns=["text"])["text"].tolist())
    inv = root / "inventory.json"
    if restore:
        manifest = read(restore)
        needed = {d["document_sha256"] for d in manifest["documents"]}
        docs, payloads = choose(
            [x for x in corpus if x["sha256"] in needed],
            tokenizers,
            {"excluded_hashes": [], "excluded_canonical_titles": []},
            set(),
        )
        if (
            manifest["documents"] != docs
            or manifest["source_sha256"] != digest(parquet)
            or manifest["tokenizers"] != info
        ):
            raise ValueError("Restored inputs differ")
    else:
        if inv.exists():
            history = read(inv)
            paths = (
                list(history["prior_manifest_sha256"]),
                list(history["prior_token_files_sha256"]),
            )
            git = history["prior_git_blobs"]
        else:
            paths = rq._paths(rq.ARCHIVE, root)
            git = rq._historical_git()
        audit, grams = rq._audit(*paths, git)
        dckv_data._check_previous(audit)
        for d in prev["documents"]:
            if d["canonical_title"] not in audit["excluded_canonical_titles"] or not {
                d["document_sha256"],
                d["tokens_sha256"],
            } <= set(audit["excluded_hashes"]):
                raise ValueError("Missing DCKV article exclusion")
        inv_hash = _freeze_json(inv, audit)
        count = dckv_data._exclude_articles(
            corpus, tokenizers[rq.MODELS[0]], audit, grams
        )
        checked = len(grams)
        docs, payloads = choose(corpus, tokenizers, audit, grams)
        manifest = {
            **{
                k: prev[k]
                for k in (
                    "dataset",
                    "revision",
                    "official_split",
                    "source_sha256",
                    "scope",
                    "models",
                    "tokenizers",
                    "context",
                    "token_dtype",
                )
            },
            "experiment": OUT.name,
            "previous": dckv_data.MANIFEST_SHA256,
            "selection_salt": SALT,
            "exclusion": "Exclude any historical or duplicate canonical title, full article hash or token payload hash. Reject actual 1024-token windows sharing any 16-token span with inventoried token arrays, full prior WikiText train articles, or other sampled windows.",
            "selection": "SHA256(salt + article), first 56 eligible for added calibration, next 32 for test. No special tokens. Offset min(256, length - 1024).",
            "inventory_sha256": inv_hash,
            "prior_manifests": len(paths[0]),
            "prior_token_files": len(audit["prior_token_files_sha256"]),
            "prior_git_blobs": len(git),
            "excluded_titles": len(audit["excluded_canonical_titles"]),
            "prior_train_articles": count,
            "checked_16gram_count": checked,
            "overlap_16grams": 0,
            "identical_full_document_ids": True,
            "documents": docs,
        }
    for name, buf in payloads.items():
        publish(root / "tokens" / name, buf)
    return _freeze_json(root / "manifest.json", manifest)


def load(root: Path, expected: str) -> dict[str, np.ndarray]:
    if digest(root / "manifest.json") != expected:
        raise ValueError("Unexpected frozen document manifest")
    items = read(root / "manifest.json")["documents"]
    windows = {}
    for i, d in enumerate(items):
        name = d["file"]
        path = root / "tokens" / name
        if digest(path) != d["tokens_sha256"] or path.stat().st_size != 4096:
            raise ValueError("Bad token window")
        if name != (
            f"calibration_{i + 8:02d}.bin"
            if i < NEW_CAL
            else f"test_{i - NEW_CAL:02d}.bin"
        ):
            raise ValueError("Window order changed")
        windows[name] = np.fromfile(path, dtype="<i4")
    if len(windows) != NEW_CAL + TEST:
        raise ValueError("Wrong split sizes")
    return windows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT / "data")
    ap.add_argument("--restore-manifest", type=Path)
    ap.add_argument("--parquet", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--checkpoints", nargs=2, type=Path)
    args = ap.parse_args()
    sha = prepare(args.root, args.restore_manifest, args.parquet, args.checkpoints)
    print(sha, len(load(args.root, sha)))
