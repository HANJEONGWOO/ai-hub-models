# SPDX-License-Identifier: BSD-3-Clause
"""Freeze a fresh, disjoint 32-document Qwen test set for DCKV Phase 1."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import boks_data as boks
import numpy as np
import rqcal_data as prior
from niah_data import DEFAULT_SOURCE, digest, document_rows

ROOT = prior.ARCHIVE / "dckv_20261231/data"
PREVIOUS = prior.SCRIPT / "experiments/boks_phase1/data/manifest.json"
MANIFEST_SHA256 = "f1c6b02a8e19ca80755261cb66557d5d31d3bad9a87b6217c05d8b57f91e86d4"


def _git_records() -> dict[str, str]:
    history = subprocess.check_output(
        ["git", "rev-list", "--objects", "--all", "--", "."],
        cwd=prior.SCRIPT,
        text=True,
    )
    return {
        line[:40]: line[41:]
        for line in history.splitlines()
        if line.endswith((".csv", ".json")) and "/experiments/dckv_phase1/" not in line
    }


def _check_previous(audit: dict) -> dict:
    """Do not silently lose RQ or BOKS from the historical exclusions."""
    boks._check_previous(audit)
    last = boks._manifest(PREVIOUS)
    titles = set(audit["excluded_canonical_titles"])
    hashes = set(audit["excluded_hashes"])
    payloads = set(audit["prior_token_files_sha256"].values())
    for doc in last["documents"]:
        if (
            doc["canonical_title"] not in titles
            or doc["document_sha256"] not in hashes
            or doc["tokens_sha256"] not in hashes
            or doc["tokens_sha256"] not in payloads
        ):
            raise ValueError("A BOKS test window is missing from the prior inventory")
    return last


def _exclude_articles(
    corpus: list[dict], tokenizer: Any, audit: dict, grams: set[bytes]
) -> int:
    """Extend the 16-token overlap check beyond previously scored windows."""
    from refinement_data import canonical, spans

    titles = set(audit["excluded_canonical_titles"])
    hashes = set(audit["excluded_hashes"])
    count = 0
    for doc in corpus:
        if canonical(doc["title"]) in titles or doc["sha256"] in hashes:
            ids = tokenizer.encode(doc["text"], add_special_tokens=False)
            grams.update(spans(np.asarray(ids, dtype="<i4")))
            count += 1
    return count


def freeze(root: Path) -> None:
    """Freeze the exclusion inventory and select only eligible articles."""
    import pandas as pd
    from cross_model_plans import _freeze_json

    inventory = root / "inventory.json"
    if inventory.exists():
        previous = json.loads(inventory.read_bytes())
        records = previous["prior_git_blobs"]
        docs = list(previous["prior_manifest_sha256"])
        files = list(previous["prior_token_files_sha256"])
    else:
        records = _git_records()
        docs, files = prior._paths(prior.ARCHIVE, root)
    audit, grams = prior._audit(docs, files, records)
    last = _check_previous(audit)
    audit_sha = _freeze_json(inventory, audit)
    if digest(DEFAULT_SOURCE) != last["source_sha256"]:
        raise ValueError("Prior WikiText-2 source changed")
    tokenizers, identity = prior._tokenizers()
    if last["tokenizers"] != identity:
        raise ValueError("Checkpoint tokenizer files changed")
    corpus = document_rows(
        pd.read_parquet(DEFAULT_SOURCE, columns=["text"])["text"].tolist()
    )
    count = _exclude_articles(corpus, tokenizers[prior.MODELS[0]], audit, grams)
    checked_spans = len(grams)
    selected, payloads = prior._select(corpus, tokenizers, audit, grams)
    manifest = {
        **{
            k: last[k]
            for k in (
                "dataset",
                "revision",
                "official_split",
                "role",
                "source_sha256",
                "selection_salt",
                "selection",
                "scope",
                "models",
                "tokenizers",
                "identical_full_document_ids",
                "count",
                "context",
                "token_dtype",
                "previous_rq_manifest_sha256",
                "previous_rq_windows_excluded",
            )
        },
        "experiment": "dckv_phase1",
        "exclusion": last["exclusion"]
        + " Also reject shared 16-token spans from full prior WikiText train articles identified by title or document hash.",
        "previous_boks_manifest_sha256": boks.MANIFEST_SHA256,
        "previous_boks_windows_excluded": len(last["documents"]),
        "documents": selected,
        "inventory_sha256": audit_sha,
        "prior_16gram_count": audit["prior_16gram_count"],
        "prior_train_articles": count,
        "checked_16gram_count": checked_spans,
        "prior_git_blobs": len(records),
        "prior_manifests": len(docs),
        "prior_token_files": len(audit["prior_token_files_sha256"]),
        "prior_unique_payloads": audit["prior_unique_payloads"],
        "verified_path_aliases": len(audit["missing_path_digest_aliases"]),
        "excluded_titles": len(audit["excluded_canonical_titles"]),
        "overlap_16grams": 0,
    }
    boks._write(root, manifest, payloads)


def _manifest(path: Path) -> dict:
    if digest(path) != MANIFEST_SHA256:
        raise ValueError("Expected pinned DCKV manifest")
    return json.loads(path.read_bytes())


def restore(
    root: Path,
    source: Path,
    parquet: Path = DEFAULT_SOURCE,
    checkpoints: list[Path] | None = None,
) -> None:
    """Rebuild the 32 pinned payloads without requiring the experiment archive."""
    import pandas as pd

    manifest = _manifest(source)
    if digest(parquet) != manifest["source_sha256"]:
        raise ValueError("WikiText source changed")
    tokenizers, identity = prior._tokenizers(checkpoints)
    if identity != manifest["tokenizers"]:
        raise ValueError("Qwen tokenizer files differ")
    rows = document_rows(pd.read_parquet(parquet, columns=["text"])["text"].tolist())
    needed = {d["document_sha256"] for d in manifest["documents"]}
    selected, payloads = prior._select(
        [r for r in rows if r["sha256"] in needed],
        tokenizers,
        {"excluded_hashes": [], "excluded_canonical_titles": []},
        set(),
    )
    if selected != manifest["documents"]:
        raise ValueError("Restored article windows differ")
    boks._write(root, manifest, payloads)


def load(root: Path) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Authenticate frozen windows in order, with optional local audit data."""
    manifest = _manifest(root / "manifest.json")
    inventory = root / "inventory.json"
    if inventory.exists() and digest(inventory) != manifest["inventory_sha256"]:
        raise ValueError("Inventory hash mismatch")
    ids = {}
    for doc in manifest["documents"]:
        name = doc["file"]
        path = root / "heldout" / name
        if digest(path) != doc["tokens_sha256"]:
            raise ValueError(f"Damaged DCKV window {name}")
        ids[name] = np.fromfile(path, dtype="<i4")
        if ids[name].shape != (prior.LENGTH,):
            raise ValueError("Unexpected context length")
    return ids, manifest["documents"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--restore-manifest", type=Path)
    mode.add_argument("--verify-only", action="store_true")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--checkpoints", type=Path, nargs=2)
    args = parser.parse_args()
    if args.restore_manifest:
        restore(args.root, args.restore_manifest, args.parquet, args.checkpoints)
    elif not args.verify_only:
        freeze(args.root)
    data, _ = load(args.root)
    print(
        f"{len(data)} windows, {len(data) * (prior.LENGTH - 1)} targets, SHA256 {MANIFEST_SHA256}"
    )
