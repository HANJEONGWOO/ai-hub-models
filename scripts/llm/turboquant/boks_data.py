# SPDX-License-Identifier: BSD-3-Clause
"""Freeze the next 32 previously unused common Qwen windows for BOKS Phase 1."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rqcal_data as prior
from niah_data import DEFAULT_SOURCE, digest, document_rows

ROOT = prior.ARCHIVE / "boks_20261231/data"
PREVIOUS = (
    prior.SCRIPT / "experiments/requantization_calibration_gpu/data/manifest.json"
)
MANIFEST_SHA256 = "04f185ba2bc25dac3c61ebde5ad85c4e5195a38f8903de7ef95f6077e7993d2e"


def _git_records() -> dict[str, str]:
    # The earlier audit excludes the then-current RQ experiment. Here it must
    # be included along with the results on the other local experiment branches.
    history = subprocess.check_output(
        ["git", "rev-list", "--objects", "--all", "--", "."],
        cwd=prior.SCRIPT,
        text=True,
    )
    return {
        line[:40]: line[41:]
        for line in history.splitlines()
        if line.endswith((".csv", ".json")) and "/experiments/boks_phase1/" not in line
    }


def _check_previous(audit: dict) -> dict:
    if digest(PREVIOUS) != prior.MANIFEST_SHA256:
        raise ValueError("Archived RQ manifest changed")
    last = json.loads(PREVIOUS.read_bytes())
    names = set(audit["excluded_canonical_titles"])
    hashes = set(audit["excluded_hashes"])
    for doc in last["documents"]:
        if (
            doc["canonical_title"] not in names
            or not {
                doc["tokens_sha256"],
                doc["document_sha256"],
            }
            <= hashes
        ):
            raise ValueError("An earlier RQ window is missing from the exclusion list")
    return last


def _write(root: Path, manifest: dict, payloads: dict[str, bytes]) -> None:
    from cross_model_plans import _freeze_json
    from refinement_data import publish

    for name, data in payloads.items():
        publish(root / "heldout" / name, data)
    _freeze_json(root / "manifest.json", manifest)


def freeze(root: Path) -> None:
    """Audit prior records and continue the same deterministic article order."""
    import pandas as pd
    from cross_model_plans import _freeze_json

    path = root / "inventory.json"
    if path.exists():
        frozen = json.loads(path.read_bytes())
        files = list(frozen["prior_token_files_sha256"])
        docs = list(frozen["prior_manifest_sha256"])
        git = frozen["prior_git_blobs"]
    else:
        docs, files = prior._paths(prior.ARCHIVE, root)
        git = _git_records()
    audit, grams = prior._audit(docs, files, git)
    last = _check_previous(audit)
    audit_hash = _freeze_json(path, audit)

    if digest(DEFAULT_SOURCE) != last["source_sha256"]:
        raise ValueError("WikiText-2 source changed")
    tokenizers, identity = prior._tokenizers()
    if identity != last["tokenizers"]:
        raise ValueError("Qwen tokenizer files differ")
    corpus = document_rows(
        pd.read_parquet(DEFAULT_SOURCE, columns=["text"])["text"].tolist()
    )
    documents, payloads = prior._select(corpus, tokenizers, audit, grams)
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
                "exclusion",
                "scope",
                "models",
                "tokenizers",
                "identical_full_document_ids",
                "count",
                "context",
                "token_dtype",
            )
        },
        "experiment": "boks_phase1",
        "previous_rq_manifest_sha256": prior.MANIFEST_SHA256,
        "previous_rq_windows_excluded": len(last["documents"]),
        "documents": documents,
        "inventory_sha256": audit_hash,
        "prior_16gram_count": audit["prior_16gram_count"],
        "prior_git_blobs": len(git),
        "prior_manifests": len(docs),
        "prior_token_files": len(audit["prior_token_files_sha256"]),
        "prior_unique_payloads": audit["prior_unique_payloads"],
        "verified_path_aliases": len(audit["missing_path_digest_aliases"]),
        "excluded_titles": len(audit["excluded_canonical_titles"]),
        "overlap_16grams": 0,
    }
    _write(root, manifest, payloads)


def _manifest(path: Path) -> dict:
    if digest(path) != MANIFEST_SHA256:
        raise ValueError("Expected the frozen BOKS manifest")
    return json.loads(path.read_bytes())


def restore(
    root: Path,
    source: Path,
    parquet: Path = DEFAULT_SOURCE,
    checkpoints: list[Path] | None = None,
) -> None:
    """Recover the exact frozen IDs using the public manifest and local data."""
    import pandas as pd

    manifest = _manifest(source)
    if digest(parquet) != manifest["source_sha256"]:
        raise ValueError("WikiText source changed")
    tokenizers, identity = prior._tokenizers(checkpoints)
    if identity != manifest["tokenizers"]:
        raise ValueError("Qwen tokenizer files differ")
    rows = document_rows(pd.read_parquet(parquet, columns=["text"])["text"].tolist())
    needed = {doc["document_sha256"] for doc in manifest["documents"]}
    docs, payloads = prior._select(
        [r for r in rows if r["sha256"] in needed],
        tokenizers,
        {"excluded_hashes": [], "excluded_canonical_titles": []},
        set(),
    )
    if docs != manifest["documents"]:
        raise ValueError("Restored article windows differ")
    _write(root, manifest, payloads)


def load(root: Path) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Verify and load ordered CL1024 token arrays. No tokenizers needed."""
    manifest = _manifest(root / "manifest.json")
    inventory = root / "inventory.json"
    if inventory.exists() and digest(inventory) != manifest["inventory_sha256"]:
        raise ValueError("Inventory hash mismatch")
    data = {}
    docs = manifest["documents"]
    for doc in docs:
        name = doc["file"]
        path = root / "heldout" / name
        if digest(path) != doc["tokens_sha256"]:
            raise ValueError(f"Damaged heldout window {name}")
        data[name] = np.fromfile(path, dtype="<i4")
        if data[name].shape != (prior.LENGTH,):
            raise ValueError("Unexpected context length")
    return data, docs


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
