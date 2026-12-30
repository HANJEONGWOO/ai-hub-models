# SPDX-License-Identifier: BSD-3-Clause
"""Freeze independent common Qwen windows before running RQ calibration evaluations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from niah_data import DEFAULT_SOURCE, REVISION, digest, document_rows, text_digest

ARCHIVE = Path("/mnt/d/ai-hub-models/binaries/turboquant")
ROOT = ARCHIVE / "rqcal_20261230/data"
SCRIPT = Path(__file__).resolve().parent
SALT = "rqcal-common-test-phase1-20261230/"
LENGTH = 1024
COUNT = 32
MODELS = ("qwen3_1_7b", "qwen3_4b")
MANIFEST_SHA256 = "0c4cd4fa648179605b040f3c889963a9a8f3c06b7c23f0c6702e1b6a7a3612b5"
HASH = re.compile(r"[0-9a-f]{64}")


def _historical_git() -> dict[str, str]:
    names = subprocess.check_output(
        ["git", "rev-list", "--objects", "--all", "--", "."], cwd=SCRIPT, text=True
    )
    return {
        s[:40]: s[41:]
        for s in names.splitlines()
        if s.endswith((".json", ".csv")) and "/experiments/requantization" not in s
    }


def _git_blobs(objects: dict[str, str]) -> Iterator[tuple[str, str]]:
    payload = subprocess.check_output(
        ["git", "cat-file", "--batch"],
        cwd=SCRIPT,
        input="".join(key + "\n" for key in objects).encode(),
    )
    stream = io.BytesIO(payload)
    for sha, path in objects.items():
        header = stream.readline().decode().split()
        if header[:2] != [sha, "blob"]:
            raise ValueError(f"Missing prior Git record {sha}")
        yield path, stream.read(int(header[2])).decode("utf-8-sig")
        stream.readline()


def _paths(archive: Path, root: Path) -> tuple[list[str], list[str]]:
    docs, files = [], []
    for directory, children, names in os.walk(archive):
        parent = Path(directory)
        children[:] = [d for d in children if parent / d != root.parent]
        for name in names:
            path = parent / name
            if name in {
                "data_manifest.json",
                "prior_data_inventory.json",
                "windows.json",
                "documents.json",
                "assets.json",
                "identity.json",
                "data_identity.json",
                "dataset.json",
                "split_manifest.json",
                "source_manifest.json",
                "scoring_identity.json",
                "dataset_manifest.json",
                "corpus.json",
                "manifest.json",
                "data.json",
            }:
                docs.append(str(path))
            elif name in ("tokens.npz", "train_tokens.npy") or (
                name.endswith(".bin")
                and name.startswith(
                    (
                        "wikitext_",
                        "calibration_",
                        "search_",
                        "validation_",
                        "test_",
                        "train_",
                        "heldout_",
                        "pilot_",
                        "smoke_",
                        "prompt_ids",
                        "boundary_prompt",
                    )
                )
                and path.stat().st_size <= 1048576
            ):
                files.append(str(path))
    return docs, files


def _audit(
    docs: list[str], files: list[str], objects: dict[str, str]
) -> tuple[dict, set[bytes]]:
    from refinement_data import canonical, spans

    titles, hashes, grams = set(), set(), set()
    refs = {}

    def visit(o: object, key: str = "") -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                if k in (
                    "prior_token_files_sha256",
                    "token_files_sha256",
                ) and isinstance(v, dict):
                    for p, h in v.items():
                        if refs.setdefault(p, h) != h:
                            raise ValueError(f"Conflicting prior token file {p}")
                if HASH.fullmatch(k):
                    hashes.add(k)
                visit(v, k)
        elif isinstance(o, list):
            for v in o:
                visit(v, key)
        elif isinstance(o, str):
            if key.endswith(("title", "titles")):
                titles.add(canonical(o))
            if HASH.fullmatch(o):
                hashes.add(o)

    for path, content in _git_blobs(objects):
        if path.endswith(".csv"):
            for row in csv.DictReader(io.StringIO(content)):
                visit(row)
        else:
            visit(json.loads(content))
    manifests = {}
    for p in sorted(docs):
        data = Path(p).read_bytes()
        manifests[p] = hashlib.sha256(data).hexdigest()
        visit(json.loads(data))
    paths = {}
    for p in sorted(set(files) | {p for p in refs if Path(p).is_file()}):
        sha = digest(Path(p))
        if p in refs and refs[p] != sha:
            raise ValueError(f"Prior data changed {p}")
        paths[p] = sha
    if not all(
        str(ARCHIVE / "device_assets_cl1024" / f"wikitext_w{i}.bin") in paths
        for i in range(4)
    ):
        raise ValueError("Missing previous WikiText benchmark data")
    unique = {sha: p for p, sha in paths.items()}
    for sha, p in unique.items():
        hashes.add(sha)
        if p.endswith(".npz"):
            with np.load(p, allow_pickle=False) as z:
                arrays = list(z.values())
        elif p.endswith(".npy"):
            arrays = [np.load(p, allow_pickle=False)]
        else:
            arrays = [np.fromfile(p, dtype="<i4")]
        for array in arrays:
            for row in array.reshape(-1, array.shape[-1]):
                grams.update(spans(row.astype("<i4")))
    aliases = {p: unique[h] for p, h in refs.items() if p not in paths}
    return {
        "prior_git_blobs": objects,
        "prior_manifest_sha256": manifests,
        "prior_token_files_sha256": paths,
        "missing_path_digest_aliases": aliases,
        "excluded_canonical_titles": sorted(titles),
        "excluded_hashes": sorted(hashes),
        "prior_unique_payloads": len(unique),
        "prior_16gram_count": len(grams),
    }, grams


def _tokenizers(checkpoints: list[Path] | None = None) -> tuple[dict, dict]:
    from compare_cross_model_budgets import sources
    from transformers import AutoTokenizer

    tokenizers, identity = {}, {}
    for index, name in enumerate(MODELS):
        if checkpoints is None:
            _, assets, _ = sources(ARCHIVE, name)
            checkpoint = Path(
                json.loads((assets / "assets.json").read_bytes())["checkpoint_dir"]
            )
        else:
            checkpoint = checkpoints[index]
        tokenizers[name] = AutoTokenizer.from_pretrained(
            checkpoint, local_files_only=True
        )
        identity[name] = {
            p.name: digest(p)
            for pattern in (
                "tokenizer*.json",
                "special_tokens_map.json",
                "merges.txt",
                "vocab.json",
                "added_tokens.json",
            )
            for p in checkpoint.glob(pattern)
        }
    return tokenizers, identity


def _select(
    articles: list[dict], tokenizers: dict, audit: dict, forbidden: set[bytes]
) -> tuple[list[dict], dict[str, bytes]]:
    from refinement_data import canonical, spans

    titles = set(audit["excluded_canonical_titles"])
    hashes = set(audit["excluded_hashes"])
    docs, payloads = [], {}
    for doc in sorted(articles, key=lambda row: text_digest(SALT + row["text"])):
        title = canonical(doc["title"])
        if title in titles or doc["sha256"] in hashes:
            continue
        ids = np.asarray(
            tokenizers[MODELS[0]].encode(doc["text"], add_special_tokens=False),
            dtype="<i4",
        )
        if len(ids) < LENGTH or any(g in forbidden for g in spans(ids)):
            continue
        if not np.array_equal(
            ids, tokenizers[MODELS[1]].encode(doc["text"], add_special_tokens=False)
        ):
            raise ValueError(f"Tokenizer disagreement for {title}")
        offset = min(256, len(ids) - LENGTH)
        payload = ids[offset : offset + LENGTH].tobytes()
        sha = hashlib.sha256(payload).hexdigest()
        if sha in hashes:
            continue
        name = f"heldout_{len(docs):02d}.bin"
        payloads[name] = payload
        docs.append(
            dict(
                file=name,
                title=doc["title"],
                canonical_title=title,
                document_sha256=doc["sha256"],
                document_tokens=len(ids),
                offset=offset,
                tokens=LENGTH,
                scored_tokens=LENGTH - 1,
                tokens_sha256=sha,
            )
        )
        hashes.update([sha, doc["sha256"]])
        titles.add(title)
        forbidden.update(spans(ids))
        if len(docs) == COUNT:
            return docs, payloads
    raise ValueError(f"Only {len(docs)} unused articles")


def freeze(root: Path, inventory_from: Path | None = None) -> dict:
    import pandas as pd
    from cross_model_plans import _freeze_json
    from refinement_data import publish

    audit_path = root / "inventory.json"
    previous = None
    source = inventory_from or audit_path
    if source.exists():
        previous = json.loads(source.read_bytes())
        paths = (
            list(previous["prior_manifest_sha256"]),
            list(previous["prior_token_files_sha256"]),
        )
        git = previous["prior_git_blobs"]
    else:
        if inventory_from is not None:
            raise FileNotFoundError(inventory_from)
        git = _historical_git()
        paths = _paths(ARCHIVE, root)
    audit, grams = _audit(*paths, git)
    if previous is not None and audit != previous:
        raise ValueError("Prior data inventory changed")
    audit_hash = _freeze_json(audit_path, audit)
    tokenizers, identity = _tokenizers()
    articles = document_rows(
        pd.read_parquet(DEFAULT_SOURCE, columns=["text"])["text"].tolist()
    )
    documents, payloads = _select(articles, tokenizers, audit, grams)
    manifest = {
        "dataset": "Salesforce/wikitext/wikitext-2-raw-v1",
        "revision": REVISION,
        "official_split": "train",
        "role": "new_test",
        "source_sha256": digest(DEFAULT_SOURCE),
        "selection_salt": SALT,
        "selection": "Sort exact UTF-8 articles by SHA256(salt + article); take the first 32 eligible, offset min(256, document_tokens - 1024). No added special tokens.",
        "exclusion": "Exclude canonical titles and SHA256 of documents or windows from archived records, Git experiment history and each other. Reject any full article sharing a contiguous 16-token span with inventoried arrays or another chosen article.",
        "scope": "Independent from recorded local experiments. Pretraining and upstream W4A16 calibration membership unknown.",
        "models": list(MODELS),
        "tokenizers": identity,
        "identical_full_document_ids": True,
        "count": COUNT,
        "context": LENGTH,
        "token_dtype": "<i4",
        "documents": documents,
        "inventory_sha256": audit_hash,
        "prior_16gram_count": audit["prior_16gram_count"],
        "prior_git_blobs": len(git),
        "prior_manifests": len(paths[0]),
        "prior_token_files": len(audit["prior_token_files_sha256"]),
        "prior_unique_payloads": audit["prior_unique_payloads"],
        "verified_path_aliases": len(audit["missing_path_digest_aliases"]),
        "excluded_titles": len(audit["excluded_canonical_titles"]),
        "overlap_16grams": 0,
    }
    for name, payload in payloads.items():
        publish(root / "heldout" / name, payload)
    _freeze_json(root / "manifest.json", manifest)
    return manifest


def restore(
    root: Path,
    source: Path,
    parquet: Path = DEFAULT_SOURCE,
    checkpoints: list[Path] | None = None,
) -> None:
    """Reconstruct the pinned windows without requiring any prior experiments."""
    import pandas as pd
    from refinement_data import publish

    manifest = json.loads(source.read_bytes())
    if (
        digest(source) != MANIFEST_SHA256
        or digest(parquet) != manifest["source_sha256"]
    ):
        raise ValueError("Manifest or parquet differs from frozen experiment")
    tokenizers, identity = _tokenizers(checkpoints)
    if identity != manifest["tokenizers"]:
        raise ValueError("Checkpoint tokenizer files differ")
    articles = {
        row["sha256"]: row
        for row in document_rows(
            pd.read_parquet(parquet, columns=["text"])["text"].tolist()
        )
    }
    selected = [articles[doc["document_sha256"]] for doc in manifest["documents"]]
    documents, payloads = _select(
        selected,
        tokenizers,
        {"excluded_hashes": [], "excluded_canonical_titles": []},
        set(),
    )
    if documents != manifest["documents"]:
        raise ValueError("Restored token IDs or metadata differ")
    for name, payload in payloads.items():
        publish(root / "heldout" / name, payload)
    publish(root / "manifest.json", source.read_bytes())


def load(root: Path) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Read frozen windows keyed by filename, with ordered document metadata."""
    manifest = json.loads((root / "manifest.json").read_bytes())
    audit_path = root / "inventory.json"
    if digest(root / "manifest.json") != MANIFEST_SHA256:
        raise ValueError("Expected the pinned Phase 1 manifest")
    hashes: set[str] = set()
    titles: set[str] = set()
    if audit_path.exists():
        if digest(audit_path) != manifest["inventory_sha256"]:
            raise ValueError("Inventory hash mismatch")
        audit = json.loads(audit_path.read_bytes())
        hashes.update(audit["excluded_hashes"])
        titles.update(audit["excluded_canonical_titles"])
    docs = manifest["documents"]
    if (
        len(docs) != COUNT
        or manifest["models"] != list(MODELS)
        or manifest["context"] != LENGTH
    ):
        raise ValueError("Unexpected model or document set")
    windows = {}
    for i, doc in enumerate(docs):
        name = doc["file"]
        if (
            name != f"heldout_{i:02d}.bin"
            or doc["scored_tokens"] != LENGTH - 1
            or doc["tokens"] != LENGTH
        ):
            raise ValueError("Invalid window specification")
        payload = (root / "heldout" / name).read_bytes()
        sha = hashlib.sha256(payload).hexdigest()
        if sha != doc["tokens_sha256"] or len(payload) != 4 * LENGTH:
            raise ValueError(f"Invalid payload {name}")
        title = " ".join(doc["title"].strip().strip("=").lower().split())
        if (
            title != doc["canonical_title"]
            or title in titles
            or doc["document_sha256"] in hashes
            or sha in hashes
        ):
            raise ValueError(f"Duplicate or inconsistent document {name}")
        titles.add(title)
        hashes.update([sha, doc["document_sha256"]])
        windows[name] = np.frombuffer(payload, dtype="<i4").copy()
    return windows, docs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inventory-from", type=Path)
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument(
        "--restore-manifest",
        type=Path,
        help="Restore original IDs without re-auditing the historical archive",
    )
    parser.add_argument("--parquet", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--checkpoints", type=Path, nargs=2, metavar=("QWEN_1_7B", "QWEN_4B")
    )
    args = parser.parse_args()
    if args.restore_manifest:
        restore(args.root, args.restore_manifest, args.parquet, args.checkpoints)
    elif not args.verify_only:
        freeze(args.root, args.inventory_from)
    data, _ = load(args.root)
    print(
        f"{len(data)} windows, {len(data) * (LENGTH - 1)} targets; manifest {digest(args.root / 'manifest.json')}"
    )
