# SPDX-License-Identifier: BSD-3-Clause
"""Freeze model-specific protocols after reproducing the 1.7B window IDs from source text."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from compare_cross_model_budgets import digest, read, sources
from cross_model_plans import _freeze_json
from model_identity import checkpoint_identity
from niah_data import document_rows
from refinement_data import tokenizer_identity

PROTOCOL = Path(__file__).parent / "experiments/adjacent_kv_scaling/protocol.json"


def prepare(root: Path, prior: Path) -> None:
    protocol = read(PROTOCOL)
    manifest = prior / "data_manifest.json"
    if digest(manifest) != protocol["prior_manifest_sha256"]:
        raise ValueError("Source validation and calibration cohort changed")
    data = read(manifest)
    windows = {key: data["windows"][key] for key in ("calibration", "validation")}
    documents = [r for cohort in windows.values() for r in cohort]
    if (
        any(len(rows) != 8 for rows in windows.values())
        or len({r["document_sha256"] for r in documents}) != 16
    ):
        raise ValueError("Expected two disjoint sets of eight articles")
    corpus = {}
    for split in {r["official_split"] for r in documents}:
        source = Path(data["parquet"][split]["path"])
        if digest(source) != data["parquet"][split]["sha256"]:
            raise ValueError(f"WikiText source changed: {source}")
        records = document_rows(
            pd.read_parquet(source, columns=["text"])["text"].tolist()
        )
        corpus[split] = {r["sha256"]: r["text"] for r in records}

    tokenizers, tokenizer_ids = tokenizer_identity(prior.parent)
    for model_id, budget in protocol["models"].items():
        tokenizer_info = tokenizer_ids[model_id]
        model = checkpoint_identity(Path(tokenizer_info["checkpoint"]), model_id)
        _, assets, _ = sources(prior.parent, model_id)
        original = read(assets.parent / "protocol.json")
        if model != original["model"]:
            raise ValueError(f"Model checkpoint identity mismatch: {model_id}")
        for row in documents:
            text = corpus[row["official_split"]][row["document_sha256"]]
            ids = tokenizers[model_id].encode(text, add_special_tokens=False)
            offset = row["offset"]
            payload = np.asarray(
                ids[offset : offset + row["tokens"]], dtype="<i4"
            ).tobytes()
            if (
                len(ids) != row["document_tokens"]
                or len(payload) != 4096
                or row["scored_tokens"] != 1023
                or hashlib.sha256(payload).hexdigest() != row["tokens_sha256"]
                or payload != (prior / "assets" / row["file"]).read_bytes()
            ):
                raise ValueError(f"Frozen window changed: {model_id}/{row['file']}")
        output = root / model_id
        _freeze_json(
            output / "protocol.json",
            {
                **{k: v for k, v in protocol.items() if k != "models"},
                **budget,
                "model_id": model_id,
                "num_layers": model["architecture"]["num_hidden_layers"],
                "shared_protocol_sha256": digest(PROTOCOL),
            },
        )
        identity = _freeze_json(
            output / "data_identity.json",
            {
                "model_id": model_id,
                "model": model,
                "tokenizer": tokenizer_info,
                "data_manifest_sha256": digest(manifest),
                "windows": windows,
                "protocol_sha256": digest(output / "protocol.json"),
            },
        )
        print(
            f"{model_id}: verified all 16 source windows; identity {identity}",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--prior", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    prepare(root, args.prior or root.parent / "relative_kv_20261124")
