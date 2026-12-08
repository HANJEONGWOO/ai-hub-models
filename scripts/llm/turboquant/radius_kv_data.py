# SPDX-License-Identifier: BSD-3-Clause
"""Freeze historical validation and a shared, unused eight-document test cohort."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from flexible_gain_plans import PRIOR_PROTOCOL_HASH, SOURCE
from group_kv_data import freeze
from niah_data import document_rows
from refinement_data import ARCHIVE, LENGTH, publish, tokenizer_identity

REPORT = Path(__file__).parent / "experiments/radius_kv_gpu"


def prepare(root: Path, archive: Path, output: Path) -> None:
    previous = archive / SOURCE
    checked(previous / "protocol.json", PRIOR_PROTOCOL_HASH)
    protocol = read(previous / "protocol.json")
    prior_windows = {}
    for model, details in protocol["models"].items():
        previous_model = previous / model
        source = previous_model / "data_manifest.json"
        checked(source, details["evaluation_manifest_sha256"])
        prior_windows[model] = read(source)["windows"]["validation"]
        for row in prior_windows[model]:
            path = previous_model / "assets" / row["file"]
            checked(path, row["tokens_sha256"])
            publish(root / model / "assets" / row["file"], path.read_bytes())
    print("All previous validation windows authenticated and staged.", flush=True)

    # Reuse the test-first, train-fallback and historical 16-token exclusion rules.
    # On replay, freeze reads its original exclusion inventory from the archive.
    shared = freeze(root, archive)
    shared_hash = digest(root / "data_manifest.json")
    windows = shared["windows"]
    texts = {}
    for split in {r["official_split"] for docs in windows.values() for r in docs}:
        source = shared["parquet"][split]
        path = Path(source["path"])
        checked(path, source["sha256"])
        articles = document_rows(
            pd.read_parquet(path, columns=["text"])["text"].tolist()
        )
        texts.update({(split, a["sha256"]): a["text"] for a in articles})

    tokenizers, identities = tokenizer_identity(archive)
    for model, tokenizer in tokenizers.items():
        old_manifest_path = previous / model / "data_manifest.json"
        expected = protocol["models"][model]["evaluation_manifest_sha256"]
        if (
            windows["validation"] != prior_windows[model]
            or shared["prior_manifest_sha256"].get(str(old_manifest_path)) != expected
        ):
            raise ValueError(
                f"Previous validation identity or exclusion differs for {model}"
            )
        old_data = read(old_manifest_path)
        old_tokenizer = (
            old_data["tokenizer"]
            if "tokenizer" in old_data
            else old_data["tokenizers"][model]
        )
        if identities[model] != old_tokenizer:
            raise ValueError(f"Tokenizer changed for {model}")
        for docs in windows.values():
            for row in docs:
                text = texts[row["official_split"], row["document_sha256"]]
                ids = tokenizer.encode(text, add_special_tokens=False)
                offset = row["offset"]
                payload = np.asarray(
                    ids[offset : offset + LENGTH], dtype="<i4"
                ).tobytes()
                if (
                    len(ids) != row["document_tokens"]
                    or len(payload) != 4 * LENGTH
                    or row["scored_tokens"] != LENGTH - 1
                    or hashlib.sha256(payload).hexdigest() != row["tokens_sha256"]
                    or payload != (root / "assets" / row["file"]).read_bytes()
                ):
                    raise ValueError(
                        f"Window retokenization differs in {model}/{row['file']}"
                    )
                publish(root / model / "assets" / row["file"], payload)
        model_manifest = {
            "model_id": model,
            "tokenizer": identities[model],
            "dataset": shared["dataset"],
            "revision": shared["revision"],
            "shared_data_manifest_sha256": shared_hash,
            "source_evaluation_manifest_sha256": expected,
            "windows": windows,
        }
        _freeze_json(root / model / "data_manifest.json", model_manifest)
        _freeze_json(output / model / "data_manifest.json", model_manifest)
    _freeze_json(
        output / "data_identity.json",
        {
            **{
                key: shared[key]
                for key in (
                    "dataset",
                    "revision",
                    "parquet",
                    "selection_salt",
                    "selection",
                    "exclusion",
                    "scope",
                    "official_test_eligible_up_to_eight",
                    "prior_16gram_count",
                    "prior_unique_token_payloads",
                )
            },
            "shared_data_manifest_sha256": shared_hash,
            "excluded_manifest_count": len(shared["prior_manifest_sha256"]),
            "excluded_token_file_count": len(shared["prior_token_files_sha256"]),
            "model_manifest_sha256": {
                model: digest(root / model / "data_manifest.json")
                for model in tokenizers
            },
        },
    )
    print(
        f"New test cohort ({windows['test'][0]['official_split']}), shared SHA-256 {shared_hash}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    prepare(args.root.resolve(), args.archive.resolve(), args.output.resolve())
