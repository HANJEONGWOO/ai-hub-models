# SPDX-License-Identifier: BSD-3-Clause
"""Freeze one fresh WikiText test cohort and verify all windows with each model's tokenizer."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from group_kv_data import freeze
from niah_data import document_rows
from refinement_data import ARCHIVE, publish, tokenizer_identity

HISTORICAL_DATA = {
    "qwen3_4b": "c2d1913c31be27dd3358370e1d89bfca3aaa63ba7d361a01b8d1a025ffa1bd68",
    "qwen3_8b": "d840031bf113e15364130518c5adbfb8a4555a62f01b5cf4123c7a5c17fb6a69",
}
PRIOR_GROUP_DATA = "71525891042a8d2e34c512cb6d12ea90715b0c1ef0c241447e36a64fa6534921"


def prepare(root: Path, archive: Path, inventory_from: Path | None) -> None:
    shared = freeze(root, archive, inventory_from)
    previous = archive / "group_kv_budget_20261202/data_manifest.json"
    if shared["prior_manifest_sha256"].get(str(previous)) != PRIOR_GROUP_DATA:
        raise ValueError("The previous 1.7B test cohort must be excluded")
    windows = shared["windows"]
    articles = [row for split in ("validation", "test") for row in windows[split]]
    if len(articles) != 16 or len({r["document_sha256"] for r in articles}) != 16:
        raise ValueError("Expected 16 unique articles")
    texts = {}
    for split in {r["official_split"] for r in articles}:
        source = shared["parquet"][split]
        path = Path(source["path"])
        if digest(path) != source["sha256"]:
            raise ValueError(f"Corpus SHA256 mismatch: {path}")
        for record in document_rows(
            pd.read_parquet(path, columns=["text"])["text"].tolist()
        ):
            texts[split, record["sha256"]] = record["text"]

    tokenizers, identities = tokenizer_identity(archive)
    shared_sha = digest(root / "data_manifest.json")
    for model_id, expected in HISTORICAL_DATA.items():
        previous_data = (
            archive / "adjacent_kv_scaling_20261124" / model_id / "data_identity.json"
        )
        if digest(previous_data) != expected:
            raise ValueError(f"Historical identity mismatch: {model_id}")
        old = read(previous_data)
        if (
            old["windows"]["validation"] != windows["validation"]
            or old["tokenizer"] != identities[model_id]
        ):
            raise ValueError(f"Historical validation or tokenizer mismatch: {model_id}")
        run = root / model_id
        for row in articles:
            text = texts[row["official_split"], row["document_sha256"]]
            ids = tokenizers[model_id].encode(text, add_special_tokens=False)
            offset = row["offset"]
            payload = np.asarray(ids[offset : offset + 1024], dtype="<i4").tobytes()
            if (
                len(ids) != row["document_tokens"]
                or len(payload) != 4096
                or hashlib.sha256(payload).hexdigest() != row["tokens_sha256"]
                or payload != (root / "assets" / row["file"]).read_bytes()
            ):
                raise ValueError(f"Tokenization mismatch in {model_id}/{row['file']}")
            publish(run / "assets" / row["file"], payload)
        result = _freeze_json(
            run / "data_manifest.json",
            {
                "model_id": model_id,
                "tokenizer": identities[model_id],
                "shared_data_manifest_sha256": shared_sha,
                "prior_data_identity_sha256": expected,
                "dataset": shared["dataset"],
                "revision": shared["revision"],
                "windows": windows,
            },
        )
        print(
            f"{model_id}: {result}; 8 validation and 8 independent test windows",
            flush=True,
        )
    print(
        f"shared: {shared_sha}; test split: {windows['test'][0]['official_split']}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--archive", default=ARCHIVE, type=Path)
    parser.add_argument(
        "--inventory-from",
        type=Path,
        help="shared data manifest with the original frozen exclusions",
    )
    args = parser.parse_args()
    prepare(args.root.resolve(), args.archive.resolve(), args.inventory_from)
