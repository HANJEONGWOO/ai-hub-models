# SPDX-License-Identifier: BSD-3-Clause
"""Replay the BOKS protocol offline from checksummed token losses, without a GPU."""

from __future__ import annotations

import hashlib
from pathlib import Path

import boks_design as design
import numpy as np
from adjacent_kv_inputs import checked
from boks_data import MANIFEST_SHA256
from boks_gpu import allocated
from boks_inputs import RQ, frozen
from boks_measure import protocol
from boks_search import search, tests
from cfkv_controls import hashes
from compare_cross_model_budgets import digest, read
from jkq_measure import restore
from refinement_data import publish


def _verify(path: Path, expected: dict) -> str:
    if read(path) != expected:
        raise ValueError(f"Unexpected protocol or result in {path}")
    return digest(path)


class Replay:
    """Supply each call with exactly the requested observations in the original order."""

    def __init__(self, root: Path, model: str) -> None:
        self.folder = folder = root / model
        self.model = model
        baseline, prior, source = frozen(model)
        self.masks = design.plans(model, baseline)
        self.cache = allocated(self.masks)
        _verify(folder / "cache.json", self.cache)
        archive = digest(RQ / model / "complete.json")
        _verify(folder / "identity.json", dict(source, archive=archive))
        first = next(iter(prior["calibration"]))
        _verify(
            folder / "parity.json",
            dict(
                file=first,
                n=1023,
                archive=archive,
                max_abs=0,
                loss_sha256=hashlib.sha256(
                    prior["calibration"][first].tobytes()
                ).hexdigest(),
            ),
        )
        self.identity = _verify(folder / "protocol.json", protocol(folder))
        self.docs = dict(source["windows"])
        self.data = {s: {0: np.stack(list(rows.values()))} for s, rows in prior.items()}
        self.origin = {(s, 0): "archive" for s in prior}
        self.batches: list[dict] = []
        self.records: list[dict] = []

    def score(self, split: str, codes: list[int], owner: str) -> dict[int, float]:
        """Read a fresh batch only when the corresponding GPU request was necessary."""
        data = self.data.setdefault(split, {})
        fresh = [c for c in dict.fromkeys(codes) if c not in data]
        files = [d["file"] for d in self.docs[split]]
        limit = 384 // len(files)
        for start in range(0, len(fresh), limit):
            part = fresh[start : start + limit]
            name = f"batch{len(self.records):03d}"
            arrays, meta = restore(self.folder, name, self.identity)
            expected = dict(split=split, documents=files, owner=owner, codes=part)
            x = arrays["loss"]
            if (
                any(meta[k] != v for k, v in expected.items())
                or x.shape != (len(part), len(files), 1023)
                or not np.isfinite(x).all()
                or (x < 0).any()
                or meta["seconds"] <= 0
                or not 0 < meta["peak_bytes"] <= meta["reserved_bytes"]
            ):
                raise ValueError(f"Invalid observations for {self.model}/{name}")
            data.update(zip(part, x, strict=True))
            self.origin.update({(split, c): name for c in part})
            self.records.append(
                dict(label=name, sha256=digest(self.folder / (name + ".json")))
            )
            self.batches.append(
                dict(
                    model=self.model,
                    batch=name,
                    split=split,
                    owner=owner,
                    masks=len(part),
                    documents=len(files),
                    forwards=len(part) * len(files),
                    seconds=meta["seconds"],
                    peak_bytes=meta["peak_bytes"],
                    reserved_bytes=meta["reserved_bytes"],
                    codes=" ".join(map(str, part)),
                    loss_sha256=meta["sha256"],
                )
            )
        return {c: float(data[c].mean(dtype=np.float64)) for c in codes}

    def verify(self) -> dict:
        result = search(self.score)
        folder = self.folder
        choice = _verify(
            folder / "selection.json", dict(protocol=self.identity, **result)
        )
        manifest = folder.parent / "data" / "manifest.json"
        checked(manifest, MANIFEST_SHA256)
        test = _verify(
            folder / "test_protocol.json",
            dict(
                selection=choice,
                manifest=MANIFEST_SHA256,
                scripts=hashes("boks_data", "rqcal_data"),
            ),
        )
        self.docs["heldout"] = read(manifest)["documents"]
        for key in ("document_sha256", "tokens_sha256", "canonical_title"):
            if len({d[key] for docs in self.docs.values() for d in docs}) != 56:
                raise ValueError(f"Duplicate document or window by {key}")
        tests(result["winner"], self.score)
        _verify(
            folder / "complete.json",
            dict(
                protocol=self.identity,
                selection=choice,
                test=test,
                records=self.records,
            ),
        )
        return result

    def copy(self, out: Path) -> None:
        files = [
            "cache.json",
            "identity.json",
            "parity.json",
            "protocol.json",
            "selection.json",
            "test_protocol.json",
            "complete.json",
        ]
        files.extend(
            row["label"] + ext for row in self.records for ext in (".json", ".npz")
        )
        for file in files:
            publish(out / self.model / file, (self.folder / file).read_bytes())
