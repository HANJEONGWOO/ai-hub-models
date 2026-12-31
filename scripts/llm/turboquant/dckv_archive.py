# SPDX-License-Identifier: BSD-3-Clause
"""Verify DCKV without loading a model. Replay choices using only requested NLLs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from boks_archive import Replay, _verify
from compare_cross_model_budgets import read
from dckv_gpu import previous, protocol, test_protocol, windows
from dckv_search import evaluate, search
from refinement_data import publish


def replay(root: Path, mid: str) -> tuple[Replay, dict, dict]:
    r, base = previous(mid)
    info = protocol(r)
    r.folder = folder = root / mid
    r.identity = _verify(folder / "protocol.json", info)
    r.origin = {key: "prior/" + name for key, name in r.origin.items()}
    r.records = []
    r.batches = []
    p = search(mid, r.score)
    winner = {**base["winner"], **p["winner"]}
    sha = _verify(
        folder / "selection.json", dict(protocol=r.identity, dckv=p, winner=winner)
    )
    manifest = root / "data" / "manifest.json"
    test = _verify(folder / "test_protocol.json", test_protocol(sha, manifest))
    r.docs = windows(r.docs, read(manifest)["documents"])
    evaluate(winner, r.score)
    _verify(
        folder / "complete.json",
        dict(protocol=r.identity, selection=sha, test=test, records=r.records),
    )
    if any(
        len(r.data[s]) != len(set(winner.values())) for s in ("test", "heldout", "new")
    ):
        raise ValueError("Unexpected test evaluations")
    if any(
        not np.isfinite(x).all()
        for entries in r.data.values()
        for x in entries.values()
    ):
        raise ValueError("Invalid observations")
    return r, base, p


def copy_scores(r: Replay, dst: Path) -> None:
    files = ["protocol.json", "selection.json", "test_protocol.json", "complete.json"]
    files.extend(rec["label"] + ext for rec in r.records for ext in (".json", ".npz"))
    for name in files:
        publish(dst / r.model / name, (r.folder / name).read_bytes())
