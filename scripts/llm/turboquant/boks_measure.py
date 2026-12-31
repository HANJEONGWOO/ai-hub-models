# SPDX-License-Identifier: BSD-3-Clause
"""Freeze the BOKS protocol, then score only validation-frozen masks on test."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from boks_design import audit
from boks_gpu import Evaluator
from boks_search import SEEDS, search, tests
from cfkv_controls import hashes
from compare_cross_model_budgets import digest
from cross_model_plans import _freeze_json

SCRIPTS = (
    "boks_inputs",
    "boks_gpu",
    "boks_search",
    "boks_design",
    "boks_measure",
    "tree_replay",
    "dp_sweep_replay",
    "allocation_offline_model",
    "projection_scoring",
    "jkq_inputs",
    "rqcal_prefix",
    "cfkv_controls",
)


def protocol(folder: Path) -> dict:
    return dict(
        base="404736cb067b82d249e6e82f0d4ae3c22cb85879",
        mid=folder.name,
        design=audit(),
        identity=digest(folder / "identity.json"),
        cache=digest(folder / "cache.json"),
        parity=digest(folder / "parity.json"),
        scripts=hashes(*SCRIPTS),
        seeds=list(SEEDS),
        random="PCG64 choice 35 distinct nonzero plus baseline",
        greedy="strict best one-bit descent, max 36 unique, last partial G1..G8",
        validation="B,C top 5 actual and D top 5 estimated + baseline; E baseline, best design, main; F baseline, best design, quartet",
        ties="lower unsigned code (bit zero is G1); smaller index/pair for absolute contrasts",
        geometry=dict(cl=1024, ar=128, tile=256, kv_heads=8, d=128, targets=1023),
        calibration="full student token NLL",
        tiers="H=PU-K8/V4, M=K4/V4, L=K4/V2",
        rounds=1,
    )


def experiment(
    root: Path, mid: str, docs: dict, source: dict, prior: dict, masks: dict, model: Any
) -> None:
    folder = root / mid
    sha = _freeze_json(folder / "protocol.json", protocol(folder))
    run = Evaluator(folder, sha, model, masks, docs, prior)
    result = search(run.request)
    selected = _freeze_json(folder / "selection.json", dict(protocol=sha, **result))
    print(mid, "validation winners frozen", result["winner"], flush=True)
    from boks_data import load

    hold, metadata = load(root / "data")
    used = {d["document_sha256"] for split in source["windows"].values() for d in split}
    if len(used | {d["document_sha256"] for d in metadata}) != 56:
        raise ValueError("Overlapping test data")
    _freeze_json(
        folder / "test_protocol.json",
        dict(
            selection=selected,
            manifest=digest(root / "data" / "manifest.json"),
            scripts=hashes("boks_data", "rqcal_data"),
        ),
    )
    docs["heldout"] = hold
    tests(result["winner"], run.request)
    _freeze_json(
        folder / "complete.json",
        dict(
            protocol=sha,
            selection=selected,
            test=digest(folder / "test_protocol.json"),
            records=run.records,
        ),
    )
    print(mid, "complete", flush=True)
