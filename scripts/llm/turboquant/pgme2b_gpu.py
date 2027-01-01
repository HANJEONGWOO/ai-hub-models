# SPDX-License-Identifier: BSD-3-Clause
"""Score just the seven missing Phase 2-A Test masks after CPU selection."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import boks_inputs
import numpy as np
import pgme2a_data
import pgme2a_gpu as gpu
import pgme2b_select as select
import torch
from adjacent_kv_inputs import checked
from boks_archive import _verify
from cfkv_controls import hashes
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from pgme2a_design import MID, TEST, legacy
from pgme2a_design import OUT as PREVIOUS
from pgme_search import CODES
from projection_scoring import scoring_model
from tree_replay import eager, stage_weights

ARCHIVE = "4e4552792e42515024006fa8aaf1a6d36ed6c61f8a64b38dc65f62c88d6c5847"
ALLOWED = (3, 12, 18, 24, 96, 130, 160)


def jobs(docs: list) -> list:
    """Preserve the Phase 2-A document batches and exclude every scored mask."""
    if tuple(select.FRESH) != ALLOWED or any(
        code not in CODES or legacy(code) in TEST for code in select.FRESH
    ):
        raise ValueError("Unexpected or already scored Test codes")
    return [dict(job, placements=list(ALLOWED)) for job in gpu.jobs("test", docs)]


def protocol(root: Path) -> dict:
    """Bind the CPU decision log to the exact archived inputs and GPU evaluator."""
    lock = select.verify(root)
    checked(root / "selection.json", lock)
    checked(PREVIOUS / "outputs.json", ARCHIVE)
    registry = read(PREVIOUS / "outputs.json")
    checked(PREVIOUS / "selection.json", registry["selection"])
    manifest = read(PREVIOUS / "selection.json")["documents"]
    checked(PREVIOUS / "data/manifest.json", manifest)
    docs = read(PREVIOUS / "data/manifest.json")["documents"]
    plans = gpu.configurations()
    old = gpu.protocol(plans, "test", docs, registry["selection"])
    archived = PREVIOUS / "raw/test_protocol.json"
    checked(archived, registry["raw"][archived.name])
    _verify(archived, old)
    return dict(
        base=select.BASE,
        model=MID,
        phase2a=ARCHIVE,
        phase2a_protocol=digest(archived),
        lock=lock,
        manifest=manifest,
        identity=old["identity"],
        geometry=old["geometry"],
        scripts={**old["scripts"], **hashes("pgme2b_gpu", "pgme2a_data")},
        configurations={str(c): plans[legacy(c)] for c in CODES},
        documents=docs,
        jobs=jobs(docs),
    )


def collect(folder: Path, spec: dict, identity: str) -> tuple:
    """Check all 224 observations and return the token losses in manifest order."""
    records, batches, parts = [], [], []
    for job in spec["jobs"]:
        loss, meta = gpu.validate(folder, job, identity)
        parts.append(loss)
        batches.append(meta)
        records.append(
            dict(label=job["label"], sha256=digest(folder / (job["label"] + ".json")))
        )
    scores = np.concatenate(parts, axis=1)
    if scores.shape != (7, 32, 1023):
        raise ValueError("Incomplete new Test panel")
    return (
        dict(zip(ALLOWED, scores, strict=True)),
        batches,
        dict(identity=identity, records=records),
    )


def read_raw(root: Path) -> tuple:
    """Verify the frozen CPU policy and all GPU output without loading W4A16."""
    folder = root / "raw"
    spec = protocol(root)
    identity = _verify(folder / "test_protocol.json", spec)
    losses, batches, seal = collect(folder, spec, identity)
    _verify(folder / "test_complete.json", seal)
    return losses, batches, spec["documents"]


def pending(folder: Path, spec: dict, identity: str) -> list:
    todo = []
    for job in spec["jobs"]:
        label = job["label"]
        if (folder / (label + ".json")).exists():
            gpu.validate(folder, job, identity)
        elif (folder / (label + ".npz")).exists() or (
            folder / "test_complete.json"
        ).exists():
            raise ValueError(f"Missing batch metadata for {label}, refusing to rescore")
        else:
            todo.append(job)
    return todo


@torch.inference_mode()
def run(root: Path, data: Path) -> None:
    spec = protocol(root)
    folder = root / "raw"
    identity = _freeze_json(folder / "test_protocol.json", spec)
    todo = pending(folder, spec, identity)
    if todo:
        plans = {int(k): v for k, v in spec["configurations"].items()}
        windows = pgme2a_data.load(data, spec["manifest"])
        baseline, _, _, meta = boks_inputs.inputs(MID)
        if baseline != plans[0]["mask"] or meta != read(
            boks_inputs.OUT / MID / "identity.json"
        ):
            raise ValueError("Changed W4A16 or DP baseline")
        if "RTX 3090" not in torch.cuda.get_device_name():
            raise ValueError("Expected the Phase 2-A RTX 3090")
        print("Loading W4A16", time.ctime())
        with scoring_model(MID, None, 36) as model:
            # As in Phase 2-A, initialize CUDA kernels on synthetic IDs only.
            eager(model, np.arange(1024, dtype=np.int32), plans[ALLOWED[0]]["mask"])
            stage_weights(model)
            for job in todo:
                print("Start", job["label"], time.ctime())
                gpu.measure(folder, job, identity, model, plans, windows)
                _, batch = gpu.validate(folder, job, identity)
                print(
                    "Verified",
                    job["label"],
                    round(batch["seconds"], 3),
                    "s",
                    time.ctime(),
                )
    _, _, seal = collect(folder, spec, identity)
    _freeze_json(folder / "test_complete.json", seal)
    print("Verified 224 new Test cells", time.ctime())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=select.OUT)
    ap.add_argument("--data", type=Path, default=pgme2a_data.ROOT)
    args = ap.parse_args()
    run(args.root, args.data)
