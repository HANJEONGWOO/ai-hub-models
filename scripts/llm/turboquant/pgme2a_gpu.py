# SPDX-License-Identifier: BSD-3-Clause
"""Resumable Qwen3-4B scoring. Each batch contains only new document/mask cells."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import boks_inputs
import kvcal_data
import kvcal_gpu
import numpy as np
import pgme_inputs as prior
import torch
from adjacent_kv_inputs import checked
from boks_design import BITS
from cfkv_controls import hashes
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from jkq_measure import restore, save
from kv_plot_utils import rows
from pgme2a_design import (
    BASE,
    CACHE_BYTES,
    FRESH,
    MID,
    OUT,
    PHASE1,
    TEST,
    legacy,
    masks,
)
from projection_scoring import scoring_model
from tree_replay import eager, stage_weights, sweep

from qai_hub_models.models.templates.llm.turboquant.cache import TurboQuantKVCache
from qai_hub_models.models.templates.llm.turboquant.config import (
    get_profile,
    mixed_kv_allocation_plan,
)


def configurations() -> dict:
    _, plans, _ = prior.audit()
    checked(prior.OUT / "outputs.json", PHASE1)
    for name, sha in read(prior.OUT / "outputs.json")["files"].items():
        checked(prior.OUT / name, sha)
    if not all(r["matches"] == "True" for r in rows(prior.OUT / "reproduction.csv")):
        raise ValueError("Prior results not reproduced")
    old = {legacy(c): item for c, item in plans[MID].items()}
    result = {}
    for name, mask in masks(old["DP"]["mask"]).items():
        bits = [list(BITS[k]) for k in mask]
        plan = mixed_kv_allocation_plan(bits)
        config = get_profile(plan["profile"], layer_plan=plan)
        mem = TurboQuantKVCache(config, 36, 8, 128, 1024).memory_report(1024)
        row = dict(
            mask=mask,
            config_hash=plan["config_hash"],
            cache_bytes=mem.allocated_bytes,
            payload_bytes=mem.packed_payload_bytes,
            scale_bytes=mem.norm_bytes,
        )
        if mem.allocated_bytes != CACHE_BYTES or (
            name in old and any(str(v) != old[name][k] for k, v in row.items())
        ):
            raise ValueError(f"Different configuration {name}")
        result[name] = row
    if len({p["config_hash"] for p in result.values()}) != 49:
        raise ValueError("Configuration hash collision")
    return result


def calibration_docs() -> list:
    return [
        r
        for r in prior.rows("documents.csv")
        if r["model"] == MID and r["split"] == "calibration"
    ]


def jobs(split: str, docs: list) -> list:
    keys = FRESH if split == "calibration" else TEST
    if len(docs) != (64 if split == "calibration" else 32) or len(
        {d["file"] for d in docs}
    ) != len(docs):
        raise ValueError("Wrong document count")
    return [
        dict(
            label=f"{split}_{i // 8:02d}",
            documents=[d["file"] for d in docs[i : i + 8]],
            split=split,
            placements=list(keys),
        )
        for i in range(0, len(docs), 8)
    ]


def validate(folder: Path, job: dict, identity: str) -> tuple:
    data, meta = restore(folder, job["label"], identity)
    loss = data["loss"]
    if (
        any(meta[k] != v for k, v in job.items())
        or loss.shape != (len(job["placements"]), len(job["documents"]), 1023)
        or not np.isfinite(loss).all()
        or (loss < 0).any()
        or not 0 < meta["peak_bytes"] <= meta["reserved_bytes"]
        or meta["seconds"] <= 0
    ):
        raise ValueError("Invalid GPU batch")
    return loss, meta


def measure(
    folder: Path, job: dict, identity: str, model: object, plans: dict, docs: dict
) -> None:
    ids = {f: docs[f] for f in job["documents"]}
    keys = [(plans[c]["mask"], f) for c in job["placements"] for f in ids]
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    values = dict(sweep(model, ids, keys))
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    if len(values) != len(keys):
        raise ValueError("Incomplete forward")
    loss = np.stack([values[k] for k in keys]).reshape(
        len(job["placements"]), len(ids), 1023
    )
    save(
        folder,
        job["label"],
        dict(loss=loss),
        dict(
            identity=identity,
            **job,
            seconds=seconds,
            peak_bytes=torch.cuda.max_memory_allocated(),
            reserved_bytes=torch.cuda.max_memory_reserved(),
        ),
    )


def protocol(configs: dict, split: str, docs: list, lock: str) -> dict:
    return dict(
        base=BASE,
        model=MID,
        archive=prior.ARCHIVE,
        phase1=PHASE1,
        split=split,
        lock=lock,
        documents=docs,
        configurations=configs,
        identity=digest(boks_inputs.OUT / MID / "identity.json"),
        geometry=read(prior.SOURCE / MID / "protocol.json")["geometry"],
        scripts=hashes(
            "pgme2a_gpu",
            "pgme2a_design",
            "boks_inputs",
            "tree_replay",
            "projection_scoring",
            "allocation_offline_model",
            "jkq_measure",
        ),
    )


def check_raw(folder: Path, split: str, docs: list, identity: str) -> tuple:
    records = []
    parts = []
    metadata = []
    for job in jobs(split, docs):
        x, meta = validate(folder, job, identity)
        parts.append(x)
        metadata.append(meta)
        records.append(
            dict(label=job["label"], sha256=digest(folder / (job["label"] + ".json")))
        )
    return (
        np.concatenate(parts, axis=1),
        metadata,
        dict(identity=identity, records=records),
    )


@torch.inference_mode()
def run(root: Path, split: str, data: Path) -> None:
    print("Verifying", split, time.ctime())
    plans = configurations()
    folder = root / "raw"
    if split == "calibration":
        docs = calibration_docs()
        lock = kvcal_gpu.MANIFEST_SHA
    else:
        import pgme2a_data
        from pgme2a_select import freeze_test

        lock = freeze_test(root)
        checked(data / "manifest.json", digest(root / "data/manifest.json"))
        docs = read(root / "data/manifest.json")["documents"]
    identity = _freeze_json(
        folder / (split + "_protocol.json"), protocol(plans, split, docs, lock)
    )
    todo = []
    for job in jobs(split, docs):
        if (folder / (job["label"] + ".json")).is_file():
            validate(folder, job, identity)
            print("Reused", job["label"])
        else:
            todo.append(job)
    if todo:
        baseline, _, ids, meta = boks_inputs.inputs(MID)
        if baseline != plans["DP"]["mask"] or meta != read(
            boks_inputs.OUT / MID / "identity.json"
        ):
            raise ValueError("Changed W4A16 or original DP")
        if split == "calibration":
            windows = {
                **ids["calibration"],
                **kvcal_data.load(data, kvcal_gpu.MANIFEST_SHA),
            }
        else:
            windows = pgme2a_data.load(data, digest(root / "data/manifest.json"))
        for d in docs:
            if (
                hashlib.sha256(windows[d["file"]].tobytes()).hexdigest()
                != d["tokens_sha256"]
            ):
                raise ValueError("Input hash mismatch")
        print("Loading W4A16", time.ctime())
        with scoring_model(MID, None, 36) as model:
            eager(model, np.arange(1024, dtype=np.int32), plans["A"]["mask"])
            stage_weights(model)
            for job in todo:
                print("Start", job["label"], time.ctime())
                measure(folder, job, identity, model, plans, windows)
                _, batch = validate(folder, job, identity)
                print(
                    "Verified",
                    job["label"],
                    round(batch["seconds"], 3),
                    "s",
                    time.ctime(),
                )
    _, _, seal = check_raw(folder, split, docs, identity)
    _freeze_json(folder / (split + "_complete.json"), seal)
    print("Completed", split, time.ctime())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("calibration", "test"))
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    default = (
        kvcal_data.ROOT / "data"
        if args.split == "calibration"
        else kvcal_data.ROOT.parent / "pgme_kv_phase2a/data"
    )
    run(args.root, args.split, args.data or default)
