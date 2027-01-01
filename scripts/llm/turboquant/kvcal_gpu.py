# SPDX-License-Identifier: BSD-3-Clause
"""Measure only new windows for the fixed BOKS direct panel. No search or fitting."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import boks_inputs
import dc_kv_gpu as dc
import kvcal_data as data
import numpy as np
import torch
from adjacent_kv_inputs import checked
from boks_archive import Replay
from boks_report import coordinates
from cfkv_controls import hashes
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from jkq_measure import restore, save
from kv_plot_utils import rows
from projection_scoring import scoring_model
from tree_replay import eager, stage_weights, sweep

CODES = [i for i in range(256) if i.bit_count() <= 2]
MODELS = tuple(boks_inputs.TARGET)
SIZES = (2, 4, 8, 16, 32, 64)
ARCHIVE_SHA = "59214f49e6295ff1a6c8ec4365c521cf98ee67d24b3d1db35641e2f40781dafb"
MANIFEST_SHA = "a824227ee25d2ba2bf673328ffb36486d565d841725fd0e276989180f44613e4"
BASE = "69e4f2a3e5f47dbcb518449ea4e310ce426f3dfc"


def source(mid: str) -> Replay:
    checked(dc.OUT / "outputs.json", ARCHIVE_SHA)
    parent = read(dc.OUT / "outputs.json")
    checked(dc.OUT / mid / "complete.json", parent["archives"][mid])
    r, _, _ = dc.check_archive(dc.OUT, mid)
    if sorted(read(boks_inputs.OUT / mid / "selection.json")["order"]["D"]) != CODES:
        raise ValueError("BOKS direct observations changed")
    old = r.docs["calibration"]
    for prior in (boks_inputs.OUT, dc.PRIOR, dc.OUT):
        f = prior / "document_nll.csv"
        checked(f, read(prior / "outputs.json")["files"][f.name])
        matched = set()
        for v in rows(f):
            c = int(v["code"])
            if v["model"] != mid or v["split"] != "calibration" or c not in CODES:
                continue
            j = [d["file"] for d in old].index(v["file"])
            if (
                any(
                    v[k] != str(old[j][k])
                    for k in ("title", "tokens_sha256", "document_sha256", "offset")
                )
                or v["config_hash"] != r.cache[str(c)]["config_hash"]
                or float(v["nll_sum"])
                != r.data["calibration"][c][j].sum(dtype=np.float64)
                or int(v["scored_tokens"]) != 1023
                or (c, j) in matched
            ):
                raise ValueError("Different prior inputs or losses")
            matched.add((c, j))
        if prior != dc.OUT and len(matched) != 296:
            raise ValueError("Missing BOKS observation")
    return r


def protocol(r: Replay, path: Path) -> dict:
    checked(path, MANIFEST_SHA)
    windows = read(path)["documents"]
    historical = [d for items in r.docs.values() for d in items]
    if (
        len(windows) != 88
        or [w["split"] for w in windows] != ["calibration"] * 56 + ["test"] * 32
        or any(
            len({d[k] for d in historical + windows}) != 176
            for k in ("tokens_sha256", "document_sha256", "canonical_title")
        )
    ):
        raise ValueError("Repeated windows or documents")
    configs = {str(c): coordinates(r, c) for c in CODES}
    if any(
        p["k_bits"] + p["v_bits"] != 8
        or p["cache_bytes"] != r.cache["0"]["cache_bytes"]
        for p in configs.values()
    ):
        raise ValueError("Budget mismatch")
    return dict(
        base=BASE,
        prior=ARCHIVE_SHA,
        model=r.model,
        manifest=MANIFEST_SHA,
        scripts=hashes(
            "kvcal_data",
            "kvcal_gpu",
            "dc_kv_gpu",
            "boks_archive",
            "tree_replay",
            "projection_scoring",
        ),
        identity=digest(boks_inputs.OUT / r.model / "identity.json"),
        previous=r.identity,
        geometry=read(dc.OUT / r.model / "protocol.json")["geometry"],
        codes=CODES,
        configurations=configs,
        reused=r.docs["calibration"],
        count=3552,
        reuse=296,
        fresh=3256,
        replay="Exact shared (document, mask prefix) through the last identical residual. Full LM head for each placement.",
        pilot="First two added calibration documents, all codes. Included once in results.",
    )


def batches(spec: dict, path: Path) -> list[dict]:
    docs = read(path)["documents"]
    jobs = []
    for split, start, widths in [
        ("calibration", 0, [2] + [6] * 9),
        ("test", 56, [6] * 5 + [2]),
    ]:
        for width in widths:
            part = docs[start : start + width]
            if len(part) != width or any(d["split"] != split for d in part):
                raise ValueError("Wrong batch split")
            jobs.append(
                dict(
                    label=f"batch{len(jobs):03d}",
                    split=split,
                    documents=[d["file"] for d in part],
                    codes=spec["codes"],
                )
            )
            start += width
    return jobs


def validate(folder: Path, job: dict, identity: str) -> tuple:
    arrays, meta = restore(folder, job["label"], identity)
    loss = arrays["loss"]
    if (
        any(meta[k] != v for k, v in job.items())
        or loss.shape != (37, len(job["documents"]), 1023)
        or not np.isfinite(loss).all()
        or (loss < 0).any()
        or meta["seconds"] <= 0
        or not 0 < meta["peak_bytes"] <= meta["reserved_bytes"]
    ):
        raise ValueError("Invalid GPU batch")
    return loss, meta


def measure(
    model: object, masks: dict, docs: dict, job: dict, identity: str, folder: Path
) -> None:
    ids = {f: docs[f] for f in job["documents"]}
    keys = [(masks[c], f) for c in CODES for f in ids]
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    values = dict(sweep(model, ids, keys))
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    if len(values) != len(keys):
        raise ValueError("Incomplete forward")
    loss = np.stack([values[k] for k in keys]).reshape(37, len(ids), 1023)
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


def lock(root: Path, mid: str, identity: str) -> str:
    from kvcal_policy import freeze

    return freeze(root, mid, identity)


@torch.inference_mode()
def run(root: Path, mid: str, until: str) -> None:
    print("Checking", mid, time.ctime(), flush=True)
    r = source(mid)
    folder = root / mid
    manifest = root / "data/manifest.json"
    docs = data.load(root / "data", MANIFEST_SHA)
    spec = protocol(r, manifest)
    identity = _freeze_json(folder / "protocol.json", spec)
    jobs = batches(spec, manifest)
    n = {"pilot": 1, "calibration": 10, "test": 16}[until]
    if any(not (folder / (j["label"] + ".json")).is_file() for j in jobs[:n]):
        baseline, _, _, archive = boks_inputs.inputs(mid)
        if baseline != r.masks[0] or archive != read(
            boks_inputs.OUT / mid / "identity.json"
        ):
            raise ValueError("Different current W4A16 source or DP")
        print("Loading", mid, time.ctime(), flush=True)
        context = scoring_model(mid, None, len(baseline))
    else:
        from contextlib import nullcontext

        context = nullcontext()
    records = []
    with context as model:
        if model is not None:
            # Warm up the existing kernels without rescoring a measured document.
            eager(model, np.arange(1024, dtype=np.int32), r.masks[0])
            stage_weights(model)
        for i, job in enumerate(jobs[:n]):
            if i == 10:
                test_id = lock(root, mid, identity)
                print("Locked Test", test_id, time.ctime(), flush=True)
            current = identity if i < 10 else test_id
            name = job["label"]
            path = folder / (name + ".json")
            if not path.exists():
                print(
                    "Start",
                    mid,
                    name,
                    job["split"],
                    len(job["documents"]),
                    time.ctime(),
                    flush=True,
                )
                measure(model, r.masks, docs, job, current, folder)
            _, meta = validate(folder, job, current)
            records.append(dict(label=name, sha256=digest(path)))
            print(
                "Verified",
                mid,
                name,
                round(meta["seconds"], 3),
                "s",
                time.ctime(),
                flush=True,
            )
            if i == 0:
                print(
                    "Pilot 74, projected total GPU seconds",
                    round(meta["seconds"] * 44, 2),
                    flush=True,
                )
            if i == 9:
                _freeze_json(
                    folder / "calibration.json",
                    dict(identity=identity, records=records),
                )
    if n == 16:
        _freeze_json(
            folder / "complete.json",
            dict(identity=identity, test=test_id, records=records),
        )
    print("Completed", mid, until, time.ctime(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--root", type=Path, default=data.ROOT)
    ap.add_argument("--until", choices=["pilot", "calibration", "test"], default="test")
    args = ap.parse_args()
    run(args.root, args.model, args.until)
