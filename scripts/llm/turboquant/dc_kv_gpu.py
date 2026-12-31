# SPDX-License-Identifier: BSD-3-Clause
"""DC-KV Phase 1. Complete two predeclared four-point contrasts, without search."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import boks_data
import boks_inputs
import dckv_data
import dckv_gpu
import numpy as np
import torch
from adjacent_kv_inputs import checked
from boks_archive import Replay, _verify
from boks_design import GROUPS
from boks_gpu import Evaluator
from boks_report import coordinates
from boks_search import Score
from cfkv_controls import hashes
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dckv_archive import replay
from kv_plot_utils import rows
from projection_scoring import scoring_model
from tree_replay import eager, stage_weights

PRIOR = dckv_gpu.OUT
ROOT = dckv_gpu.ROOT.parent / "dc_kv_20261231"
OUT = PRIOR.parent / "dc_kv_phase1"
PRIOR_SHA = "0b5c43da3f7f52849f00f8370f7d3a4b5070badb39dd2324c4bb7d9b4bb460e6"
SIZES = {"calibration": 8, "validation": 8, "test": 8, "heldout": 32, "new": 32}
ROLES = ("0", "L", "E", "EL")
CODES = {"qwen3_1_7b": (0, 1, 4, 5), "qwen3_4b": (0, 24, 192, 216)}
HISTORICAL = {"qwen3_1_7b": 138, "qwen3_4b": 149}


def verify_tables(r: Replay) -> None:
    """Check the prior tables against reconstructed masks and token-loss archives."""
    mid = r.model
    groups = [row for row in rows(PRIOR / "groups.csv") if row["model"] == mid]
    if len(groups) != 8:
        raise ValueError("Expected eight exchange groups")
    for row in groups:
        layers, before, after = GROUPS[mid][int(row["group"][1:]) - 1]
        if (row["layers"], row["before"], row["after"]) != (
            " ".join(map(str, layers)),
            before,
            after,
        ):
            raise ValueError("Historical exchange changed")
    masks = [row for row in rows(PRIOR / "predictions.csv") if row["model"] == mid]
    if len(masks) != 256:
        raise ValueError("Mask count changed")
    for c, row in enumerate(masks):
        if any(row[k] != str(v) for k, v in coordinates(r, c).items()):
            raise ValueError("Packed cache, mask or hash differs")
    pending = {
        (s, c, d["file"]): (d, i)
        for s in SIZES
        for c in r.data[s]
        for i, d in enumerate(r.docs[s])
    }
    for row in rows(PRIOR / "document_nll.csv"):
        if row["model"] != mid:
            continue
        s, c = row["split"], int(row["code"])
        d, i = pending.pop((s, c, row["file"]))
        loss = r.data[s][c][i]
        if (
            any(
                row[k] != str(d[k])
                for k in ("title", "offset", "document_sha256", "tokens_sha256")
            )
            or row["config_hash"] != r.cache[str(c)]["config_hash"]
            or row["batch"] != r.origin[s, c]
            or float(row["nll_sum"]) != loss.sum(dtype=np.float64)
            or float(row["nll"]) != loss.mean(dtype=np.float64)
            or int(row["scored_tokens"]) != len(loss)
        ):
            raise ValueError("DCKV document score mismatch")
    if pending or len(r.data["calibration"]) != HISTORICAL[mid]:
        raise ValueError("Incomplete historical document archive")


def previous(mid: str) -> Replay:
    root = PRIOR / "outputs.json"
    checked(root, PRIOR_SHA)
    manifest = read(root)
    for key in (
        "document_nll.csv",
        "groups.csv",
        "predictions.csv",
        "data/manifest.json",
    ):
        checked(PRIOR / key, manifest["files"][key])
    checked(PRIOR / mid / "complete.json", manifest["archive"][mid])
    r, _, _ = replay(PRIOR, mid)
    verify_tables(r)
    return r


def protocol(r: Replay) -> dict:
    mid = r.model
    codes = CODES[mid]
    missing = {s: [c for c in codes if c not in r.data[s]] for s in SIZES}
    return dict(
        base="491c18e159fd71abae27fcc41ae527c59fa5ce86",
        model=mid,
        prior=PRIOR_SHA,
        archive=digest(PRIOR / mid / "complete.json"),
        prior_protocol=r.identity,
        identity=digest(dckv_gpu.BOKS / mid / "identity.json"),
        geometry=read(PRIOR / mid / "protocol.json")["geometry"],
        scripts=hashes(
            "dc_kv_gpu",
            "dckv_archive",
            "dckv_gpu",
            "boks_gpu",
            "boks_archive",
            "tree_replay",
        ),
        control=read(PRIOR / mid / "protocol.json")["parity"],
        roles=dict(zip(ROLES, codes, strict=True)),
        configurations={str(c): coordinates(r, c) for c in codes},
        splits=SIZES,
        fresh=missing,
        forwards=sum(len(v) * SIZES[s] for s, v in missing.items()),
        analysis="Fixed masks. No ranking or fitting on test. Primary descriptive union heldout + new. Original calibration only for exchange panel.",
    )


def complete(mid: str, score: Score) -> None:
    for split in SIZES:
        result = score(split, list(CODES[mid]), "fixed")
        if not np.isfinite(list(result.values())).all():
            raise ValueError("Invalid document aggregate")


def check_archive(root: Path, mid: str) -> tuple[Replay, dict, dict]:
    r = previous(mid)
    original = {s: set(r.data[s]) for s in SIZES}
    spec = protocol(r)
    r.folder = folder = root / mid
    r.identity = _verify(folder / "protocol.json", spec)
    r.origin = {k: "dckv/" + v for k, v in r.origin.items()}
    r.records = []
    r.batches = []
    complete(mid, r.score)
    _verify(folder / "complete.json", dict(protocol=r.identity, records=r.records))
    if sum(b["forwards"] for b in r.batches) != spec["forwards"]:
        raise ValueError("GPU cost mismatch")
    return r, original, spec


@torch.inference_mode()
def run(mid: str, root: Path, heldout: Path, new: Path) -> None:
    print(mid, "checking archived student and measurements", time.ctime(), flush=True)
    prior = previous(mid)
    spec = protocol(prior)
    folder = root / mid
    print(mid, spec["fresh"], spec["forwards"], "new document scores", flush=True)
    if (folder / "complete.json").is_file():
        check_archive(root, mid)
        return
    baseline, _, docs, source = boks_inputs.inputs(mid)
    if (
        source != read(dckv_gpu.BOKS / mid / "identity.json")
        or baseline != prior.masks[0]
    ):
        raise ValueError("Changed W4A16 source, runtime or baseline")
    for s, load, path in (
        ("heldout", boks_data.load, heldout),
        ("new", dckv_data.load, new),
    ):
        docs[s], meta = load(path)
        if meta != prior.docs[s]:
            raise ValueError("Wrong document split")
    for s, n in SIZES.items():
        if len(docs[s]) != n or list(docs[s]) != [d["file"] for d in prior.docs[s]]:
            raise ValueError("Different document count or order")
    sha = _freeze_json(folder / "protocol.json", spec)
    print(mid, "loading W4A16", time.ctime(), flush=True)
    with scoring_model(mid, None, len(baseline)) as model:
        # The existing capture path requires operator warmup. This control is
        # never entered in the measurement archive as an additional sample.
        first = spec["control"]["file"]
        np.testing.assert_array_equal(
            eager(model, docs["calibration"][first], baseline),
            prior.data["calibration"][0][0],
        )
        stage_weights(model)
        print(mid, "1023 control losses matched", time.ctime(), flush=True)
        gpu = Evaluator(folder, sha, model, prior.masks, docs, {})
        gpu.losses = {s: dict(scores) for s, scores in prior.data.items()}
        complete(mid, gpu.request)
        _freeze_json(folder / "complete.json", dict(protocol=sha, records=gpu.records))
    check_archive(root, mid)
    print(mid, "verified", time.ctime(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=CODES)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--heldout", type=Path, default=boks_data.ROOT)
    parser.add_argument("--new", type=Path, default=dckv_data.ROOT)
    args = parser.parse_args()
    run(args.model, args.root, args.heldout, args.new)
