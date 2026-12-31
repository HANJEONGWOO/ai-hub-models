# SPDX-License-Identifier: BSD-3-Clause
"""DCKV Phase 1. Preserve the BOKS model, CUDA scorer, mask IDs and old scores."""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from pathlib import Path

import boks_data
import boks_inputs
import numpy as np
import torch
from adjacent_kv_inputs import checked
from boks_archive import Replay
from boks_gpu import Evaluator, forward
from cfkv_controls import hashes
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dckv_search import EXPECTED, evaluate, plan, search
from projection_scoring import scoring_model
from tree_replay import eager, stage_weights

BOKS = boks_inputs.OUT
ROOT = boks_inputs.ROOT.parent / "dckv_20261231"
OUT = BOKS.parent / "dckv_phase1"
PRIOR_SHA = "fffcfe2d66208408ccd5e3661e5b89ed3f82685fe14dc350d89d5d4e32991045"
HELD = {"qwen3_1_7b": 20.8006, "qwen3_4b": 16.3457}


def previous(mid: str) -> tuple[Replay, dict]:
    outputs = BOKS / "outputs.json"
    checked(outputs, PRIOR_SHA)
    checked(BOKS / mid / "complete.json", read(outputs)["archive"][mid])
    old = Replay(BOKS, mid)
    result = old.verify()
    missing = sorted(set(plan(mid)["measure"]) - old.data["calibration"].keys())
    if missing != EXPECTED[mid]:
        raise ValueError(f"Unexpected calibration misses {missing}")
    for split, ppl in (("test", boks_inputs.TARGET[mid][3]), ("heldout", HELD[mid])):
        actual = math.exp(float(old.data[split][0].mean(dtype=np.float64)))
        if round(actual, 4) != ppl:
            raise ValueError(f"Incorrect {split} baseline {actual}")
    return old, result


def protocol(old: Replay) -> dict:
    mid = old.model
    return dict(
        base="021eb1d1ed06b61c5336f3df2702e9df7274a55f",
        model=mid,
        previous_outputs=PRIOR_SHA,
        previous_complete=digest(old.folder / "complete.json"),
        previous_protocol=old.identity,
        cache=digest(old.folder / "cache.json"),
        previous_identity=digest(old.folder / "identity.json"),
        scripts=hashes(
            "dckv_gpu",
            "dckv_search",
            "boks_archive",
            "boks_gpu",
            "boks_inputs",
            "boks_data",
            "jkq_measure",
        ),
        protocol=plan(mid),
        missing=EXPECTED[mid],
        geometry=read(old.folder / "protocol.json")["geometry"],
        parity=read(old.folder / "parity.json"),
        representative="baseline and four other lowest minima across late codes; all late bits off",
        additional="lowest corrected score excluding just the five logical anchors",
        flat="baseline plus five lowest predictions excluding baseline",
        selection="minimum observed validation mean token NLL; lower unsigned code breaks ties",
        test="only unique codes from frozen A through I",
        rounds=1,
    )


def test_protocol(sha: str, manifest: Path) -> dict:
    from dckv_data import MANIFEST_SHA256

    return dict(
        selection=sha,
        manifest=checked(manifest, MANIFEST_SHA256),
        scripts=hashes("dckv_data", "rqcal_data", "boks_data"),
    )


def windows(wins: dict, new: list[dict]) -> dict:
    all_docs = {**wins, "new": new}
    if len(new) != 32 or any(
        len({d[key] for group in all_docs.values() for d in group}) != 88
        for key in ("document_sha256", "tokens_sha256", "canonical_title")
    ):
        raise ValueError("DCKV input overlap")
    return all_docs


@torch.inference_mode()
def run(mid: str, root: Path, heldout: Path) -> None:
    print(mid, "checking all BOKS batches", time.ctime(), flush=True)
    folder = root / mid
    old, result = previous(mid)
    baseline, _, docs, source = boks_inputs.inputs(mid)
    if source != read(old.folder / "identity.json") or baseline != old.masks[0]:
        raise ValueError("W4A16 runtime, documents or masks changed")
    docs["heldout"], meta = boks_data.load(heldout)
    if meta != old.docs["heldout"]:
        raise ValueError("BOKS window mismatch")
    info = protocol(old)
    print(
        mid,
        "calibration misses",
        info["missing"],
        "loading model",
        time.ctime(),
        flush=True,
    )
    with scoring_model(mid, None, len(baseline)) as model:
        first = info["parity"]["file"]
        ids = docs["calibration"][first]
        direct = eager(model, ids, baseline)
        stage_weights(model)
        replay = forward(model, old.masks, {first: ids}, [0])[0, 0]
        np.testing.assert_array_equal(direct, replay)
        if (
            hashlib.sha256(replay.tobytes()).hexdigest()
            != info["parity"]["loss_sha256"]
        ):
            raise ValueError("Live token losses disagree with verified BOKS control")
        print(mid, "exact parity", first, time.ctime(), flush=True)
        sha = _freeze_json(folder / "protocol.json", info)
        gpu = Evaluator(folder, sha, model, old.masks, docs, {})
        gpu.losses = {s: dict(values) for s, values in old.data.items()}
        choice = search(mid, gpu.request)
        winner = {**result["winner"], **choice["winner"]}
        choice_sha = _freeze_json(
            folder / "selection.json", dict(protocol=sha, dckv=choice, winner=winner)
        )
        print(mid, "validation winners frozen", winner, flush=True)
        from dckv_data import load

        docs["new"], new = load(root / "data")
        windows(old.docs, new)
        test_sha = _freeze_json(
            folder / "test_protocol.json",
            test_protocol(choice_sha, root / "data" / "manifest.json"),
        )
        evaluate(winner, gpu.request)
        _freeze_json(
            folder / "complete.json",
            dict(
                protocol=sha, selection=choice_sha, test=test_sha, records=gpu.records
            ),
        )
    print(mid, "complete", time.ctime(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=EXPECTED)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--boks-data", type=Path, default=boks_data.ROOT)
    args = parser.parse_args()
    run(args.model, args.root, args.boks_data)
