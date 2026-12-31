# SPDX-License-Identifier: BSD-3-Clause
"""Authenticate W4A16 sources, archived zero-gain NLL and DP+CTF placements."""

from __future__ import annotations

import hashlib

import numpy as np
from adjacent_kv_inputs import checked
from cfkv_controls import MODELS, SPLITS
from compare_cross_model_budgets import digest, read
from dp_placement_inputs import ARCHIVE
from jkq_measure import restore
from rqcal_prefix import PRIOR, checked_old, previous

ROOT = ARCHIVE / "boks_20261231"
OUT = PRIOR.parent / "boks_phase1"
RQ = PRIOR.parent / "requantization_calibration_gpu"
TARGET = {"qwen3_1_7b": (9, 1, 18, 19.3136), "qwen3_4b": (10, 6, 20, 16.8220)}


def frozen(mid: str) -> tuple:
    folder = RQ / mid
    manifest = read(folder / "complete.json")["hashes"]
    for f, sha in manifest.items():
        checked(folder / f, sha)
    identity = read(folder / "identity.json")
    checked(PRIOR / mid / "complete.json", identity["cfkv"])
    for f, sha in read(PRIOR / mid / "complete.json")["hashes"].items():
        checked(PRIOR / mid / f, sha)
    mask = "".join(
        {(8, 4): "H", (4, 4): "M", (4, 2): "L"}[tuple(x)]
        for x in identity["plan"]["bits"]
    )
    if (
        len(mask) != MODELS[mid][0]
        or tuple(mask.count(c) for c in "HML") != TARGET[mid][:3]
    ):
        raise ValueError("Unexpected DP mask")
    prior = {}
    for split in SPLITS:
        data, meta = restore(folder, "baseline_" + split, manifest["identity.json"])
        files = [d["file"] for d in identity["windows"][split]]
        if files != meta["documents"][:8] or len(files) != 8:
            raise ValueError("Changed archive order")
        nll = data["loss"][:8]
        np.testing.assert_array_equal(nll, previous(mid, split))
        prior[split] = dict(zip(files, nll, strict=True))
    test = math_ppl(prior["test"])
    if round(test, 4) != TARGET[mid][3] or test != identity["baseline_ppl"]:
        raise ValueError("Archived baseline changed")
    return mask, prior, identity


def math_ppl(scores: dict) -> float:
    return float(np.exp(np.stack(list(scores.values())).mean(dtype=np.float64)))


def inputs(mid: str) -> tuple:
    mask, prior, identity = frozen(mid)
    plan, ids, source = checked_old(mid)
    if identity != source or plan != identity["plan"]:
        raise ValueError("Different W4A16 model, plan, script or GPU settings")
    for s in SPLITS:
        if list(ids[s]) != list(prior[s]):
            raise ValueError("Order mismatch")
        for win, t in zip(identity["windows"][s], ids[s].values(), strict=True):
            if hashlib.sha256(t.tobytes()).hexdigest() != win["tokens_sha256"]:
                raise ValueError("Input hash mismatch")
    return mask, prior, ids, dict(identity, archive=digest(RQ / mid / "complete.json"))


if __name__ == "__main__":
    for model in TARGET:
        baseline, archived, _, _ = inputs(model)
        print(model, baseline, {s: math_ppl(archived[s]) for s in SPLITS}, flush=True)
