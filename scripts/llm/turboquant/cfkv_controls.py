# SPDX-License-Identifier: BSD-3-Clause
"""Reproduce both frozen JKQ endpoints before any cross-history diagnoses."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import jkq_replay
import numpy as np
import torch
from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_placement_inputs import ARCHIVE, OUT
from jkq_inputs import inputs, validate_runtime
from jkq_measure import cost, restore, save, start
from projection_scoring import authenticate, scoring_model

ROOT = ARCHIVE / "cfkv_20261230"
JKQ = OUT.parent / "joint_key_quantization_gpu"
MODELS = {"qwen3_1_7b": (28, 19, 8, 16), "qwen3_4b": (36, 26, 2, 32)}
ENDPOINTS = {"L00": "baseline", "L11": "oracle1"}
SPLITS = ("calibration", "validation", "test")


def hashes(*modules: str) -> dict:
    return {m: digest(Path(__file__).with_name(m + ".py")) for m in modules}


def archive(mid: str) -> tuple[dict, dict]:
    src = JKQ / mid
    manifest = read(src / "complete.json")
    for name, sha in manifest["hashes"].items():
        checked(src / name, sha)
    previous = read(src / "identity.json")
    n, k4, first, _ = MODELS[mid]
    bits = previous["plan"]["bits"]
    k4ids = [i for i, (k, v) in enumerate(bits) if k == 4]
    if (
        manifest["model"] != mid
        or previous["model"] != mid
        or previous["scripts"] != hashes(*previous["scripts"])
        or (len(bits), len(k4ids), k4ids[0]) != (n, k4, first)
        or len({d["document_sha256"] for s in SPLITS for d in previous["windows"][s]})
        != 24
    ):
        raise ValueError("Changed JKQ scoring source, model, layers or split")
    original = {}
    for split in SPLITS[1:]:
        data, meta = restore(src, split, manifest["hashes"]["identity.json"])
        if meta["documents"] != [d["file"] for d in previous["windows"][split]]:
            raise ValueError("JKQ document order changed")
        original[split] = {k: data[m] for k, m in ENDPOINTS.items()}
    return previous, original


def prepare(mid: str) -> tuple:
    previous, original = archive(mid)
    plan, ids, info = inputs(mid)
    auth = authenticate(mid)
    validate_runtime(mid, auth)
    info.update(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        runtime=auth,
    )
    if (
        torch.backends.cuda.matmul.allow_tf32
        or any(previous[k] != v for k, v in info.items())
        or any(list(ids[s]) != [d["file"] for d in info["windows"][s]] for s in SPLITS)
    ):
        raise ValueError("W4A16 runtime, DP+CTF mask or document order changed")
    info.update(
        jkq=digest(JKQ / mid / "complete.json"), scripts=hashes("cfkv_controls")
    )
    return plan, ids, info, original


def check_controls(folder: Path, mid: str) -> dict:
    previous, original = archive(mid)
    identity = read(folder / "identity.json")
    if (
        identity["jkq"] != digest(JKQ / mid / "complete.json")
        or identity["scripts"] != hashes("cfkv_controls")
        or any(identity[k] != previous[k] for k in identity.keys() - {"jkq", "scripts"})
    ):
        raise ValueError("Control identity differs from the archived JKQ experiment")
    ref, meta = restore(folder, "controls", digest(folder / "identity.json"))
    for s in SPLITS[1:]:
        for label in ENDPOINTS:
            np.testing.assert_array_equal(ref[s + "_" + label], original[s][label])
    return meta


@torch.inference_mode()
def run(mid: str, root: Path) -> None:
    folder = root / mid
    print(mid, "checking frozen W4A16 + WikiText-2 sources", flush=True)
    plan, ids, identity, original = prepare(mid)
    sha = _freeze_json(folder / "identity.json", identity)
    if not (folder / "controls.json").exists():
        data, times = {}, {}
        # Limit the existing JKQ evaluator to its two original controls.
        with (
            scoring_model(mid, None, len(plan["bits"])) as model,
            patch.object(jkq_replay, "METHODS", tuple(ENDPOINTS.values())),
        ):
            for s in SPLITS[1:]:
                begin = start()
                raw, samples = jkq_replay.score(
                    model, plan, ids[s], {i: {} for i in range(len(plan["bits"]))}, True
                )
                times[s] = cost(begin)
                del samples
                for label, m in ENDPOINTS.items():
                    np.testing.assert_array_equal(raw[m], original[s][label])
                    data[s + "_" + label] = raw[m]
                    print(
                        mid,
                        s,
                        label,
                        "exact",
                        np.exp(raw[m].mean(dtype=np.float64)),
                        times[s],
                        flush=True,
                    )
        save(folder, "controls", data, dict(identity=sha, times=times))
    check_controls(folder, mid)
    print(mid, "verified JKQ validation/test, both endpoints", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    run(args.model, args.root)
