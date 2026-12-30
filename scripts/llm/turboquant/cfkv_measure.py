# SPDX-License-Identifier: BSD-3-Clause
"""Run the frozen two-by-two first-Key intervention. No policy is fitted here."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from cfkv_controls import (
    ENDPOINTS,
    MODELS,
    ROOT,
    SPLITS,
    check_controls,
    hashes,
    prepare,
)
from cfkv_replay import MUTATE, PROBES, replay
from cfkv_stats import HEAD_FEATURES, PATHS, derive
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from jkq_measure import cost, restore, save, start
from projection_scoring import scoring_model

SCRIPTS = (
    "cfkv_measure",
    "cfkv_attention",
    "cfkv_replay",
    "cfkv_stats",
    "local_kv_attention_scores",
)


def protocol(folder: Path) -> dict:
    return dict(
        controls=digest(folder / "controls.json"),
        scripts=hashes(*SCRIPTS),
        paths=list(PATHS),
        probes=list(PROBES),
        mutate=MUTATE,
        features=list(HEAD_FEATURES),
        lambdas=[0, 0.5, 1],
        primary=1,
        base_commit="4092c830d64477a0e6d91a28bab88cd3199df2d9",
        model=folder.name,
        first_k4=MODELS[folder.name][2],
    )


def verify(mid: str, losses: dict, features: dict, original: dict | None) -> None:
    shape = (8, 1023)
    if (
        set(losses) != set(PATHS) | set(derive(losses))
        or any(x.shape != shape or not np.isfinite(x).all() for x in losses.values())
        or any((losses[k] < 0).any() for k in PATHS)
    ):
        raise ValueError("Invalid losses")
    for name, x in derive(losses).items():
        np.testing.assert_array_equal(x, losses[name])
    for path in PATHS:
        np.testing.assert_array_equal(losses[path][:, 0], losses["L00"][:, 0])
    if original is not None:
        for path in ENDPOINTS:
            np.testing.assert_array_equal(original[path], losses[path])
    if set(features) != {"position", "head_variance"} | {
        k + suffix for k in HEAD_FEATURES for suffix in ("", "_mean", "_std", "_max")
    }:
        raise ValueError("Unexpected input to feature table")
    for name, x in features.items():
        expected = (*shape, MODELS[mid][3]) if name in HEAD_FEATURES else shape
        if x.shape != expected or not np.isfinite(x).all():
            raise ValueError(f"Unexpected {name} features")
    np.testing.assert_array_equal(
        features["position"], np.broadcast_to(np.arange(1023), shape)
    )
    np.testing.assert_array_equal(
        features["abs_score_error"], abs(features["score_error"])
    )
    p = features["attention_mass"]
    np.testing.assert_array_equal(p * (1 - p), features["sensitivity"])
    np.testing.assert_array_equal(
        features["head_variance"], features["score_error"].var(-1)
    )
    for k in HEAD_FEATURES:
        for stat in ("mean", "std", "max"):
            np.testing.assert_array_equal(
                features[f"{k}_{stat}"], getattr(features[k], stat)(axis=-1)
            )


def load_split(folder: Path, split: str, original: dict) -> tuple:
    sha = digest(folder / "protocol.json")
    scores, meta = restore(folder, split, sha)
    features, fmeta = restore(folder, split + "_features", sha)
    files = [d["file"] for d in read(folder / "identity.json")["windows"][split]]
    if (
        meta["documents"] != files
        or fmeta["documents"] != files
        or meta["features_sha256"] != digest(folder / (split + "_features.json"))
        or meta["validation_check"] != digest(folder / "probe.json")
    ):
        raise ValueError("Changed document order, checks or features")
    verify(folder.name, scores, features, original.get(split))
    return {**scores, **features}, meta


@torch.inference_mode()
def run(mid: str, root: Path) -> None:
    folder = root / mid
    if (folder / "complete.json").exists():
        raise FileExistsError("Choose a new output directory for another run")
    check_controls(folder, mid)
    print(mid, "rechecking sources", time.ctime(), flush=True)
    plan, ids, identity, original = prepare(mid)
    _freeze_json(folder / "identity.json", identity)
    sha = _freeze_json(folder / "protocol.json", protocol(folder))
    before = time.perf_counter()
    with scoring_model(mid, None, len(plan["bits"])) as model:
        loading = time.perf_counter() - before
        if not (folder / "probe.json").exists():
            first = next(iter(ids["calibration"]))
            print(mid, "starting numerical controls", time.ctime(), flush=True)
            begin = start()
            scores, features = replay(
                model, plan, {first: ids["calibration"][first]}, verify=True
            )
            checks = cost(begin)
            save(
                folder,
                "probe",
                dict(**scores, **features),
                dict(
                    identity=sha,
                    documents=[first],
                    loading_seconds=loading,
                    exact_single_queries=list(PROBES),
                    exact_same_policy=list(ENDPOINTS),
                    exact_prefix_hidden=MUTATE,
                    exact_prefix_losses=MUTATE - 1,
                    exact_prefix_features=MUTATE,
                    **checks,
                ),
            )
            print(mid, "all numerical controls passed", checks, flush=True)
        probe, _ = restore(folder, "probe", sha)
        for split in SPLITS:
            docs = ids[split]
            if not (folder / (split + ".json")).exists():
                print(mid, "starting", split, time.ctime(), flush=True)
                begin = start()
                scores, features = replay(model, plan, docs)
                timing = cost(begin)
                verify(mid, scores, features, original.get(split))
                if split == "calibration":
                    for k, x in {**scores, **features}.items():
                        np.testing.assert_array_equal(probe[k], x[:1])
                fhash = save(
                    folder,
                    split + "_features",
                    features,
                    dict(identity=sha, documents=list(docs)),
                )
                save(
                    folder,
                    split,
                    scores,
                    dict(
                        identity=sha,
                        documents=list(docs),
                        features_sha256=fhash,
                        validation_check=digest(folder / "probe.json"),
                        **timing,
                    ),
                )
            data, meta = load_split(folder, split, original)
            print(
                mid,
                split,
                {
                    k: round(float(np.exp(data[k].mean(dtype=np.float64))), 6)
                    for k in PATHS
                },
                meta["seconds"],
                flush=True,
            )
    manifest = {p.name: digest(p) for p in sorted(folder.glob("*.json"))}
    _freeze_json(folder / "complete.json", dict(model=mid, hashes=manifest))
    print(mid, "complete", time.ctime(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    run(args.model, args.root)
