# SPDX-License-Identifier: BSD-3-Clause
"""Seal all candidate scores and choices on calibration before permitting Test."""

from __future__ import annotations

import argparse
from pathlib import Path

import kvcal_adaptive
import kvcal_depth
import kvcal_gpu as gpu
import kvcal_predict
import numpy as np
from boks_archive import _verify
from cfkv_controls import hashes
from compare_cross_model_budgets import digest
from cross_model_plans import _freeze_json
from jkq_measure import restore, save
from kvcal_data import ROOT

SEEDS = 100
PREDICTORS = ("mean", "paired_se", "depth", "residual_025", "residual_100", "dacs")
ADAPTIVE = ("uniform", "depth", "variance", "hybrid")
FAMILIES = {"predict": PREDICTORS, "allocate": ADAPTIVE}
COHORTS = ("nested", "legacy")
BOOT_SEED = 42
RESAMPLES = 20000


def permutations() -> np.ndarray:
    return np.stack(
        [np.random.default_rng(seed).permutation(64) for seed in range(SEEDS)]
    )


def specification() -> dict:
    return dict(
        scripts=hashes(
            "kvcal_policy",
            "kvcal_metrics",
            "kvcal_predict",
            "kvcal_adaptive",
            "kvcal_depth",
            "dc_kv_covariance",
            "boks_design",
        ),
        document_order="PCG64, seeds 0..99, each permutation of 64. Nested prefixes. 64 once in canonical order. Historical 8 separately.",
        count=SEEDS,
        sizes=list(gpu.SIZES),
        models=list(gpu.MODELS),
        codes=gpu.CODES,
        predictors=list(PREDICTORS),
        allocation=list(ADAPTIVE),
        pilot=2,
        baseline=0,
        depth_rmse=kvcal_depth.TARGET_RMSE,
        residual_weights=[0.25, 1.0],
        score="Minimize predicted delta from code 0. Break exact ties in ascending code order.",
        ranking="Pearson, Spearman, Kendall tau-b. Top-k overlap/k, and inclusion of test best. Post-hoc oracle over 37 codes.",
        budget="37*N including paired baseline and pilot cells. DACS is a sequential acquisition simulation.",
        primary="Mean NLL with pooled test PPL (exp of mean NLL). Regret in nats vs retrospective best. Also report arithmetic mean of per-seed PPL.",
        bootstrap=dict(
            draws=RESAMPLES,
            seed=BOOT_SEED,
            unit="paired test documents, fixed calibration decisions; resample oracle for regret",
        ),
    )


def calibration(root: Path, mid: str, identity: str) -> np.ndarray:
    """Access only previous calibration and ten new calibration checkpoints."""
    folder = root / mid
    prior = gpu.source(mid)
    manifest = root / "data/manifest.json"
    spec = gpu.protocol(prior, manifest)
    if identity != _verify(folder / "protocol.json", spec):
        raise ValueError("Wrong calibration identity")
    original = np.stack([prior.data["calibration"][c] for c in gpu.CODES])
    blocks = [original]
    records = []
    for job in gpu.batches(spec, manifest):
        if job["split"] != "calibration":
            continue
        block, _ = gpu.validate(folder, job, identity)
        blocks.append(block)
        records.append(
            dict(label=job["label"], sha256=digest(folder / (job["label"] + ".json")))
        )
    _verify(folder / "calibration.json", dict(identity=identity, records=records))
    result = np.concatenate(blocks, axis=1)
    if result.shape != (37, 64, 1023):
        raise ValueError("Incomplete calibration")
    return result.mean(axis=-1, dtype=np.float64)


def trials() -> list[tuple[int, int]]:
    # -1 denotes the order-independent census. -2 denotes the original 8.
    return [(s, n) for s in range(SEEDS) for n in gpu.SIZES[:-1]] + [(-1, 64), (-2, 8)]


def decisions(mid: str, cal: np.ndarray) -> dict:
    """One fixed score and document-count vector per trial and method."""
    if cal.shape != (37, 64) or not np.isfinite(cal).all():
        raise ValueError("Only calibration is accepted")
    grid = trials()
    out = {
        k: dict(
            scores=np.empty((len(grid), len(v), 37)),
            counts=np.empty((len(grid), len(v), 37), dtype=np.uint8),
        )
        for k, v in FAMILIES.items()
    }
    orders = permutations()
    for nrow, (seed, n) in enumerate(grid):
        if seed < 0 or n == 2:
            matrix = cal[:, orders[seed]] if seed >= 0 else cal[:, :n]
            adaptive = kvcal_adaptive.allocate_all(mid, gpu.CODES, matrix)
            budget = (n,) if seed < 0 else gpu.SIZES[:-1]
            dacs = kvcal_predict.dacs(mid, gpu.CODES, matrix, budgets=budget)
        pred = kvcal_predict.predict(mid, gpu.CODES, matrix[:, :n])
        plans = {name: (x, np.full(37, n)) for name, x in pred.items()}
        plans["dacs"] = dacs[n]
        alloc = adaptive[n]
        np.testing.assert_allclose(
            pred["mean"], alloc["uniform"][0], rtol=0, atol=1e-13
        )
        for family, methods in FAMILIES.items():
            for j, m in enumerate(methods):
                scores, counts = (plans if family == "predict" else alloc)[m]
                if (
                    counts.min() < 2
                    or counts.max() > matrix.shape[1]
                    or counts.sum() != 37 * n
                    or counts.max() != counts[0]
                    or not np.isfinite(scores).all()
                    or scores[0] != 0
                ):
                    raise ValueError("Invalid calibration budget or estimates")
                out[family]["scores"][nrow, j] = scores
                out[family]["counts"][nrow, j] = counts
    for arrays in out.values():
        arrays["selected"] = np.asarray(gpu.CODES, dtype=np.uint8)[
            arrays["scores"].argmin(axis=-1)
        ]
    return out


def freeze(root: Path, mid: str, identity: str) -> str:
    folder = root / mid
    policy = _freeze_json(root / "policy.json", specification())
    sha = _freeze_json(
        folder / "decision_protocol.json",
        dict(
            policy=policy,
            protocol=identity,
            calibration=digest(folder / "calibration.json"),
        ),
    )
    if not (folder / "selection.json").exists():
        print("Sealing calibration decisions", mid, flush=True)
        d = decisions(mid, calibration(root, mid, identity))
        for family, arrays in d.items():
            save(
                folder,
                family,
                arrays,
                dict(
                    identity=sha,
                    methods=list(FAMILIES[family]),
                    trials=[list(t) for t in trials()],
                ),
            )
    files = {}
    for name, methods in FAMILIES.items():
        arrays, meta = restore(folder, name, sha)
        if (
            meta["methods"] != list(methods)
            or meta["trials"] != [list(t) for t in trials()]
            or arrays["scores"].shape != (len(trials()), len(methods), 37)
        ):
            raise ValueError("Unexpected decision grid")
        files[name] = digest(folder / (name + ".json"))
    return _freeze_json(folder / "selection.json", dict(protocol=sha, files=files))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    print(_freeze_json(args.root / "policy.json", specification()))
