# SPDX-License-Identifier: BSD-3-Clause
"""Lock calibration decisions and score-independent policies before scoring new windows."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pgme2a_gpu as gpu
import pgme_inputs as prior
from boks_archive import _verify
from cfkv_controls import hashes
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_placement_report import _export
from pgme2a_design import (
    BASE,
    CANDIDATES,
    FRESH,
    MID,
    OUT,
    PAIRS,
    PHASE1,
    PROBES,
    SIZES,
    TARGETS,
    TEST,
    legacy,
)
from pgme2a_search import ALTERNATIVES, METHODS, run

DRAWS = 20_000
SEED = 42


def read_raw(root: Path, split: str, lock: str) -> tuple:
    folder = root / "raw"
    plans = gpu.configurations()
    if split == "calibration":
        names = FRESH
        docs = gpu.calibration_docs()
    else:
        names = TEST
        docs = read(root / "data/manifest.json")["documents"]
    identity = _verify(
        folder / (split + "_protocol.json"), gpu.protocol(plans, split, docs, lock)
    )
    losses, batches, seal = gpu.check_raw(folder, split, docs, identity)
    _verify(folder / (split + "_complete.json"), seal)
    return dict(zip(names, losses, strict=True)), batches, docs


def calibration(root: Path) -> tuple:
    orders, _, _ = prior.audit()
    old = prior.panel("calibration")[MID]
    cal = {legacy(c): v for c, v in old.items()}
    fresh, meta, docs = read_raw(root, "calibration", gpu.kvcal_gpu.MANIFEST_SHA)
    cal.update(
        {name: loss.mean(axis=1, dtype=np.float64) for name, loss in fresh.items()}
    )
    if len(cal) != 49 or any(v.shape != (64,) for v in cal.values()):
        raise ValueError("Incomplete calibration panel")
    return cal, orders, fresh, meta, docs


def samples(cal: dict, orders: np.ndarray, n: int) -> tuple:
    if n not in SIZES or orders.shape != (100, 64):
        raise ValueError("Unexpected calibration experiment")
    idx = orders[:, :n] if n < 64 else np.arange(64)[None, :]
    return run({k: v[idx].mean(axis=1, dtype=np.float64) for k, v in cal.items()})


def selections(cal: dict, orders: np.ndarray) -> tuple:
    trials = {}
    decisions = []
    for n in SIZES:
        trials[n], paths = samples(cal, orders, n)
        for method, batches in paths.items():
            for indices, decision in batches:
                for j, row in enumerate(indices):
                    scores = decision.scores[j].tolist() or [None] * 3
                    decisions.append(
                        dict(
                            n=n,
                            seed=int(row) if n < 64 else -1,
                            method=method,
                            choice=ALTERNATIVES[decision.choice[j]],
                            probes=" ".join(decision.probes),
                            read_keys=" ".join(decision.reads),
                            evaluations=n * len(decision.reads),
                            score1=scores[0],
                            score2=scores[1],
                            score3=scores[2],
                        )
                    )
    if len(decisions) != 401 * (len(METHODS) - 1):
        raise ValueError("Missing selections")
    return trials, decisions


def specification(root: Path, decisions: str) -> dict:
    return dict(
        base=BASE,
        phase1=PHASE1,
        archive=prior.ARCHIVE,
        scripts=hashes(
            "pgme2a_design",
            "pgme2a_data",
            "pgme2a_gpu",
            "pgme2a_search",
            "pgme2a_select",
            "pgme2a_metrics",
            "pgme2a_transfer",
            "pgme2a_diagnostics",
        ),
        calibration=digest(root / "raw/calibration_complete.json"),
        documents=digest(root / "data/manifest.json"),
        orders=digest(prior.SOURCE / "permutations.csv"),
        decisions=decisions,
        candidates=list(CANDIDATES),
        probes=list(PROBES),
        pairs={k: list(v) for k, v in PAIRS.items()},
        methods=list(METHODS),
        test_masks=list(TEST),
        sizes=list(SIZES),
        seed=SEED,
        bootstrap=DRAWS,
        experiment="Phase 2-A / Qwen3-4B. Same three candidates in all trials. No early exit, refitting or second iteration.",
        primary="A+B versus B+C (late), N=64 on the new Test. Compare the same fixed B with A replacing C.",
        secondary="All 100 archived nested prefixes at 8/16/32/48, all 10 pairs. Old Test descriptive only.",
        rule="Stable ascending numeric group order on tied scores, DP or exactly two groups. Probe ties G7,G8,A,B,C.",
        columns={"direct": list(TARGETS), "dp": [], "others": list(CANDIDATES)},
        random="Uniform mixture of all ten independently scored two-probe policies. No fitting on Test.",
        marginal="Eight original backgrounds per target, restricted to the three fixed candidates. The union of required cells has 27 placements.",
        costs="Per-method observed calibration keys only. Direct needs 3 pairs. Harmful reads all 5 probes plus 6 crosses and 4 base observations.",
        inference="Pooled test PPL from expected NLL; paired document bootstrap at fixed selections and independent joint calibration/test resampling with reselection. Three hidden partner cases. No multiple-comparison correction.",
    )


def freeze_test(root: Path) -> str:
    """Recompute from calibration only on resume, refusing any policy change."""
    cal, orders, *_ = calibration(root)
    _, decisions = selections(cal, orders)
    path = root / "decisions.csv"
    _export(path, decisions)
    return _freeze_json(root / "selection.json", specification(root, digest(path)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=OUT)
    print("Locked", freeze_test(ap.parse_args().root))
