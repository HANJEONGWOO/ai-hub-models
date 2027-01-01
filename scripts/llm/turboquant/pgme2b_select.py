# SPDX-License-Identifier: BSD-3-Clause
"""Freeze the search and audit mask coverage before any new GPU observation."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pgme_inputs as prior
from adjacent_kv_inputs import checked
from boks_archive import _verify
from cfkv_controls import hashes
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_placement_report import _export
from pgme2a_design import MID, PHASE1, TEST, legacy
from pgme2a_design import OUT as PREVIOUS
from pgme2b_search import METHODS, PRIMARY, SENSITIVITY, SIZES, bootstrap, selections
from pgme_search import CODES

BASE = "a63a8b5822de595b682baa2ee66cdb8b7927b276"
OUT = prior.HERE / "experiments/pgme_kv_phase2b"
PHASE2A = "4e4552792e42515024006fa8aaf1a6d36ed6c61f8a64b38dc65f62c88d6c5847"
FRESH = (3, 12, 18, 24, 96, 130, 160)
EXISTING = tuple(c for c in CODES if legacy(c) in TEST)
FILES = ("decisions", "coverage", "reproduction")


def calibration() -> tuple:
    """Archive identity checks do not supply test scores to search."""
    orders, plans, _ = prior.audit()
    for folder, expected in ((prior.OUT, PHASE1), (PREVIOUS, PHASE2A)):
        checked(folder / "outputs.json", expected)
        archive = read(folder / "outputs.json")
        for key, sha in archive["files"].items():
            checked(folder / key, sha)
    history = read(prior.SOURCE / "outputs.json")["archives"][MID]
    for key, sha in history.items():
        checked(prior.SOURCE / MID / (key + ".json"), sha)
    checked(PREVIOUS / "selection.json", read(PREVIOUS / "outputs.json")["selection"])
    checked(
        PREVIOUS / "data/manifest.json", read(PREVIOUS / "selection.json")["documents"]
    )
    if len(EXISTING) != 7 or set(EXISTING).intersection(FRESH):
        raise ValueError("Reused mask would be measured twice")
    cal = prior.panel("calibration")[MID]
    return cal, orders, plans[MID]


def preflight(cal: dict, orders: np.ndarray, trials: dict) -> dict:
    """Targets below are checks only. No rounding or target enters the selector."""
    with (prior.OUT / f"search_{MID}.csv").open() as f:
        history = {
            (int(d["n"]), int(d["seed"]), d["method"]): d
            for d in csv.DictReader(f)
            if d["method"] in METHODS
        }
    decisions, coverage, reproduction = [], [], []
    # Fixed order Early, Gate, LCB.
    counts = {32: (35, 39, 63), 48: (50, 61, 79), 64: (1, 1, 1)}
    costs = {
        32: (399.36, 478.08, 478.08),
        48: (616.32, 720.0, 720.0),
        64: (960.0, 960.0, 960.0),
    }
    cv = {32: (-0.001975, -0.002447, -0.002842), 48: (-0.001776, -0.002508, -0.003153)}
    for n in SIZES:
        idx = orders[:, :n] if n < 64 else np.arange(64)[None, :]
        vector = bootstrap(cal, idx)
        for method, paths in trials[n].items():
            codes = [d.code for d in paths]
            if method in METHODS and not np.array_equal(codes, vector[method]):
                raise ValueError(
                    f"Bootstrap disagrees with individual search {n} {method}"
                )
            for j, d in enumerate(paths):
                seed = j if n < 64 else -1
                row = dict(
                    n=n,
                    seed=seed,
                    method=method,
                    code=d.code,
                    candidates=" ".join(f"G{i.bit_length()}" for i in d.candidates),
                    probes=" ".join(f"G{i.bit_length()}" for i in d.probes),
                    evaluations=n * len(d.reads),
                    read_codes=" ".join(map(str, d.reads)),
                    scores=" ".join(map(str, d.scores)),
                )
                if method not in (*SENSITIVITY, "gate", "lcb"):
                    old = history[n, seed, method]
                    if any(str(row[k]) != old[k] for k in row if k != "scores"):
                        raise ValueError(
                            f"Phase 1 decision mismatch {n} {seed} {method}"
                        )
                decisions.append(row)
            if method in SENSITIVITY:
                continue
            miss = set(codes) - set(EXISTING)
            coverage.append(
                dict(
                    n=n,
                    method=method,
                    new_comparison=method in PRIMARY,
                    selected=" ".join(map(str, sorted(set(codes)))),
                    missing_before=" ".join(map(str, sorted(miss))),
                    missing_after=" ".join(map(str, sorted(miss - set(FRESH)))),
                    supported_after=sum(c in (*EXISTING, *FRESH) for c in codes),
                    trials=len(codes),
                )
            )
            if method not in PRIMARY[1:]:
                continue
            k = PRIMARY[1:].index(method)
            price = float(np.mean([n * len(d.reads) for d in paths]))
            delta = (
                float(
                    np.mean(
                        [
                            (cal[c][x] - cal[0][x]).mean()
                            for c, x in zip(codes, orders[:, n:], strict=True)
                        ]
                    )
                )
                if n < 64
                else None
            )
            target = cv[n][k] if n < 64 else None
            matches = (
                counts[n][k] == codes.count(34)
                and abs(price - costs[n][k]) < 1e-10
                and (delta is None or round(delta, 6) == target)
            )
            reproduction.append(
                dict(
                    n=n,
                    method=method,
                    code34=codes.count(34),
                    expected_code34=counts[n][k],
                    evaluations=price,
                    expected_cost=costs[n][k],
                    cv_delta_nll=delta,
                    expected_cv=target,
                    matches=matches,
                )
            )
    return dict(decisions=decisions, coverage=coverage, reproduction=reproduction)


def freeze(root: Path, tables: dict) -> str:
    need = {d["code"] for d in tables["decisions"] if d["method"] in PRIMARY}
    missing = sorted(need - set(EXISTING))
    root.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        _export(root / (name + ".csv"), tables[name])
    if missing != list(FRESH) or not all(x["matches"] for x in tables["reproduction"]):
        raise ValueError(
            "Preflight mismatch. Check coverage and reproduction CSV before scoring."
        )
    return _freeze_json(
        root / "selection.json",
        dict(
            base=BASE,
            model=MID,
            phase1=PHASE1,
            phase2a=PHASE2A,
            archive=prior.ARCHIVE,
            docs=digest(PREVIOUS / "data/manifest.json"),
            orders=digest(prior.SOURCE / "permutations.csv"),
            scripts=hashes(
                "pgme2b_select",
                "pgme2b_search",
                "pgme_search",
                "pgme_inputs",
                "pgme2a_design",
                "boks_design",
            ),
            files={n + ".csv": digest(root / (n + ".csv")) for n in FILES},
            methods=list(METHODS),
            primary=list(PRIMARY),
            calibration_only=list(SENSITIVITY),
            sizes=list(SIZES),
            existing=list(EXISTING),
            new_codes=missing,
            requested=sorted(need),
            limit=224,
            bootstrap=20000,
            test_seed=42,
            calibration_seed=43,
            scope="Both tests retrospective. New test for four primary methods only. Joint resampling on complete old panel only.",
            rule="lambda=1. Trigger if >=3 negative bounds. Mean or LCB top three. Probe earliest two remaining groups. Keep min(2, count(mu<0)) by mean conditional score; ties by group ID.",
            analysis="Primary contrast LCB vs Gate, same costs per permutation. Use paired document bootstrap. No extrapolation of incomplete panels. No repeat search.",
        ),
    )


def prepare(root: Path) -> str:
    cal, orders, _ = calibration()
    return freeze(root, preflight(cal, orders, selections(cal, orders)))


def verify(root: Path) -> str:
    if not (root / "selection.json").is_file():
        raise ValueError("Run pgme2b_select.py before any GPU job")
    with TemporaryDirectory() as tmp:
        prepare(Path(tmp))
        record = read(Path(tmp) / "selection.json")
    for filename, sha in record["files"].items():
        checked(root / filename, sha)
    return _verify(root / "selection.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    root = parser.parse_args().root
    print("Preflight", prepare(root))
    print("New Test codes", read(root / "selection.json")["new_codes"])
