# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only PGME-KV Phase 1 replay on committed calibration observations."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pgme_inputs as source
import pgme_metrics
import pgme_redundancy
import pgme_transfer
from boks_design import GROUPS
from cross_model_plans import _freeze_json
from dp_placement_report import _export
from pgme_search import MATCHED, METHODS, SINGLES, SIZES, decide


def groups(seq: tuple[int, ...]) -> str:
    return " ".join(f"G{i.bit_length()}" for i in seq)


def names(code: int) -> str:
    return groups(tuple(i for i in SINGLES if code & i))


def final_info(
    mid: str, cal: dict, plans: dict, trial: pgme_metrics.Searches, out: dict
) -> None:
    """After selection, trace the 64-document gate and individual perturbations."""
    for method, paths in trial.items():
        for index, d in enumerate(paths):
            row = plans[d.code]
            out["final_masks"].append(
                dict(
                    model=mid,
                    method=method,
                    option=index,
                    weight=1 / len(paths),
                    candidates=groups(d.candidates),
                    probes=groups(d.probes),
                    code=d.code,
                    selected=names(d.code),
                    **{
                        k: row[k]
                        for k in (
                            "changed_layers",
                            "mask",
                            "H",
                            "M",
                            "L",
                            "k_bits",
                            "v_bits",
                            "cache_bytes",
                            "config_hash",
                        )
                    },
                    evaluations=64 * len(d.reads),
                )
            )
    d = trial["early"][0]
    scores = dict(zip(d.candidates, d.scores, strict=True))
    for j, i in enumerate(SINGLES):
        variations = [
            float((cal[i | p] - cal[p]).mean()) for p in d.probes if i in d.candidates
        ]
        out["final_effects"].append(
            dict(
                model=mid,
                group=names(i),
                layers=" ".join(map(str, GROUPS[mid][j][0])),
                first_layer=min(GROUPS[mid][j][0]),
                single=float((cal[i] - cal[0]).mean()),
                candidate=i in d.candidates,
                probe=i in d.probes,
                probe1=names(d.probes[0]) if variations else "",
                effect1=variations[0] if variations else None,
                probe2=names(d.probes[1]) if variations else "",
                effect2=variations[1] if variations else None,
                score=scores.get(i),
                selected=bool(d.code & i),
            )
        )


def select(
    mid: str, cal: dict, orders: np.ndarray, plans: dict, out: dict
) -> pgme_metrics.Trials:
    grid = {}
    for n in SIZES:
        batch = []
        for seed in range(len(orders)) if n < 64 else [-1]:
            docs = orders[seed, :n] if seed >= 0 else np.arange(64)
            trial = {m: decide(mid, cal, docs, m) for m in METHODS}
            for k in range(6):
                trial[f"count{k}"] = (
                    trial["early"]
                    if k == 2
                    else decide(mid, cal, docs, "early", count=k)
                )
            if trial["count0"][0].code != trial["single"][0].code:
                raise AssertionError("Zero probes must recover Single Effect")
            if len({len(d.reads) for name in MATCHED for d in trial[name]}) != 1:
                raise AssertionError("Unequal Direct and PGME acquisition costs")
            for name, paths in trial.items():
                for k, d in enumerate(paths):
                    out["search_" + mid].append(
                        dict(
                            n=n,
                            seed=seed,
                            method=name,
                            option=k,
                            code=d.code,
                            candidates=groups(d.candidates),
                            probes=groups(d.probes),
                            evaluations=n * len(d.reads),
                            read_codes=" ".join(map(str, d.reads)),
                        )
                    )
            batch.append(trial)
        grid[n] = batch
    final_info(mid, cal, plans, grid[64][0], out)
    return grid


def validate(trials: dict, out: dict) -> None:
    """Post-hoc checks only. Targets and historical selections never enter decide()."""
    for row in source.rows("seed_results.csv"):
        mid, m, n, seed = row["model"], row["method"], int(row["n"]), int(row["seed"])
        if row["cohort"] != "nested" or m not in ("depth", "mean") or n not in SIZES:
            continue
        if int(row["selected"]) != trials[mid][n][seed][m][0].code:
            raise AssertionError("Historical Mean/Depth decision mismatch")
    for mid, codes, targets in [
        ("qwen3_1_7b", (0, 6, 4, 4, 4), (19.0504, 18.9774, 18.8150, 18.8150, 18.8150)),
        (
            "qwen3_4b",
            (0, 10, 10, 34, 34),
            (14.9303, 14.8694, 14.8694, 14.8376, 14.8376),
        ),
    ]:
        for method, code, target in zip(
            ("dp", "mean", "single", "marginal", "early"), codes, targets, strict=True
        ):
            actual = next(
                x
                for x in out["summary"]
                if x["model"] == mid and x["method"] == method and x["n"] == 64
            )
            observed = int(actual["mode"])
            expected_cost = {
                "dp": 0,
                "mean": 2368,
                "single": 576,
                "marginal": 2368,
                "early": 576 if mid == "qwen3_1_7b" else 960,
            }[method]
            out["reproduction"].append(
                dict(
                    model=mid,
                    method=method,
                    code=observed,
                    expected_code=code,
                    test_ppl=actual["test_ppl"],
                    expected_ppl=target,
                    evaluations=actual["evaluations"],
                    expected_cost=expected_cost,
                    matches=bool(
                        code == observed
                        and abs(actual["test_ppl"] - target) <= 0.00005
                        and actual["evaluations"] == expected_cost
                    ),
                )
            )


def run(dst: Path) -> None:
    from pgme_figures import plot

    if dst.resolve().is_relative_to(source.SOURCE.resolve()):
        raise ValueError("Cannot write to the prior experiment")
    orders, plans, files = source.audit()
    cal = source.panel("calibration")
    dst.mkdir(parents=True, exist_ok=True)
    out = defaultdict(list)
    trials = {
        mid: select(mid, cal[mid], orders, plans[mid], out) for mid in source.MODELS
    }
    decided = {}
    for name, table in out.items():
        _export(dst / (name + ".csv"), table)
        decided[name + ".csv"] = source.sha(dst / (name + ".csv"))
    selection = _freeze_json(
        dst / "selection.json",
        dict(
            base=source.BASE,
            archive=source.ARCHIVE,
            inputs={
                k: files[k]
                for k in (
                    "placements.csv",
                    "groups.csv",
                    "documents.csv",
                    "document_nll.csv",
                    "permutations.csv",
                )
            },
            sizes=SIZES,
            methods=METHODS,
            tie_break="Ascending group / code; Greedy only accepts a strict improvement.",
            paths="All 10 unordered pairs equiprobable when triggered. Only the nine initial observations when skipped.",
            seeds="Archive 0..99, canonical -1 for N=64",
            caps=pgme_metrics.CAPS,
            files=decided,
            sources={
                name: source.sha(source.HERE / (name + ".py"))
                for name in (
                    "pgme_inputs",
                    "pgme_search",
                    "pgme_report",
                    "kvcal_predict",
                    "dc_kv_covariance",
                    "boks_design",
                )
            },
        ),
    )
    print("Sealed calibration choices", selection, flush=True)
    test = source.panel("test")
    for mid in source.MODELS:
        pgme_metrics.analyze(mid, trials[mid], test[mid], out)
        pgme_transfer.analyze(mid, cal[mid], test[mid], orders, out)
        pgme_redundancy.analyze(mid, cal[mid], test[mid], orders, out)
    validate(trials, out)
    for key, table in out.items():
        if key + ".csv" not in decided:
            _export(dst / (key + ".csv"), table)
    products = [name + ".csv" for name in out] + plot(dst, out)
    sha = _freeze_json(
        dst / "outputs.json",
        dict(
            selection=selection,
            files={k: source.sha(dst / k) for k in products},
            bootstrap=dict(
                draws=20000, seed=42, unit="paired documents, frozen decisions"
            ),
            sources={
                name: source.sha(source.HERE / (name + ".py"))
                for name in (
                    "pgme_metrics",
                    "pgme_redundancy",
                    "pgme_transfer",
                    "pgme_figures",
                    "kvcal_metrics",
                    "boks_bootstrap",
                )
            },
        ),
    )
    print(
        "Tables",
        len(out),
        "figures",
        len(products) - len(out),
        "results",
        sha,
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=source.OUT)
    run(ap.parse_args().out)
