# SPDX-License-Identifier: BSD-3-Clause
"""Rebuild every table and chart from sealed token losses, without W4A16 loading."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pgme2a_diagnostics
import pgme2a_figures
import pgme2a_gpu as gpu
import pgme2a_metrics
import pgme2a_select as select
import pgme2a_transfer
import pgme_inputs as prior
from boks_archive import _verify
from cfkv_controls import hashes
from compare_cross_model_budgets import digest
from cross_model_plans import _freeze_json
from dp_placement_report import _export
from pgme2a_design import BASE, EDITS, FRESH, MID, OUT, TEST, legacy
from pgme2a_search import ALTERNATIVES


def gpu_stats(split: str, meta: list, out: dict) -> None:
    for batch in meta:
        n = len(batch["documents"]) * len(batch["placements"])
        out["gpu_batches"].append(
            dict(
                split=split,
                label=batch["label"],
                evaluations=n,
                **{
                    k: batch[k]
                    for k in ("seconds", "peak_bytes", "reserved_bytes", "sha256")
                },
            )
        )
    rows = [r for r in out["gpu_batches"] if r["split"] == split]
    out["gpu_cost"].append(
        dict(
            split=split,
            evaluations=sum(r["evaluations"] for r in rows),
            seconds=sum(r["seconds"] for r in rows),
            peak_bytes=max(r["peak_bytes"] for r in rows),
            reserved_bytes=max(r["reserved_bytes"] for r in rows),
        )
    )


def inputs(root: Path, dst: Path, out: dict) -> tuple:
    cal, orders, losses, meta, docs = select.calibration(root)
    trials, decisions = select.selections(cal, orders)
    # Recompute the choices from the original calibration inputs before reading test losses.
    _export(dst / "decisions.csv", decisions)
    sha = digest(dst / "decisions.csv")
    if digest(root / "decisions.csv") != sha:
        raise ValueError("Replay changed calibration decisions")
    lock = _verify(root / "selection.json", select.specification(root, sha))
    new, batches, newdocs = select.read_raw(root, "test", lock)
    gpu_stats("calibration", meta, out)
    gpu_stats("new", batches, out)
    used = {k for row in decisions for k in row["read_keys"].split()}
    if len(used) != 39 or not set(FRESH) <= used:
        raise ValueError("Missing trial cells")
    olddocs = [
        r
        for r in prior.rows("documents.csv")
        if r["split"] == "test" and r["model"] == MID
    ]
    for k in ("document_sha256", "tokens_sha256"):
        if len({d[k] for d in docs + olddocs + newdocs}) != 128:
            raise ValueError("Overlapping documents")
    tests = {
        "old": {
            legacy(c): v
            for c, v in prior.panel("test")[MID].items()
            if legacy(c) in TEST
        },
        "new": {k: a.mean(axis=1, dtype=np.float64) for k, a in new.items()},
    }
    configs = gpu.configurations()
    for key, row in configs.items():
        mask = row["mask"]
        out["placements"].append(
            dict(
                placement=key,
                **row,
                H=mask.count("H"),
                M=mask.count("M"),
                L=mask.count("L"),
                k_bits=4 + 4 * mask.count("H") / 36,
                v_bits=4 - 2 * mask.count("L") / 36,
                calibration_used=key in used,
                new_test=key in TEST,
            )
        )
    for key, (indices, before, after) in EDITS.items():
        out["groups"].append(
            dict(
                group=key,
                layers=" ".join(map(str, indices)),
                before=before,
                after=after,
                first=min(indices),
                last=max(indices),
            )
        )
    archives = {
        (r["split"], r["file"], legacy(int(r["code"]))): float(r["nll_sum"])
        for r in prior.rows("document_nll.csv")
        if r["model"] == MID
    }
    for split, panel, records, raw in [
        ("calibration", cal, docs, losses),
        ("old", tests["old"], olddocs, {}),
        ("new", tests["new"], newdocs, new),
    ]:
        for j, d in enumerate(records):
            for name, x in panel.items():
                if name in raw:
                    total = raw[name][j].sum(dtype=np.float64)
                    origin = (
                        "test" if split == "new" else "calibration"
                    ) + f"_{j // 8:02d}"
                else:
                    total = archives[
                        "test" if split == "old" else split, d["file"], name
                    ]
                    origin = "archive"
                if total / 1023 != x[j]:
                    raise ValueError("Incorrect document NLL")
                out["document_nll"].append(
                    dict(
                        split=split,
                        number=j,
                        file=d["file"],
                        placement=name,
                        source=origin,
                        document_sha256=d["document_sha256"],
                        tokens_sha256=d["tokens_sha256"],
                        scored_tokens=1023,
                        nll_sum=total,
                        nll=x[j],
                        ppl=math.exp(x[j]),
                    )
                )
        new_count = len(raw) * len(records)
        accessed = (len(used) if split == "calibration" else len(panel)) * len(records)
        out["reuse"].append(
            dict(
                split=split,
                panel=len(panel) * len(records),
                accessed=accessed,
                new=new_count,
                reused=accessed - new_count,
                reused_rate=(accessed - new_count) / accessed,
            )
        )
    if sum(r["source"] != "archive" for r in out["document_nll"]) != 992:
        raise ValueError("Expected 992 new observations")
    return cal, orders, trials, decisions, tests, lock


def analyze(
    cal: dict, orders: np.ndarray, trials: dict, decisions: list, tests: dict, out: dict
) -> None:
    pgme2a_metrics.analyze(cal, tests, trials, decisions, out)
    pgme2a_diagnostics.analyze(cal, tests, out)
    pgme2a_transfer.analyze(cal, tests, orders, out)
    for row in out["probe_effects"]:
        if row["final"] != ALTERNATIVES[trials[64][row["method"]][0, 0]]:
            raise AssertionError("Diagnostic decision mismatch")
    for split, panel in tests.items():
        # Within-document contrasts for the pre-specified primary comparison.
        for k in ("A+B", "early", "original", "late", "single", "direct", "marginal"):
            best = ALTERNATIVES[trials[64][k][0, 0]]
            for ref in ("DP", ALTERNATIVES[trials[64]["late"][0, 0]]):
                for j, v in enumerate(panel[best] - panel[ref]):
                    out["document_delta"].append(
                        dict(
                            split=split,
                            method=k,
                            placement=best,
                            reference=ref,
                            number=j,
                            delta_nll=v,
                        )
                    )


def run(root: Path, dst: Path) -> None:
    if dst.resolve().is_relative_to(
        prior.SOURCE.resolve()
    ) or dst.resolve().is_relative_to(prior.OUT.resolve()):
        raise ValueError("Cannot write to historical experiments")
    dst.mkdir(parents=True, exist_ok=True)
    out = defaultdict(list)
    cal, orders, trials, decisions, tests, lock = inputs(root, dst, out)
    analyze(cal, orders, trials, decisions, tests, out)
    for k, v in out.items():
        _export(dst / (k + ".csv"), v)
    products = ["decisions.csv", *(k + ".csv" for k in out)]
    for module in (pgme2a_figures, pgme2a_diagnostics, pgme2a_transfer):
        products.extend(module.plot(dst, out))
    sha = _freeze_json(
        dst / "outputs.json",
        dict(
            base=BASE,
            selection=lock,
            raw={
                p.name: digest(p)
                for p in sorted((root / "raw").iterdir())
                if p.suffix in (".npz", ".json")
            },
            sources=hashes(
                "pgme2a_report",
                "pgme2a_figures",
                "kvcal_metrics",
                "pgme_figures",
                "pgme_redundancy",
            ),
            files={k: digest(dst / k) for k in products},
        ),
    )
    print(
        "Verified", len(decisions), "choices and", len(products), "tables/figures", sha
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out or args.root)
