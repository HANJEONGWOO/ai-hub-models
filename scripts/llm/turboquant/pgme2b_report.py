# SPDX-License-Identifier: BSD-3-Clause
"""Validate the original panels, score the sealed searches and publish Phase 2-B."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pgme2a_select
import pgme2b_diagnostics
import pgme2b_gpu
import pgme2b_metrics
import pgme2b_select as select
import pgme_inputs as prior
from cfkv_controls import hashes
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_placement_report import _export
from pgme2a_design import MID, legacy
from pgme2b_search import METHODS, PRIMARY, SIZES, selections
from pgme_search import CODES


def previous() -> tuple:
    """Read all seven new-Test masks from the Phase 2-A token archive."""
    folder = select.PREVIOUS
    lock = read(folder / "outputs.json")["selection"]
    raw, _, docs = pgme2a_select.read_raw(folder, "test", lock)
    values = {c: raw[legacy(c)] for c in select.EXISTING}
    compare = {
        (d["file"], d["placement"]): d
        for d in _rows(folder / "document_nll.csv")
        if d["split"] == "new"
    }
    if len(compare) != 224:
        raise ValueError("Incorrect Phase 2-A Test coverage")
    for code, loss in values.items():
        for j, d in enumerate(docs):
            saved = compare[d["file"], legacy(code)]
            if any(
                saved[k] != d[k] for k in ("document_sha256", "tokens_sha256")
            ) or float(saved["nll_sum"]) != loss[j].sum(dtype=np.float64):
                raise ValueError("Inconsistent Phase 2-A token scores")
    return values, docs


def _rows(path: Path) -> list:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def combine(saved: dict, extra: dict, docs: list, newdocs: list) -> dict:
    if (
        docs != newdocs
        or len(docs) != 32
        or set(saved) != set(select.EXISTING)
        or set(extra) != set(select.FRESH)
        or set(saved) & set(extra)
    ):
        raise ValueError("Mismatched Phase 2-A and Phase 2-B documents or masks")
    values = {}
    for code, x in (saved | extra).items():
        if x.shape != (32, 1023) or not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError("Invalid Test token scores")
        values[code] = x.mean(axis=1, dtype=np.float64)
    return values


def inventory(
    tests: dict,
    cal: dict,
    docs: list,
    tokens: dict,
    plans: dict,
    batches: list,
    out: dict,
) -> None:
    old = [row for row in prior.rows("documents.csv") if row["model"] == MID]
    for k in ("tokens_sha256", "document_sha256"):
        if len({d[k] for d in old + docs}) != 128:
            raise ValueError("Documents overlap")
    for code in CODES:
        out["placements"].append(
            dict(
                **plans[code],
                new_source=(
                    "phase2a"
                    if code in select.EXISTING
                    else "phase2b"
                    if code in select.FRESH
                    else "unmeasured"
                ),
            )
        )
    for split, panel in (
        ("calibration", cal),
        ("old", tests["old"]),
        ("new", tests["new"]),
    ):
        # Count each observed mask/document cell once, regardless of resampling.
        fresh = 0 if split != "new" else 32 * len(select.FRESH)
        full = sum(len(v) for v in panel.values())
        out["reuse"].append(
            dict(
                split=split,
                placements=len(panel),
                cells=full,
                reused=full - fresh,
                fresh=fresh,
                reused_rate=(full - fresh) / full,
            )
        )
    # Historical losses stay in their original archives. Export the joined
    # 14-mask table with exact document IDs and the new 224 cells identified.
    for code in sorted(tokens):
        for j, d in enumerate(docs):
            nll = tests["new"][code][j]
            out["document_nll"].append(
                dict(
                    split="new",
                    source="phase2b" if code in select.FRESH else "phase2a",
                    number=j,
                    file=d["file"],
                    document_sha256=d["document_sha256"],
                    tokens_sha256=d["tokens_sha256"],
                    code=code,
                    groups=plans[code]["groups"],
                    config_hash=plans[code]["config_hash"],
                    scored_tokens=1023,
                    nll_sum=tokens[code][j].sum(dtype=np.float64),
                    nll=nll,
                    ppl=math.exp(nll),
                )
            )
    for b in batches:
        out["gpu_batches"].append(
            dict(
                label=b["label"],
                evaluations=len(b["placements"]) * len(b["documents"]),
                **{
                    k: b[k]
                    for k in ("seconds", "peak_bytes", "reserved_bytes", "sha256")
                },
            )
        )
    jobs = out["gpu_batches"]
    if len(jobs) != 4 or sum(x["evaluations"] for x in jobs) != 224:
        raise ValueError("Incomplete GPU scoring or evaluation budget exceeded")
    out["gpu_cost"].append(
        dict(
            evaluations=224,
            scored_tokens=224 * 1023,
            seconds=sum(x["seconds"] for x in jobs),
            peak_bytes=max(x["peak_bytes"] for x in jobs),
            reserved_bytes=max(x["reserved_bytes"] for x in jobs),
        )
    )


def transitions(
    cal: dict, orders: np.ndarray, tests: dict, trials: dict, out: dict
) -> None:
    """Attribute the matched-cost gap to measured choices, never to unseen masks."""
    for n in SIZES:
        pairs = list(zip(trials[n]["gate"], trials[n]["lcb"], strict=True))
        # Changing the top three may also change the two earliest remaining
        # groups. Separate this descriptive check from the primary estimate.
        for same in (True, False):
            subset = [(g, l) for g, l in pairs if (g.probes == l.probes) == same]
            if any(
                g.code != l.code and set(g.candidates) == set(l.candidates)
                for g, l in subset
            ):
                raise ValueError("Only candidate order changed but not the set")
            out["policy_changes"].append(
                dict(
                    n=n,
                    same_probes=same,
                    orders=len(subset),
                    different_candidates=sum(
                        set(g.candidates) != set(l.candidates) for g, l in subset
                    ),
                    different_choice=sum(g.code != l.code for g, l in subset),
                )
            )
        for split in ("old", "new", "cv") if n < 64 else ("old", "new"):
            changes = defaultdict(list)
            for j, (gate, lcb) in enumerate(pairs):
                if split == "cv":
                    suffix = orders[j, n:]
                    diff = (cal[lcb.code][suffix] - cal[gate.code][suffix]).mean()
                else:
                    diff = (tests[split][lcb.code] - tests[split][gate.code]).mean()
                changes[gate.code, lcb.code].append(diff)
            for (a, b), values in sorted(changes.items()):
                out["transitions"].append(
                    dict(
                        split=split,
                        n=n,
                        gate=a,
                        lcb=b,
                        count=len(values),
                        orders=len(pairs),
                        mean_delta_nll=np.mean(values),
                        weighted_delta_nll=sum(values) / len(pairs),
                    )
                )
            if split == "cv":
                q = {r["method"]: r["cv_nll"] for r in out["cv"] if r["n"] == n}
            else:
                q = {
                    r["method"]: r["test_nll"]
                    for r in out["summary"]
                    if r["n"] == n and r["split"] == split
                }
            if split != "cv":
                # Descriptive post-selection check only. Keep every document
                # in the primary comparison, including influential windows.
                diffs = np.mean(
                    [tests[split][b.code] - tests[split][a.code] for a, b in pairs],
                    axis=0,
                )
                for j, delta in enumerate(diffs):
                    out["leave_one_out"].append(
                        dict(
                            split=split,
                            n=n,
                            number=j,
                            delta_nll=delta,
                            remaining_delta_nll=(diffs.sum() - delta)
                            / (len(diffs) - 1),
                        )
                    )
            actual = sum(sum(x) for x in changes.values()) / len(pairs)
            if abs(q["lcb"] - q["gate"] - actual) > 1e-12:
                raise ValueError("Inconsistent code transitions")


def validate(out: dict) -> None:
    """Cross-check the old 37-mask results without using them in selection."""
    rows = {(r["split"], r["n"], r["method"]): r for r in out["summary"]}
    if len(rows) != len(SIZES) * (len(METHODS) + len(PRIMARY)):
        raise ValueError("Missing a primary or retrospective result")
    archive = {
        (int(v["n"]), v["method"]): v
        for v in _rows(prior.OUT / "summary.csv")
        if v["model"] == MID
    }
    for n in SIZES:
        for m in METHODS:
            if m in ("lcb", "gate"):
                continue
            row = rows["old", n, m]
            source = archive[n, m]
            for k in (
                "test_nll",
                "test_ppl",
                "worse_dp",
                "evaluations",
                "mean_path_ppl",
                "mode_rate",
            ):
                if not math.isclose(
                    float(source[k]), row[k], abs_tol=1e-12, rel_tol=1e-12
                ):
                    raise ValueError(f"Phase 1 mismatch {n} {m} {k}")
            out["baseline_check"].append(
                dict(
                    n=n,
                    method=m,
                    old_ppl=source["test_ppl"],
                    replay_ppl=row["test_ppl"],
                    old_evaluations=source["evaluations"],
                    replay_evaluations=row["evaluations"],
                    matches=True,
                )
            )
    for r in out["regret"]:
        if (
            abs(
                sum(
                    r[k]
                    for k in ("k_loss", "candidate_loss", "stop_loss", "ranking_loss")
                )
                - r["regret"]
            )
            > 1e-12
        ):
            raise ValueError("Non-additive regret accounting")
    for r in out["stability"]:
        row = rows["old", r["n"], r["method"]]
        if (
            row["code34_rate"] != r["code34_rate"]
            or row["same_choice_rate"] != r["same_choice"]
        ):
            raise ValueError("Inconsistent stability")
    for r in out["document_delta"]:
        if r["split"] == "new" and r["method"] not in PRIMARY:
            raise ValueError("Unplanned test analysis")


def run(root: Path, dst: Path) -> str:
    if any(
        dst.resolve().is_relative_to(p.resolve())
        for p in (prior.SOURCE, prior.OUT, select.PREVIOUS, root / "raw")
    ):
        raise ValueError("Do not write into previous results or raw data")
    # read_raw verifies that CPU decisions can be reproduced byte for byte.
    fresh, batches, docs = pgme2b_gpu.read_raw(root)
    cal, orders, plans = select.calibration()
    trials = selections(cal, orders)
    saved, previous_docs = previous()
    tests = {
        "old": prior.panel("test")[MID],
        "new": combine(saved, fresh, previous_docs, docs),
    }
    out: dict = defaultdict(list)
    inventory(tests, cal, docs, saved | fresh, plans, batches, out)
    pgme2b_metrics.analyze(cal, orders, tests, trials, out)
    pgme2b_diagnostics.analyze(cal, orders, tests, trials, out)
    transitions(cal, orders, tests, trials, out)
    validate(out)
    dst.mkdir(parents=True, exist_ok=True)
    for name, rows in out.items():
        if name in select.FILES:
            raise ValueError("Output would replace preflight records")
        _export(dst / (name + ".csv"), rows)
    from pgme2b_figures import plot

    products = [name + ".csv" for name in out] + plot(dst, out)
    return _freeze_json(
        dst / "outputs.json",
        dict(
            base=select.BASE,
            selection=digest(root / "selection.json"),
            raw={
                p.name: digest(p)
                for p in sorted((root / "raw").iterdir())
                if p.suffix in (".npz", ".json")
            },
            scripts=hashes(
                "pgme2b_gpu",
                "pgme2b_metrics",
                "pgme2b_diagnostics",
                "pgme2b_report",
                "pgme2b_figures",
                "pgme2a_metrics",
                "kvcal_metrics",
                "kvcal_policy",
                "pgme_figures",
                "boks_figures",
                "dckv_figures",
            ),
            files={name: digest(dst / name) for name in products},
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=select.OUT)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    print("Verified Phase 2-B", run(args.root, args.out or args.root))
