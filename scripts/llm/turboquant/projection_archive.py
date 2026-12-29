# SPDX-License-Identifier: BSD-3-Clause
"""Publish immutable GPU results and rebuild the DP masks from document sums."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from dp_placement_report import MODELS, _export
from dp_sweep_evaluate import raw_path, verify_score
from kv_plot_utils import rows
from projection_plans import METHODS, RUN, STATES, archived, assign, relative_error
from projection_score_inputs import historical
from refinement_data import publish


def calibration(folder: Path) -> dict:
    mid = folder.name
    record = read(folder / "calibration.json")
    raw = read(folder / "calibration_sums.json")
    grids = read(folder / "plans.json")
    if (
        set(grids) != set(METHODS)
        or record["model"] != mid
        or record["states"] != [list(b) for b in STATES]
        or record["reference_projection_max_abs"] != 0
        or len(set(raw["documents"])) != 8
        or sorted(raw["documents"]) != sorted(record["tokens"])
        or raw["columns"] != ["energy", "K4/V2", "K4/V4", "K8/V4"]
    ):
        raise ValueError(f"Inconsistent measurements at {mid}")
    for name in ("calibration_sums.json", "plans.json", "errors.csv"):
        checked(folder / name, record["files"][name])
    errors = rows(folder / "errors.csv")
    n = len(record["layers"])
    if len(errors) != n * 3:
        raise ValueError("Wrong number of layer scores")
    for method in METHODS:
        values = np.asarray(raw[method])
        if assign(relative_error(values)) != grids[method]:
            raise ValueError("DP masks differ from the saved local errors")
        pooled = values.sum(axis=0)
        for row in errors:
            i, j = int(row["layer"]), STATES.index((int(row["k"]), int(row["v"])))
            if (
                float(row[method + "_sse"]) != pooled[i, j + 1]
                or float(row[method + "_energy"]) != pooled[i, 0]
            ):
                raise ValueError(f"Unverified score {mid}/{i}/{j}")
    a, p = record["attention"], record["projection"]
    return dict(
        model=mid,
        layers=n,
        budgets=n // 3 + 1,
        order=",".join(record["order"]),
        kv_bytes=grids["attention"]["h00"]["cache_bytes"],
        attention_seconds=a["elapsed_s"],
        projection_seconds=p["elapsed_s"],
        extra_seconds=p["elapsed_s"] - a["elapsed_s"],
        extra_pct=100 * (p["elapsed_s"] / a["elapsed_s"] - 1),
        **{
            m + "_" + k: record[m][k]
            for m in METHODS
            for k in ("peak_allocated_bytes", "peak_reserved_bytes")
        },
    )


def verify_originals(folder: Path) -> None:
    """Reconcile the local files with original archives before publication."""
    mid = folder.name
    docs, pre, base = archived(mid)
    raw = read(folder / "calibration_sums.json")
    measured = read(folder / "calibration.json")
    if (
        list(docs) != raw["documents"]
        or base != read(folder / "plans.json")["attention"]
        or measured["tokens"]
        != {k: hashlib.sha256(a.tobytes()).hexdigest() for k, a in docs.items()}
    ):
        raise ValueError("Calibration windows or reference masks changed")
    np.testing.assert_allclose(raw["attention"], pre, rtol=1e-12, atol=0)
    identity = digest(folder / "scoring_identity.json")
    _, _, _, cache, _ = historical(mid)
    for row in rows(folder / "document_nll.csv"):
        group, sha, f = row["split"], row["config_hash"], row["file"]
        if row["source"] == "new":
            src = raw_path(folder, group, sha, f)
            checked(src, row["raw_sha256"])
            score = read(src)
            verify_score(
                score,
                dict(
                    evaluation=identity,
                    split=group,
                    config_hash=sha,
                    file=f,
                    tokens_sha256=row["tokens_sha256"],
                    selection_sha256=digest(folder / "selection.json")
                    if group == "test"
                    else None,
                ),
            )
        else:
            score = cache[group, sha, f]
            if (
                score["raw_sha256"] != row["raw_sha256"]
                or row["source"] != score["source"]
            ):
                raise ValueError("Historical source mismatch")
        if score["nll_sum"] != float(row["nll_sum"]):
            raise ValueError("NLL mismatch")


def scoring(folder: Path) -> dict:
    mid = folder.name
    run = read(folder / "scoring.json")
    identity = read(folder / "scoring_identity.json")
    checked(folder / "scoring_identity.json", run["identity"])
    checked(folder / "plans.json", identity["plans_sha256"])
    for name in ("selection.json", "document_nll.csv"):
        checked(folder / name, run["outputs"][name])
    docs = rows(folder / "document_nll.csv")
    witness = run["witness"]
    unique = {}
    for row in docs:
        sha, f, split = row["config_hash"], row["file"], row["split"]
        if row["tokens_sha256"] != identity["tokens"][split][f]:
            raise ValueError("Document token mismatch")
        value = (row["source"], row["raw_sha256"], float(row["nll_sum"]))
        if unique.setdefault((split, sha, f), value) != value:
            raise ValueError("Identical masks received different scores")
    if (
        unique["validation", witness["config_hash"], witness["file"]][2]
        != witness["nll_sum"]
    ):
        raise ValueError("K4/V4 validation replay did not match")
    result = dict(
        model=mid,
        unique_masks=run["unique_masks"],
        peak_allocated_bytes=run["peak_allocated_bytes"],
        peak_reserved_bytes=run["peak_reserved_bytes"],
    )
    for group in ("validation", "test"):
        new = sum(k[0] == group and row[0] == "new" for k, row in unique.items())
        reused = sum(k[0] == group and row[0] != "new" for k, row in unique.items())
        if new + reused != 8 * run["unique_masks"] or reused != run[group]["reused"]:
            raise ValueError("Invalid cache totals")
        result.update(
            {
                group + "_new": new,
                group + "_reused": reused,
                group + "_seconds": run[group]["seconds"],
            }
        )
    return result


def archive(root: Path, output: Path, *, verify_sources: bool = True) -> None:
    times, counts, errors, documents = [], [], [], []
    for mid in MODELS:
        src = root / mid
        times.append(calibration(src))
        counts.append(scoring(src))
        if verify_sources:
            verify_originals(src)
        for name in (
            "calibration.json",
            "calibration_sums.json",
            "errors.csv",
            "plans.json",
            "document_nll.csv",
            "scoring_identity.json",
            "scoring.json",
            "selection.json",
        ):
            publish(output / mid / name, (src / name).read_bytes())
        errors.extend(dict(model=mid, **row) for row in rows(src / "errors.csv"))
        documents.extend(rows(src / "document_nll.csv"))
    if (
        len(errors) != 480
        or len(documents) != 1824
        or sum(row["budgets"] for row in times) != 57
    ):
        raise ValueError("Incomplete five-model run")
    for name, values in (
        ("calibration", times),
        ("execution", counts),
        ("errors", errors),
        ("document_nll", documents),
    ):
        _export(output / (name + ".csv"), values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--archived-only",
        action="store_true",
        help="Rebuild from archived records without the original GPU workspace.",
    )
    args = parser.parse_args()
    archive(args.root, args.output, verify_sources=not args.archived_only)
