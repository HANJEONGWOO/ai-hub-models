# SPDX-License-Identifier: BSD-3-Clause
"""Reconstruct observed HTP compiler work and elapsed intervals without rerunning a graph."""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from compare_cross_model_budgets import read
from cross_model_plans import MODELS
from group_htp_build import CODES
from group_htp_report import EARLY, gpu_scores
from refinement_data import publish


def iso(epoch: float | None) -> str:
    return (
        datetime.fromtimestamp(epoch, timezone.utc).isoformat()
        if epoch is not None
        else ""
    )


def intervals(rows: list[dict]) -> dict:
    """A worker interval can overlap another. The union counts each instant only once."""
    spans = sorted(
        (r["start_epoch_s"], r["finish_epoch_s"])
        for r in rows
        if r["status"] == "compiled"
    )
    if not spans:
        return dict(
            first_start_utc=None,
            last_finish_utc=None,
            elapsed_span_s=0,
            active_union_s=0,
            worker_wall_sum_s=0,
        )
    active = 0.0
    begin, end = spans[0]
    for a, b in spans[1:]:
        if a > end:
            active += end - begin
            begin = a
        end = max(end, b)
    return dict(
        first_start_utc=iso(spans[0][0]),
        last_finish_utc=iso(end),
        elapsed_span_s=end - spans[0][0],
        active_union_s=active + end - begin,
        worker_wall_sum_s=sum(b - a for a, b in spans),
    )


def part_cost(run: Path, item: dict, starts: dict) -> dict:
    part, sig = item["part"], item["signature"]
    job = run / "builds" / f"part{part}_{sig}"
    row = dict(
        model=run.name,
        key=job.name,
        part=part,
        signature=sig,
        owner_plan=item["owner_plan"],
        status="pending",
        historical_equivalent_source="",
        source="",
        start_source="",
        start_utc="",
        finish_utc="",
        start_epoch_s=None,
        finish_epoch_s=None,
        worker_wall_s=None,
        ar1_convert_s=None,
        ar1_quantize_s=None,
        ar128_convert_s=None,
        ar128_quantize_s=None,
        ctxgen_s=None,
        unassigned_wall_s=None,
        extra_attempts=0,
    )
    receipt = job / "verified_part.json"
    if not receipt.exists():
        return row
    source = Path(read(receipt)["source"])
    row["source"] = str(source)
    if not source.is_relative_to(job):
        row["status"] = "archive_reuse"
        row["historical_equivalent_source"] = str(source)
        return row
    historical = job / "historical_equivalent.json"
    if historical.exists():
        row["historical_equivalent_source"] = read(historical)["source"]
    conversion = source / "convert_report.json"
    if str(source) in starts:
        start, start_source = (
            starts[str(source)]["started_epoch_s"],
            "linux_proc_start_ticks",
        )
    else:
        cmd = source / "command.json"
        start, start_source = cmd.stat().st_mtime, "prelaunch_command_file_mtime"
    end = conversion.stat().st_mtime
    if end < start:
        raise ValueError(f"Invalid converter interval in {source}")
    converted_parts = read(conversion)["parts"]
    entry = converted_parts[
        next(k for k in converted_parts if k.startswith(f"part{part}_of_"))
    ]
    row.update(
        status="compiled",
        start_epoch_s=start,
        finish_epoch_s=end,
        start_source=start_source,
        start_utc=iso(start),
        finish_utc=iso(end),
        worker_wall_s=end - start,
        ctxgen_s=entry["context_s"],
        extra_attempts=max(0, len(list(job.glob("**/worker.log"))) - 1),
    )
    for name, graph in entry["graphs"].items():
        seq = "ar1" if name.startswith("token_ar1_") else "ar128"
        row[f"{seq}_convert_s"] = graph["convert_s"]
        row[f"{seq}_quantize_s"] = graph["quantize_s"]
    row["unassigned_wall_s"] = row["worker_wall_s"] - sum(
        row[k]
        for k in (
            "ar1_convert_s",
            "ar1_quantize_s",
            "ar128_convert_s",
            "ar128_quantize_s",
            "ctxgen_s",
        )
    )
    return row


def csv_payload(rows: list[dict]) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def collect(root: Path, partial: bool = False) -> bool:
    starts_file = root / "compiler_start_observations.json"
    starts = read(starts_file) if starts_file.exists() else {}
    all_parts, masks, models = [], [], {}
    ready_times = []
    for label in MODELS:
        run = root / label
        matrix = read(run / "build_matrix.json")
        plans = read(run / "plans.json")
        scores = gpu_scores(label, plans)
        total = {}
        for (role, mask, _), nll_sum in scores.items():
            if role == "validation":
                total[mask] = total.get(mask, 0.0) + nll_sum
        gpu_winner = min(total, key=lambda mask: (total[mask], mask != EARLY, mask))
        parts = [part_cost(run, row, starts) for row in matrix["jobs"]]
        by_key = {p["key"]: p for p in parts}
        sizes = {row["part"]: len(row["signature"]) for row in parts}
        for mask, plan in plans.items():
            bits = iter(plan["bits"])
            keys = [
                f"part{i}_" + "".join(CODES[tuple(next(bits))] for _ in range(sizes[i]))
                for i in sorted(sizes)
            ]
            if next(bits, None) is not None:
                raise ValueError("Incomplete model partition mapping")
            used = [by_key[key] for key in keys]
            ready = run / "bundles" / mask / "convert_report.json"
            if ready.exists():
                ready_times.append(ready.stat().st_mtime)
            masks.append(
                dict(
                    model=label,
                    mask=mask,
                    config_hash=plan["config_hash"],
                    gpu_validation_candidate=mask in total,
                    gpu_validation_winner=mask == gpu_winner,
                    embedding_reused=1,
                    fresh_transformer_parts=" ".join(
                        p["key"] for p in used if p["status"] == "compiled"
                    ),
                    archived_transformer_parts=" ".join(
                        p["key"] for p in used if p["status"] == "archive_reuse"
                    ),
                    observed_rebuilds_with_verified_historical_equivalent=" ".join(
                        p["key"]
                        for p in used
                        if p["status"] == "compiled"
                        and p["historical_equivalent_source"]
                    ),
                    pending_transformer_parts=" ".join(
                        p["key"] for p in used if p["status"] == "pending"
                    ),
                    bundle_ready_utc=iso(ready.stat().st_mtime)
                    if ready.exists()
                    else "",
                    **intervals(used),
                )
            )
        all_parts.extend(parts)
        models[label] = dict(
            total_masks=len(plans),
            gpu_winner=gpu_winner,
            gpu_candidates=len(total),
            unique_transformer_parts=len(parts),
            compiled_parts=sum(p["status"] == "compiled" for p in parts),
            reused_transformer_parts=sum(p["status"] == "archive_reuse" for p in parts),
            embedding_reused=1,
            **intervals(parts),
        )
    complete = all(p["status"] != "pending" for p in all_parts) and len(
        ready_times
    ) == len(masks)
    if not complete and not partial:
        return False
    dest = root / ("compiler_cost" if complete else "compiler_cost_partial")
    observed = intervals(all_parts)
    first = min(
        (p["start_epoch_s"] for p in all_parts if p["status"] == "compiled"),
        default=None,
    )
    summary = dict(
        complete=complete,
        models=models,
        all_models=observed,
        ready_bundles=len(ready_times),
        first_compile_to_last_published_bundle_s=max(ready_times) - first
        if first is not None and ready_times
        else None,
        extra_attempts=sum(p["extra_attempts"] for p in all_parts),
        interpretation="Per-mask intervals describe its actual constituent compiles within the shared multi-model queue. "
        "A dedicated single-bundle run was not timed. Worker-wall sums measure aggregate converter occupation, not CPU time. "
        "Reused archived contexts contribute zero new compiler calls. Input validation, cache-equivalence checks, device staging, "
        "GPU selection and on-device inference are outside per-part compiler timings. Unassigned wall includes graph surgery, DLC/CTX inspection and process overhead. "
        "If extra attempts are reported, component timings cover successful attempts; elapsed campaign span includes overlaps and intervening gaps.",
    )
    dest.mkdir(parents=True, exist_ok=True)
    for name, payload in (
        ("partitions.csv", csv_payload(all_parts)),
        ("deployments.csv", csv_payload(masks)),
        ("summary.json", (json.dumps(summary, indent=2) + "\n").encode()),
    ):
        path = dest / name
        if complete:
            publish(path, payload)
        else:
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(payload)
            tmp.replace(path)
    print(dest, "ready", len(ready_times), "of", len(masks), flush=True)
    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument(
        "--partial", action="store_true", help="Publish a snapshot of completed work."
    )
    args = parser.parse_args()
    while not collect(args.root.resolve(), args.partial):
        if not args.wait:
            break
        time.sleep(60)
