# SPDX-License-Identifier: BSD-3-Clause
"""Verify frozen GPU records and report the held-out KV calibration results."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import kvcal_data as data
import kvcal_depth
import kvcal_gpu as gpu
import kvcal_metrics
import kvcal_policy as policy
import numpy as np
from adjacent_kv_inputs import checked
from boks_archive import _verify
from boks_design import GROUPS
from cfkv_controls import hashes
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_placement_report import _export
from jkq_measure import restore
from refinement_data import publish

POLICY_SHA = "dabdead30ce69243ef1be3f78949f8ea35ac0572e44881b6b9fef7d578966aea"


def placements(mid: str, spec: dict, out: dict) -> None:
    for k, (layers, a, b) in enumerate(GROUPS[mid]):
        out["groups"].append(
            dict(
                model=mid,
                group=f"G{k + 1}",
                code=1 << k,
                layers=" ".join(map(str, layers)),
                depth=min(layers),
                before=a,
                after=b,
            )
        )
    masks = spec["configurations"]
    for c in gpu.CODES:
        plan = masks[str(c)]
        changed = [
            i
            for i, (a, b) in enumerate(
                zip(masks["0"]["mask"], plan["mask"], strict=True)
            )
            if a != b
        ]
        out["placements"].append(
            dict(
                model=mid,
                **plan,
                depth=min(changed, default=None),
                changed_layers=" ".join(map(str, changed)),
            )
        )


def record_documents(
    mid: str, split: str, docs: list, loss: np.ndarray, origin: list, out: dict
) -> None:
    if loss.shape != (37, len(docs), 1023) or len(docs) != len(origin):
        raise ValueError("Incomplete scores")
    sums = loss.sum(axis=-1, dtype=np.float64)
    for j, (doc, batch) in enumerate(zip(docs, origin, strict=True)):
        for i, c in enumerate(gpu.CODES):
            x = sums[i, j] / 1023
            out["document_nll"].append(
                dict(
                    model=mid,
                    split=split,
                    file=doc["file"],
                    code=c,
                    batch=batch,
                    scored_tokens=1023,
                    nll_sum=sums[i, j],
                    nll=x,
                    ppl=math.exp(x),
                )
            )


def read_decisions(
    folder: Path, identity: str, cal: np.ndarray, verify: bool
) -> tuple[dict, str]:
    sha = _verify(
        folder / "decision_protocol.json",
        dict(
            policy=POLICY_SHA,
            protocol=identity,
            calibration=digest(folder / "calibration.json"),
        ),
    )
    saved, files = {}, {}
    for family, methods in policy.FAMILIES.items():
        arrays, meta = restore(folder, family, sha)
        if meta["trials"] != [list(t) for t in policy.trials()] or meta[
            "methods"
        ] != list(methods):
            raise ValueError("Wrong trial order")
        saved[family] = arrays
        files[family] = digest(folder / (family + ".json"))
    seal = _verify(folder / "selection.json", dict(protocol=sha, files=files))
    if verify:
        # Replay calibration policies without any new model inference.
        recalculated = policy.decisions(folder.name, cal)
        for family, values in recalculated.items():
            for key, arr in values.items():
                np.testing.assert_array_equal(arr, saved[family][key])
    return saved, seal


def assemble(root: Path, mid: str, out: dict, verify: bool) -> tuple[dict, list[str]]:
    folder = root / mid
    manifest = root / "data/manifest.json"
    r = gpu.source(mid)
    spec = gpu.protocol(r, manifest)
    sha = _verify(folder / "protocol.json", spec)
    placements(mid, spec, out)
    docs = read(manifest)["documents"]
    meta = spec["reused"] + docs
    for i, item in enumerate(meta):
        out["documents"].append(
            dict(
                model=mid,
                split="calibration" if i < 64 else "test",
                number=i if i < 64 else i - 64,
                **{
                    k: item[k]
                    for k in (
                        "file",
                        "title",
                        "offset",
                        "document_sha256",
                        "tokens_sha256",
                        "scored_tokens",
                    )
                },
            )
        )
    original = np.stack([r.data["calibration"][c] for c in gpu.CODES])
    chunks = {"calibration": [original], "test": []}
    labels = {"calibration": ["reused"] * 8, "test": []}
    records = []
    files = [
        "protocol.json",
        "calibration.json",
        "decision_protocol.json",
        "selection.json",
        "complete.json",
    ]
    for family in policy.FAMILIES:
        files.extend([family + ".json", family + ".npz"])
    for i, job in enumerate(gpu.batches(spec, manifest)):
        if i == 10:
            _verify(folder / "calibration.json", dict(identity=sha, records=records))
            cal = np.concatenate(chunks["calibration"], axis=1).mean(
                axis=2, dtype=np.float64
            )
            frozen, test_id = read_decisions(folder, sha, cal, verify)
        part = job["split"]
        loss, batch = gpu.validate(
            folder, job, sha if part == "calibration" else test_id
        )
        name = job["label"]
        chunks[part].append(loss)
        labels[part].extend([name] * loss.shape[1])
        records.append(dict(label=name, sha256=digest(folder / (name + ".json"))))
        files.extend([name + ".json", name + ".npz"])
        out["batches"].append(
            dict(
                model=mid,
                batch=name,
                split=part,
                pilot=i == 0,
                documents=loss.shape[1],
                evaluations=37 * loss.shape[1],
                **{
                    k: batch[k]
                    for k in ("seconds", "peak_bytes", "reserved_bytes", "sha256")
                },
            )
        )
    _verify(folder / "complete.json", dict(identity=sha, test=test_id, records=records))
    for split, items in [("calibration", meta[:64]), ("test", meta[64:])]:
        panel = np.concatenate(chunks[split], axis=1)
        record_documents(mid, split, items, panel, labels[split], out)
        runs = [b for b in out["batches"] if b["model"] == mid and b["split"] == split]
        requested = len(items) * len(gpu.CODES)
        reused = 296 if split == "calibration" else 0
        fresh = sum(b["evaluations"] for b in runs)
        if fresh + reused != requested:
            raise ValueError("Accounting mismatch")
        out["search_cost"].append(
            dict(
                model=mid,
                split=split,
                codes=37,
                documents=len(items),
                requested=requested,
                reused=reused,
                new=fresh,
                pilot_evaluations=74 if reused else 0,
                pilot_seconds=runs[0]["seconds"] if reused else None,
                pilot_forecast_total_seconds=runs[0]["seconds"] * 44
                if reused
                else None,
                seconds=sum(b["seconds"] for b in runs),
                peak_bytes=max(b["peak_bytes"] for b in runs),
                reserved_bytes=max(b["reserved_bytes"] for b in runs),
                cache_bytes=r.cache["0"]["cache_bytes"],
            )
        )
    test = np.concatenate(chunks["test"], axis=1).mean(axis=2, dtype=np.float64)
    kvcal_metrics.evaluate(mid, frozen, test, out)
    kvcal_depth.analyze(mid, gpu.CODES, cal, test, policy.permutations(), out)
    for col, c in enumerate(gpu.CODES):
        for cohort, arr in [("legacy", cal[:, :8]), ("full", cal)]:
            avg = arr.mean(axis=1)
            out["calibration_panel"].append(
                dict(
                    model=mid,
                    cohort=cohort,
                    code=c,
                    documents=arr.shape[1],
                    nll=avg[col],
                    delta_nll=avg[col] - avg[0],
                    ppl=np.exp(avg[col]),
                    rank=avg.argsort(kind="stable").argsort()[col] + 1,
                )
            )
    print("Verified", mid, sha, test_id, flush=True)
    return dict(
        protocol=sha, selection=test_id, complete=digest(folder / "complete.json")
    ), files


def report(root: Path, dst: Path, verify: bool) -> None:
    from kvcal_figures import plot

    if root.resolve() == dst.resolve():
        raise ValueError("Choose a separate output directory")
    dst.mkdir(exist_ok=True, parents=True)
    checked(root / "data/manifest.json", gpu.MANIFEST_SHA)
    checked(root / "policy.json", POLICY_SHA)
    _verify(root / "policy.json", policy.specification())
    out = defaultdict(list)
    archives = {}
    raw = ["data/manifest.json", "policy.json"]
    for mid in gpu.MODELS:
        archives[mid], paths = assemble(root, mid, out, verify)
        raw.extend(mid + "/" + name for name in paths)
    for path in raw:
        publish(dst / path, (root / path).read_bytes())
    for seed, order in enumerate(policy.permutations()):
        out["permutations"].append(dict(seed=seed, order=" ".join(map(str, order))))
    for label, table in out.items():
        _export(dst / (label + ".csv"), table)
    products = [name + ".csv" for name in out] + plot(dst, out)
    _freeze_json(
        dst / "outputs.json",
        dict(
            archives=archives,
            sources=dict(
                prior=gpu.ARCHIVE_SHA, manifest=gpu.MANIFEST_SHA, policy=POLICY_SHA
            ),
            scripts=hashes("kvcal_report", "kvcal_figures"),
            files={f: digest(dst / f) for f in products},
        ),
    )
    print(
        "Report",
        len(out),
        "tables",
        len(products) - len(out),
        "figures",
        digest(dst / "outputs.json"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=data.ROOT)
    ap.add_argument("--out", type=Path, default=data.OUT)
    ap.add_argument(
        "--replay-decisions",
        action="store_true",
        help="Recompute all 100 CPU trials and compare the sealed decisions and counts exactly.",
    )
    args = ap.parse_args()
    report(args.root, args.out, args.replay_decisions)
