# SPDX-License-Identifier: BSD-3-Clause
"""Freeze token losses, sparse pair designs and full-model A/B/C/D comparisons."""

from __future__ import annotations

import argparse
import hashlib
import io
import math
import time
from pathlib import Path

import numpy as np
import torch
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_placement_inputs import ARCHIVE, TOOLS
from dp_placement_report import MODELS, _export
from dp_sweep_search import _simulate
from kv_plot_utils import rows
from projection_plans import archived
from projection_score_inputs import historical
from projection_scoring import authenticate, scoring_model
from refinement_data import publish
from tree_costs import design, matrices, optimize, pairs, singles
from tree_replay import eager, stage_weights, sweep
from tree_report import CTF, PRIOR, TIERS, collect

ROOT = ARCHIVE / "tree_dp_20261229"


def checkpoint(
    folder: Path,
    phase: str,
    identity: str,
    model: object,
    documents: dict,
    keys: list,
    batch: int,
) -> tuple:
    """Cache complete batches atomically, including original token losses for B."""
    results = {}
    records = []
    for j in range(0, len(keys), batch):
        todo = keys[j : j + batch]
        raw = folder / "raw" / f"{phase}_{j:04d}.npz"
        meta = raw.with_suffix(".json")
        if not meta.exists():
            print(phase, j, len(keys), "starting", time.ctime(), flush=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            before = time.monotonic()
            output = dict(sweep(model, documents, todo))
            if set(output) != set(todo):
                raise ValueError("Incomplete replay results")
            values = np.stack([output[k] for k in todo])
            if phase != "single":
                values = values.astype(np.float64).sum(axis=1)
            payload = io.BytesIO()
            np.savez_compressed(
                payload, keys=np.asarray(todo), losses=values, identity=identity
            )
            publish(raw, payload.getvalue())
            _freeze_json(
                meta,
                dict(
                    phase=phase,
                    identity=identity,
                    sha256=digest(raw),
                    requests=len(todo),
                    seconds=time.monotonic() - before,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    reserved_bytes=torch.cuda.max_memory_reserved(),
                ),
            )
        row = read(meta)
        if (
            row["identity"] != identity
            or row["sha256"] != digest(raw)
            or row["phase"] != phase
        ):
            raise ValueError(f"Checkpoint identity mismatch {raw}")
        with np.load(raw, allow_pickle=False) as data:
            values = data["losses"]
            if (
                not np.array_equal(data["keys"], todo)
                or str(data["identity"]) != identity
                or values.shape
                != ((len(todo), 1023) if phase == "single" else (len(todo),))
                or not np.isfinite(values).all()
                or np.any(values < 0)
            ):
                raise ValueError(f"Invalid scores in {raw}")
        records.append(dict(file=raw.name, **row))
        results.update(zip(todo, values, strict=True))
        print(
            phase,
            len(results),
            "/",
            len(keys),
            round(row["seconds"], 2),
            "s",
            time.ctime(),
            flush=True,
        )
    return results, records


def calibration(
    folder: Path, identity: str, model: object, docs: dict, n: int, batch: int
) -> tuple:
    """Never expose validation or test tokens to tree selection."""

    def run(phase: str, masks: list) -> tuple:
        requests = [(k, f) for f in docs for k in masks]
        return checkpoint(folder, phase, identity, model, docs, requests, batch)

    masks = singles(n)
    values, records = run("single", masks)
    vectors = {k: np.stack([values[k, f] for f in docs]) for k in masks}
    f0, unary, scores, tree, adjacent, groups = design(n, vectors)
    _freeze_json(
        folder / "design.json",
        dict(
            f0=f0,
            unary=unary.tolist(),
            scores=scores.tolist(),
            tree=tree,
            groups=groups,
        ),
    )
    print(
        "MST fixed",
        len(groups["shared"]),
        "shared,",
        len(groups["tree"]),
        "non-adjacent",
        flush=True,
    )
    joint = {}
    for phase, edges in groups.items():
        changes = pairs(n, edges)
        losses, stats = run(phase, changes)
        records.extend(stats)
        for k in changes:
            joint[k] = math.fsum(losses[k, f] for f in docs) / 8184
    _freeze_json(
        folder / "calibration.json",
        dict(records=records, documents=list(docs), identity=identity),
    )
    return (
        f0,
        unary,
        matrices(unary, f0, adjacent, joint),
        matrices(unary, f0, tree, joint),
    )


def identity_file(
    folder: Path, mid: str, auth: dict, cal: dict, ids: dict, batch: int
) -> str:
    hashes = {
        stage: {f: hashlib.sha256(t.tobytes()).hexdigest() for f, t in docs.items()}
        for stage, docs in dict(calibration=cal, **ids).items()
    }
    if len({h for sample in hashes.values() for h in sample.values()}) != 24 or any(
        len(m) != 8 for m in hashes.values()
    ):
        raise ValueError("Overlapping token windows")
    return _freeze_json(
        folder / "identity.json",
        dict(
            model=mid,
            runtime=auth,
            device=torch.cuda.get_device_name(),
            tokens=hashes,
            batch=batch,
            calibration_tiers="LMH",
            tie_break="Kruskal descending score, increasing i then j",
            scripts={
                f: digest(TOOLS / f)
                for f in [
                    "tree_dp.py",
                    "tree_replay.py",
                    "tree_costs.py",
                    "tree_measure.py",
                    "dp_sweep_search.py",
                    "projection_scoring.py",
                    "projection_score_inputs.py",
                    "allocation_offline_model.py",
                ]
            },
            prior={
                f: digest(PRIOR / mid / f)
                for f in (
                    "plans.json",
                    "document_nll.csv",
                    "selection.json",
                    "scoring_identity.json",
                    "calibration.json",
                )
            },
        ),
    )


def validate(folder: Path, model: object, identity: str, cal: dict, n: int) -> None:
    f = next(iter(cal))
    checks = ["M" * n, ("LHM" * (n // 3 + 1))[:n]]
    direct = {m: eager(model, cal[f], m) for m in checks}
    stage_weights(model)
    actual = dict(sweep(model, cal, [(m, f) for m in checks]))
    for m in checks:
        np.testing.assert_array_equal(actual[m, f], direct[m])
    _freeze_json(
        folder / "parity.json",
        dict(
            identity=identity,
            file=f,
            token_count=1023,
            maximum_error=0.0,
            token_sha256={
                m: hashlib.sha256(d.tobytes()).hexdigest() for m, d in direct.items()
            },
        ),
    )
    print("Parity OK, M and mixed H/L/M, 2046 tokens", flush=True)


def execute(
    root: Path,
    mid: str,
    model: object,
    auth: dict,
    cal: dict,
    base: dict,
    win: dict,
    ids: dict,
    cache: dict,
    batch: int,
) -> None:
    folder = root / mid
    n = len(base["h00"]["bits"])
    identity = identity_file(folder, mid, auth, cal, ids, batch)
    validate(folder, model, identity, cal, n)
    vals = calibration(folder, identity, model, cal, n, batch)
    grids, costs = optimize(base, *vals)
    _freeze_json(folder / "costs.json", costs)
    _freeze_json(folder / "plans.json", grids)
    evaluate(folder, identity, model, grids, win, ids, cache, batch)
    summary = collect(root, mid)["summary"][0]
    _freeze_json(
        folder / "complete.json",
        dict(
            identity=identity,
            summary=summary,
            hashes={
                p.name: digest(p)
                for p in folder.iterdir()
                if p.suffix in (".csv", ".json") and p.name != "complete.json"
            },
        ),
    )
    print(
        mid,
        "finished",
        {k: v for k, v in summary.items() if k.endswith(("_test_ppl", "_h"))},
        time.ctime(),
        flush=True,
    )


def evaluate(
    folder: Path,
    identity: str,
    model: object,
    grids: dict,
    win: dict,
    ids: dict,
    cache: dict,
    batch: int,
) -> None:
    mid = folder.name
    lookup = {
        p["config_hash"]: "".join(TIERS[tuple(b)] for b in p["bits"])
        for grid in grids.values()
        for p in grid.values()
    }
    previous = read(PRIOR / mid / "scoring_identity.json")
    if previous["cuda_source"] != read(folder / "identity.json")["runtime"]:
        raise ValueError("Prior evaluation environment changed")
    all_docs = []
    stats = []
    for split in ("validation", "test"):
        frozen = (
            identity if split == "validation" else digest(folder / "selection.json")
        )
        files = ids[split]
        for row in rows(PRIOR / mid / "document_nll.csv"):
            if row["split"] != split or row["config_hash"] not in lookup:
                continue
            sha, f = row["config_hash"], row["file"]
            if (
                previous["tokens"][split][f] != row["tokens_sha256"]
                or hashlib.sha256(files[f].tobytes()).hexdigest()
                != row["tokens_sha256"]
            ):
                raise ValueError("Incompatible prior window")
            value = float(row["nll_sum"])
            sample = cache.setdefault(
                (split, sha, f),
                dict(
                    nll_sum=value,
                    raw_sha256=row["raw_sha256"],
                    source="output_projection_gpu",
                ),
            )
            if sample["nll_sum"] != value:
                raise ValueError("Inconsistent historical candidate")
        todo = [
            (mask, f)
            for f in files
            for sha, mask in lookup.items()
            if (split, sha, f) not in cache
        ]
        measured, records = checkpoint(folder, split, frozen, model, files, todo, batch)
        stats.extend(records)
        for idx, (mask, f) in enumerate(todo):
            sha = next(k for k, v in lookup.items() if v == mask)
            cache[split, sha, f] = dict(
                nll_sum=float(measured[mask, f]),
                source="new",
                raw_sha256=records[idx // batch]["sha256"],
            )
        for m, grid in grids.items():
            for name, p in grid.items():
                sha = p["config_hash"]
                for doc in win[split]:
                    f = doc["file"]
                    sample = cache[split, sha, f]
                    mean = sample["nll_sum"] / 1023
                    all_docs.append(
                        dict(
                            model=mid,
                            method=m,
                            plan=name,
                            split=split,
                            file=f,
                            title=doc["title"].strip("= "),
                            tokens_sha256=doc["tokens_sha256"],
                            scored_tokens=1023,
                            mean_nll=mean,
                            ppl=math.exp(mean),
                            config_hash=sha,
                            **sample,
                        )
                    )
        if split == "validation":
            decision = {}
            for m, grid in grids.items():
                losses = {
                    k: math.fsum(
                        cache[split, p["config_hash"], f]["nll_sum"] for f in files
                    )
                    / 8184
                    for k, p in grid.items()
                }
                decision[m] = {
                    mode: _simulate(mode, losses) for mode in (CTF, "exhaustive")
                }
            if decision["A"] != read(PRIOR / mid / "selection.json")["attention"]:
                raise ValueError("CTF baseline mismatch")
            _freeze_json(folder / "selection.json", decision)
            print(
                "CTF fixed",
                {m: d[CTF]["winner"] for m, d in decision.items()},
                flush=True,
            )
    _export(folder / "document_nll.csv", all_docs)
    _freeze_json(
        folder / "scoring.json",
        dict(identity=identity, records=stats, unique_masks=len(lookup)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--batch", type=int, default=480)
    args = parser.parse_args()
    mid = args.model
    if mid != MODELS[0] and not (args.root / MODELS[0] / "complete.json").exists():
        raise ValueError("Verify the Qwen3-1.7B pilot first")
    base, win, ids, cache, _ = historical(mid)
    cal, _, ref = archived(mid)
    auth = authenticate(mid)
    if base != ref:
        raise ValueError("Original calibration masks disagree")
    with scoring_model(mid, None, len(base["h00"]["bits"])) as model:
        execute(args.root, mid, model, auth, cal, base, win, ids, cache, args.batch)


if __name__ == "__main__":
    main()
