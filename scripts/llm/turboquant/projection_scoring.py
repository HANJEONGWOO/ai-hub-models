# SPDX-License-Identifier: BSD-3-Clause
"""Score the union of two DP grids on the frozen GPU replay, validation first."""

from __future__ import annotations

import argparse
import gc
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from adjacent_kv_inputs import checked
from allocation_offline_model import Model
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_placement_inputs import ARCHIVE, OUT, ROOT, TOOLS
from dp_placement_inputs import verify as verify_qwen
from dp_placement_report import MODELS, _export
from dp_sweep_evaluate import raw_path, verify_score
from dp_sweep_replay import replay
from dp_sweep_search import _simulate
from dp_sweep_summary import SPLITS
from gain_kv_evaluate import SMALL, load_model, load_small_model
from projection_score_inputs import (
    METHODS,
    RADIUS,
    SOURCE,
    check_grid,
    historical,
    remember,
)

EXPERIMENT = ARCHIVE / "output_projection_20261229"


def authenticate(mid: str) -> dict:
    """Use the same graph and CUDA identity checks as the two prior studies."""
    if mid.startswith("qwen"):
        with TemporaryDirectory(prefix="projection-verify-") as tmp:
            verify_qwen(mid, Path(tmp))
            verified = Path(tmp) / mid / "source.json"
            checked(verified, digest(ROOT / mid / "source.json"))
            return read(verified)

    from llama_radius_evaluate import PRIOR, verify
    from llama_radius_model import reference_identity

    source = SOURCE / mid
    ref = reference_identity(source, PRIOR / mid)
    _, _, identity = verify(RADIUS, mid, source, ref)
    identity["protocol"]["controls"] = list(identity["protocol"]["controls"])
    if identity != read(RADIUS / mid / "scoring_identity.json"):
        raise ValueError("Llama scoring runtime changed")
    return identity


def load_for_replay(mid: str) -> Model:
    if mid.startswith("qwen"):
        return load_small_model(ARCHIVE) if mid == SMALL else load_model(ARCHIVE, mid)

    from llama_radius_evaluate import PRIOR
    from llama_radius_model import load_model as load_llama
    from llama_radius_model import reference_identity

    source = SOURCE / mid
    return load_llama(source, mid, reference_identity(source, PRIOR / mid))[0]


@contextmanager
def scoring_model(mid: str, loaded: Model | None, n: int) -> Iterator[Model]:
    """Reuse Llama's calibration graph, restoring its attention macros on exit."""
    model = load_for_replay(mid) if loaded is None else loaded
    original = [(p, i, m) for p in model.parts for i, m in p.macros.items()]
    if (
        model.stream_parts
        or model.device != "cuda"
        or sorted(i for _, i, _ in original) != list(range(n))
    ):
        raise ValueError("Expected a complete stationary W4A16 scoring graph")
    try:
        if mid.startswith("llama"):
            from llama_kv_attention import LlamaAttention
            from llama_radius_model import SelectedAttention

            for part, i, m in original:
                if isinstance(m, LlamaAttention) and i == m.layer:
                    part.macros[i] = SelectedAttention(m, i in (0, n // 2, n - 1))
                elif not isinstance(m, SelectedAttention) or i != m.base.layer:
                    raise ValueError(
                        "Restore the original Llama attention before scoring"
                    )
        elif any(not m.inputs[0].startswith(f"tq_attn_{i}_") for _, i, m in original):
            raise ValueError("Qwen scoring requires the TQ graph")
        yield model
    finally:
        for part, i, m in original:
            part.macros[i] = m


def choose(grids: dict, cache: dict, validation: dict) -> dict:
    """Expose only validation scores to the two unchanged search procedures."""
    if len(validation) != 8:
        raise ValueError("Expected eight validation documents")
    result = {}
    for method in METHODS:
        scores = {
            name: math.fsum(
                cache["validation", p["config_hash"], f]["nll_sum"] for f in validation
            )
            / 8184
            for name, p in grids[method].items()
        }
        result[method] = {
            mode: _simulate(mode, scores) for mode in ("coarse_to_fine", "exhaustive")
        }
    return result


def _documents(mid: str, grids: dict, windows: dict, cache: dict) -> list:
    rows = []
    for split in SPLITS:
        for method in METHODS:
            for name, p in sorted(grids[method].items()):
                sha = p["config_hash"]
                for doc in windows[split]:
                    f = doc["file"]
                    sample = cache[split, sha, f]
                    mean = sample["nll_sum"] / 1023
                    rows.append(
                        dict(
                            model=mid,
                            method=method,
                            plan=name,
                            split=split,
                            file=f,
                            title=doc["title"].strip("= "),
                            tokens_sha256=doc["tokens_sha256"],
                            scored_tokens=1023,
                            nll_sum=sample["nll_sum"],
                            mean_nll=mean,
                            ppl=math.exp(mean),
                            config_hash=sha,
                            source=sample["source"],
                            raw_sha256=sample["raw_sha256"],
                        )
                    )
    return rows


def _measure(
    model: Model,
    dest: Path,
    split: str,
    plans: dict,
    docs: list,
    ids: dict,
    cache: dict,
    identity: str,
    batch_docs: int,
) -> dict:
    """Checkpoint each document independently, bound the number of live frontiers."""
    decision = digest(dest / "selection.json") if split == "test" else None
    todo, records = [], {}
    started = time.monotonic()
    # Group by document for replay prefix sharing within the memory bound.
    for doc in docs:
        f = doc["file"]
        for sha in sorted(plans, key=lambda k: plans[k]["bits"]):
            if (split, sha, f) in cache:
                continue
            records[sha, f] = dict(
                evaluation=identity,
                split=split,
                config_hash=sha,
                file=f,
                tokens_sha256=doc["tokens_sha256"],
                selection_sha256=decision,
            )
            if not raw_path(dest, split, sha, f).exists():
                todo.append((sha, f))
    print(
        split,
        len(todo),
        "new mask/window pairs,",
        len(records) - len(todo),
        "checkpoints",
        flush=True,
    )
    for j in range(0, len(todo), batch_docs):
        batch = todo[j : j + batch_docs]
        for (sha, f), stats in replay(model, plans, ids, batch):
            row = {**records[sha, f], **stats}
            verify_score(row, records[sha, f])
            _freeze_json(raw_path(dest, split, sha, f), row)
        print(split, min(j + len(batch), len(todo)), "/", len(todo), "done", flush=True)
    for (sha, f), key in records.items():
        raw = raw_path(dest, split, sha, f)
        data = read(raw)
        verify_score(data, key)
        remember(cache, (split, sha, f), dict(data, raw_sha256=digest(raw)), "new")
    torch.cuda.synchronize()
    return dict(
        seconds=time.monotonic() - started,
        fresh=len(todo),
        resumed=len(records) - len(todo),
        reused=len(plans) * len(docs) - len(records),
        unique_mask_documents=len(plans) * len(docs),
    )


def evaluate(
    mid: str, root: Path, loaded: Model | None = None, batch_docs: int | None = None
) -> None:
    """Optionally supply the loaded TQ model or unwrapped Llama calibration model."""
    start = time.monotonic()
    dest = root / mid
    batch_docs = (
        (32 if mid.startswith("llama") else 56) if batch_docs is None else batch_docs
    )
    if batch_docs < 1:
        raise ValueError("batch_docs must be positive")
    reference, windows, ids, cache, controls = historical(mid)
    grids = read(dest / "plans.json")
    unique = check_grid(grids, reference)
    runtime = authenticate(mid)
    tokens = {s: {d["file"]: d["tokens_sha256"] for d in windows[s]} for s in SPLITS}
    identity = _freeze_json(
        dest / "scoring_identity.json",
        dict(
            model=mid,
            cuda_source=runtime,
            baseline=controls,
            original_sha256=digest(OUT / "manifest.json"),
            plans_sha256=digest(dest / "plans.json"),
            tokens=tokens,
            scripts={
                name: digest(TOOLS / name)
                for name in (
                    "projection_score_inputs.py",
                    "projection_scoring.py",
                    "dp_sweep_replay.py",
                    "dp_sweep_search.py",
                    "allocation_offline_model.py",
                    "dp_placement_common.py",
                )
            },
        ),
    )
    completed = dest / "scoring.json"
    if completed.exists():
        current = read(completed)
        if current["identity"] != identity:
            raise ValueError("Completed run has another identity")
        for filename, sha in current["outputs"].items():
            checked(dest / filename, sha)
        print(mid, "verified completed run", flush=True)
        return
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    metrics = dict(
        identity=identity,
        model=mid,
        unique_masks=len(unique),
        batch_docs=batch_docs,
        supplied_model=loaded is not None,
        verify_seconds=time.monotonic() - start,
    )
    with scoring_model(mid, loaded, len(reference["h00"]["bits"])) as model:
        torch.cuda.synchronize()
        metrics["setup_seconds"] = time.monotonic() - start
        # One verification probe, never included as an additional observation.
        f = windows["validation"][0]["file"]
        anchor = reference["h00"]["config_hash"]
        expected = cache["validation", anchor, f]["nll_sum"]
        before = time.monotonic()
        ((_, witness),) = replay(model, unique, ids["validation"], [(anchor, f)])
        if witness["nll_sum"] != expected:
            raise ValueError(
                f"Archived K4/V4 validation NLL differs: {witness['nll_sum']} vs {expected}"
            )
        print(mid, "exact H00 validation witness", expected, flush=True)
        metrics["witness"] = dict(
            seconds=time.monotonic() - before,
            file=f,
            nll_sum=expected,
            config_hash=anchor,
        )
        for split in SPLITS:
            metrics[split] = _measure(
                model,
                dest,
                split,
                unique,
                windows[split],
                ids[split],
                cache,
                identity,
                batch_docs,
            )
            if split == "validation":
                decision = choose(grids, cache, ids["validation"])
                old = read(OUT / "manifest.json")[mid]["search"]
                current = decision["attention"]["coarse_to_fine"]
                if any(
                    current[k] != old[k]
                    for k in ("winner", "count", "rounds", "visited", "mean_nll")
                ):
                    raise ValueError("Archived attention CTF trace differs")
                _freeze_json(dest / "selection.json", decision)
                print(
                    mid,
                    "validation CTF frozen",
                    {m: decision[m]["coarse_to_fine"]["winner"] for m in METHODS},
                    flush=True,
                )
        metrics["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        metrics["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    _export(dest / "document_nll.csv", _documents(mid, grids, windows, cache))
    metrics["total_seconds"] = time.monotonic() - start
    metrics["outputs"] = {
        name: digest(dest / name) for name in ("selection.json", "document_nll.csv")
    }
    _freeze_json(completed, metrics)
    print(mid, "validated scores", metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--root", type=Path, default=EXPERIMENT)
    parser.add_argument("--batch-docs", type=int)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Verify historical controls and hashes on CPU without loading model weights",
    )
    args = parser.parse_args()
    if args.preflight:
        reference, *_ = historical(args.model)
        path = args.root / args.model / "plans.json"
        if path.exists():
            print(len(check_grid(read(path), reference)), "unique masks")
    else:
        evaluate(args.model, args.root, batch_docs=args.batch_docs)
        gc.collect()
        torch.cuda.empty_cache()
