# SPDX-License-Identifier: BSD-3-Clause
"""Compare local errors before and after the W4A16 output projection, GPU only."""

from __future__ import annotations

import argparse
import gc
import hashlib
import time
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from allocation_offline_model import Model
from compare_cross_model_budgets import digest
from cross_model_plans import _freeze_json
from dp_placement_inputs import ARCHIVE, TOOLS
from dp_placement_report import MODELS
from dp_sweep_replay import replay
from projection_path import STATES, observing
from projection_plans import METHODS, RUN, SMALL, archived, publish_plans


def load(mid: str) -> tuple[Model, dict]:
    if mid != SMALL:
        loader = import_module(
            "placement_centroid_" + ("qwen" if mid.startswith("qwen") else "llama")
        )
        return loader.load(mid, lambda: None)
    from relative_kv_attention import load_reference, validate_source

    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        source = ARCHIVE / "relative_kv_20261124"
        for name in ("data_manifest.json", "protocol.json", "assets"):
            (tmp / name).symlink_to(source / name)
        _, sha = validate_source(tmp, ARCHIVE / "local_kv_scores_20261123", ARCHIVE)
        if sha != digest(source / "relative_scoring_identity.json"):
            raise ValueError("Different Qwen 1.7B W4A16 reference")
        model, _ = load_reference(ARCHIVE, tmp, "cuda")
        return model, dict(reference_sha256=sha)


def cleanup() -> None:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


@torch.inference_mode()
def measure(
    mid: str, root: Path, model: Model, metadata: dict, loading: float, objective: str
) -> None:
    data, expected, base = archived(mid)
    dst = root / mid
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "calibration.json").exists():
        raise FileExistsError("Choose an unused output folder")
    record = dict(
        model=mid,
        identity=metadata,
        load_s=loading,
        states=STATES,
        tokens={k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in data.items()},
        device=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__),
        cuda=torch.version.cuda,
    )

    def run(method: str, docs: dict, warmup: bool = False) -> tuple:
        print(mid, method, "documents", len(docs), time.ctime(), flush=True)
        cleanup()
        with observing(model, method == "projection", warmup) as wrappers:
            if [m.layer for m in wrappers] != list(range(expected.shape[1])):
                raise ValueError("Incorrect layer order")
            if warmup:
                record["layers"] = [m.path.description() for m in wrappers]
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            losses = dict(
                replay(model, {"h00": base["h00"]}, docs, [("h00", f) for f in docs])
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            cost = dict(
                elapsed_s=elapsed,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            )
            if len(losses) != len(docs) or any(
                len(m.stats) != len(docs) or m.pending is not None for m in wrappers
            ):
                raise ValueError("Incomplete FP16 reference trajectory")

            def stack(attr: str) -> np.ndarray:
                return (
                    torch.stack([torch.stack(getattr(m, attr)) for m in wrappers], 1)
                    .cpu()
                    .numpy()
                )

            pre = stack("stats")
            np.testing.assert_allclose(pre, expected[: len(docs)], rtol=1e-12, atol=0)
            if warmup:
                if np.max(stack("checks")) != 0:
                    raise ValueError(
                        "Extracted projection differs from graph before residual"
                    )
                record["reference_projection_max_abs"] = 0.0
            projected = stack("projected") if method == "projection" else None
            print(mid, method, cost, "baseline SSE verified", flush=True)
            return pre, projected, cost, [x["nll_sum"] for x in losses.values()]

    # Warm the common path and compare the extracted projection against the
    # real pre-residual activation at every layer. Excluded from both timings.
    _, _, record["warmup"], _ = run("projection", dict(list(data.items())[:1]), True)
    order = list(METHODS) if objective == "both" else [objective]
    if MODELS.index(mid) % 2:
        order.reverse()
    record["order"] = order
    measured = {}
    reference = None
    for method in order:
        pre, post, cost, losses = run(method, data)
        if reference is not None and losses != reference:
            raise ValueError("Calibration logits changed between objectives")
        reference = losses
        record[method] = cost
        measured[method] = post if method == "projection" else pre
    record["reference_nll_sums"] = reference
    record["files"] = publish_plans(dst, base, measured)
    record["files"]["calibration_sums.json"] = _freeze_json(
        dst / "calibration_sums.json",
        dict(
            documents=list(data),
            columns=["energy", "K4/V2", "K4/V4", "K8/V4"],
            **{k: v.tolist() for k, v in measured.items()},
        ),
    )
    record["scripts"] = {
        name: digest(TOOLS / name)
        for name in (
            "projection_calibration.py",
            "projection_plans.py",
            "projection_path.py",
            "allocation_offline_model.py",
            "relative_kv_attention.py",
            "select_mixed_layers.py",
            "dp_sweep_replay.py",
            "placement_centroid_qwen.py",
            "placement_centroid_llama.py",
            "llama_kv_attention.py",
            "scaling_kv_attention.py",
            "local_kv_attention_scores.py",
        )
    }
    _freeze_json(dst / "calibration.json", record)
    cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--objective", choices=(*METHODS, "both"), default="both")
    parser.add_argument("--root", type=Path, default=RUN)
    parser.add_argument(
        "--score",
        action="store_true",
        help="Also score both grids. Reuse the resident Llama graph.",
    )
    args = parser.parse_args()
    if args.score and args.objective != "both":
        parser.error("--score requires both objectives")
    start = time.perf_counter()
    model, metadata = load(args.model)
    measure(
        args.model,
        args.root,
        model,
        metadata,
        time.perf_counter() - start,
        args.objective,
    )
    if args.score:
        from projection_scoring import evaluate

        if args.model.startswith("qwen"):
            del model
            cleanup()
            evaluate(args.model, args.root)
        else:
            evaluate(args.model, args.root, loaded=model, batch_docs=32)


if __name__ == "__main__":
    main()
