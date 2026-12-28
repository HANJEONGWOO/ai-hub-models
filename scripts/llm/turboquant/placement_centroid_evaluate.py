# SPDX-License-Identifier: BSD-3-Clause
"""Offline V decoder ablation, keeping each model's CTF placement frozen."""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from adjacent_kv_inputs import checked
from allocation_offline_model import Model
from compare_cross_model_budgets import digest, read, sources
from cross_model_plans import _freeze_json
from dp_placement_common import plan
from dp_placement_inputs import ARCHIVE, OUT, TOOLS
from dp_placement_report import MODELS
from dp_sweep_replay import replay
from kv_plot_utils import rows
from placement_centroid_attention import METHODS, DecoderExperiment
from report_local_kv_scores import export_csv

ROOT = ARCHIVE / "placement_centroids_20261228"


def stage_tq(mid: str) -> Model:
    """Load the exact TQ graph for NLL scoring on the host."""
    bundle, assets, split = sources(ARCHIVE, mid)
    return Model(
        bundle, assets, "cpu", stream_parts=True, split_dir=split, stream_weights=True
    )


def use_tq(model: Model, modules: list[DecoderExperiment]) -> None:
    model.device = "cuda"
    model.rope = model.rope.cuda()
    model.stream_parts = False
    if [i for p in model.parts for i in sorted(p.macros)] != list(range(len(modules))):
        raise ValueError("Invalid TQ graph")
    for part in model.parts:
        part.to("cuda")
        for i, b in part.macros.items():
            m = modules[i]
            if len(b.outputs) != m.heads or b.inputs[:-2] != [
                f"tq_attn_{i}_head{h}_q{g}_rotated"
                for h in range(8)
                for g in range(m.heads // 8)
            ]:
                raise ValueError("TQ head order changed")
            for original, reference in zip(b.grids, m.base.grids, strict=True):
                for x, y in zip(original, reference, strict=True):
                    if not torch.equal(x, y):
                        raise ValueError("TQ probability grid changed")
            part.macros[i] = m


def check_calibration(mid: str, docs: dict, bits: list, data: np.ndarray) -> None:
    prior = (
        ARCHIVE
        / (
            "adjacent_kv_scaling_20261124"
            if mid.startswith("qwen")
            else "llama_kv_attention_20261208"
        )
        / mid
    )
    ref = read(prior / "relative_scores.json")
    for j, (name, ids) in enumerate(docs.items()):
        path = prior / "calibration" / Path(name).with_suffix(".json")
        checked(path, ref["documents_sha256"][name])
        doc = read(path)
        if hashlib.sha256(ids.tobytes()).hexdigest() != doc["tokens_sha256"]:
            raise ValueError("Wrong calibration tokens")
        expected = [
            doc["error_sums"][i][doc["states"].index(pair)]
            for i, pair in enumerate(bits)
        ]
        np.testing.assert_allclose(
            data[j, :, 1], doc["reference_energy"], rtol=1e-12, atol=0
        )
        np.testing.assert_allclose(data[j, :, 2], expected, rtol=1e-12, atol=0)


@torch.inference_mode()
def evaluate(
    mid: str,
    root: Path,
    model: Model | list,
    identity: dict,
    datasets: tuple[dict, dict],
    *,
    resume_tq: Model | None = None,
    fit_only: bool = False,
) -> None:
    dst = root / mid
    selected = read(OUT / "manifest.json")[mid]["plans"]["ctf"]
    bits = selected["bits"]
    if plan("ctf", bits) != selected:
        raise ValueError("CTF config/bytes differ")
    cal, test = datasets
    history = {
        r["file"]: r
        for r in rows(OUT / "document_nll.csv")
        if r["model"] == mid and r["method"] == "ctf"
    }

    def hashes(x: dict) -> dict:
        return {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in x.items()}

    if (
        len(cal) != 8
        or len(test) != 8
        or set(hashes(cal).values()) & set(hashes(test).values())
        or hashes(test) != {k: r["tokens_sha256"] for k, r in history.items()}
        or any(r["config_hash"] != selected["config_hash"] for r in history.values())
    ):
        raise ValueError("Overlapping or unpaired test data")
    qwen = mid.startswith("qwen")
    if fit_only and (not qwen or resume_tq is not None):
        raise ValueError("Only Qwen separates fitting from TQ replay")
    if (dst / "run.json").exists():
        raise FileExistsError("Use a fresh directory for a new measurement")
    original = []
    if resume_tq is not None:
        if not qwen or not isinstance(model, list):
            raise ValueError("Expected Qwen scoring graph and reference macros")
        bases = model
        model = resume_tq
    else:
        original = [(p, i, b) for p in model.parts for i, b in p.macros.items()]
        bases = [b for _, i, b in original]
    if [b.layer for b in bases] != list(range(len(bits))):
        raise ValueError("Missing or disordered layers")
    modules = [DecoderExperiment(b, bits[i], qwen) for i, b in enumerate(bases)]
    for p, i, _ in original:
        p.macros[i] = modules[i]
    timings = {}

    def run(mode: str, docs: dict) -> tuple[dict, np.ndarray | None]:
        print(mid, mode, len(docs), time.ctime(), flush=True)
        start = time.monotonic()
        for m in modules:
            m.mode = mode
            m.calls = 0
            m.stats.clear()
        losses = {}
        for (_, f), score in replay(
            model, {"ctf": selected}, docs, [("ctf", f) for f in docs]
        ):
            losses[f] = score
            if mode == "baseline" and score["nll_sum"] != float(history[f]["nll_sum"]):
                raise ValueError(
                    f"{mid} {f} NLL sum changed {score['nll_sum']} != {history[f]['nll_sum']}"
                )
        if list(losses) != list(docs) or any(m.calls != len(docs) for m in modules):
            raise ValueError("Incomplete evaluation")
        stats = None
        if mode in ("local", "fit"):
            stats = (
                torch.stack([torch.stack(m.stats) for m in modules], dim=1)
                .cpu()
                .numpy()
            )
            if (
                not np.isfinite(stats).all()
                or stats[:, :, 0].max() != 0
                or stats[:, :, 1].min() <= 0
            ):
                raise ValueError("V codec mismatch or invalid attention output")
        timings[mode] = time.monotonic() - start
        print(mid, mode, "elapsed", round(timings[mode], 2), flush=True)
        return losses, stats

    files = (
        "centroids.json",
        "moments.npz",
        "attention.csv",
        "attention_by_layer.json",
    )

    def fit_local() -> str:
        dst.mkdir(parents=True, exist_ok=True)
        if any((dst / f).exists() for f in files):
            raise FileExistsError(
                "Existing local results. Use a fresh root or --resume-local."
            )
        _, stats = run("fit", cal)
        check_calibration(mid, cal, bits, stats)
        start = time.monotonic()
        luts = [m.solve() for m in modules]
        timings["solve"] = time.monotonic() - start
        sha = _freeze_json(
            dst / "centroids.json",
            dict(
                model=mid,
                config_hash=selected["config_hash"],
                calibration=hashes(cal),
                dtype="float16",
                layers=luts,
            ),
        )
        print("Verified calibration and froze tables", sha, flush=True)
        np.savez(
            dst / "moments.npz",
            **{f"layer{m.layer:02d}": m.gram.cpu().numpy() for m in modules},
        )
        _, stats = run("local", test)
        totals = stats.sum(axis=(0, 1))
        elements = len(test) * len(bits) * modules[0].heads * 1024 * 128
        export_csv(
            dst / "attention.csv",
            [
                dict(
                    model=mid,
                    method=name,
                    sse=totals[2 + j],
                    energy=totals[1],
                    elements=elements,
                )
                for j, name in enumerate(METHODS)
            ],
        )
        _freeze_json(
            dst / "attention_by_layer.json",
            {
                "fields": ["codec_max_abs", "energy", *METHODS],
                "files": list(test),
                "sums": stats.tolist(),
            },
        )
        _freeze_json(
            dst / "local.json",
            dict(
                model=mid,
                identity=identity,
                calibration=hashes(cal),
                test=hashes(test),
                seconds=timings,
                files={f: digest(dst / f) for f in files},
                scripts={
                    name: digest(TOOLS / (name + ".py"))
                    for name in (
                        "placement_centroid_evaluate",
                        "placement_centroid_qwen"
                        if qwen
                        else "placement_centroid_llama",
                        "placement_centroid_attention",
                    )
                },
            ),
        )
        return sha

    def restore_local() -> str:
        record = read(dst / "local.json")
        tables = read(dst / "centroids.json")
        if (
            record["model"] != mid
            or record["identity"] != identity
            or record["files"] != {f: digest(dst / f) for f in files}
            or record["calibration"] != hashes(cal)
            or record["test"] != hashes(test)
            or tables["model"] != mid
            or tables["config_hash"] != selected["config_hash"]
            or tables["calibration"] != hashes(cal)
            or tables["dtype"] != "float16"
        ):
            raise ValueError("Wrong calibration or local checkpoint")
        with np.load(dst / "moments.npz") as grams:
            for i, (m, lut) in enumerate(zip(modules, tables["layers"], strict=True)):
                m.gram = torch.from_numpy(grams[f"layer{i:02d}"])
                if m.solve() != lut:
                    raise ValueError("Reconstructed FP16 centroid table differs")
        timings.update(record["seconds"])
        print("Verified and restored all stored FP16 tables", flush=True)
        return record["files"]["centroids.json"]

    try:
        sha = fit_local() if resume_tq is None else restore_local()
        if fit_only:
            return
        if qwen:
            if resume_tq is None:
                model = stage_tq(mid)
            use_tq(model, modules)
        baseline, _ = run("baseline", test)
        print("Exact baseline NLL on all eight windows", flush=True)
        records = []
        for name in METHODS:
            results = baseline if name == "baseline" else run(name, test)[0]
            for f, row in results.items():
                records.append(
                    dict(
                        model=mid,
                        method=name,
                        file=f,
                        tokens_sha256=history[f]["tokens_sha256"],
                        **row,
                        ppl=math.exp(row["mean_nll"]),
                        config_hash=selected["config_hash"],
                        centroids_sha256=sha,
                    )
                )
            print(
                mid,
                name,
                "PPL",
                math.exp(math.fsum(x["nll_sum"] for x in results.values()) / 8184),
                flush=True,
            )
            export_csv(dst / f"{name}.csv", records[-8:])
        export_csv(dst / "document_nll.csv", records)
        tools = [
            "placement_centroid_attention",
            "placement_centroid_evaluate",
            "placement_centroid_qwen"
            if mid.startswith("qwen")
            else "placement_centroid_llama",
            "value_centroid_fit",
            "value_centroid_codec",
            "value_centroid_solver",
            "dp_sweep_replay",
        ]
        _freeze_json(
            dst / "run.json",
            dict(
                model=mid,
                identity=identity,
                local_scripts=read(dst / "local.json")["scripts"],
                resumed=resume_tq is not None,
                seconds=timings,
                config_hash=selected["config_hash"],
                test=hashes(test),
                calibration=hashes(cal),
                scripts={
                    f: digest(
                        Path(__file__)
                        if f == "placement_centroid_evaluate"
                        else TOOLS / (f + ".py")
                    )
                    for f in tools
                },
                files={
                    f: digest(dst / f)
                    for f in (*files, "local.json", "document_nll.csv")
                },
            ),
        )
    finally:
        for p, i, b in original:
            p.macros[i] = b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS[1:])
    parser.add_argument("--root", type=Path, default=ROOT)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument(
        "--fit-only",
        action="store_true",
        help="Qwen only. Save calibration and local scores, then release FP16 weights.",
    )
    stage.add_argument(
        "--resume-local",
        action="store_true",
        help="Qwen only. Verify and reuse a completed local fit and score the original TQ graph.",
    )
    args = parser.parse_args()
    if (args.fit_only or args.resume_local) and not args.model.startswith("qwen"):
        parser.error("Only Qwen uses separate reference and NLL graphs")
    loader = import_module(
        "placement_centroid_" + ("qwen" if args.model.startswith("qwen") else "llama")
    )
    data = loader.datasets(args.model)
    if args.resume_local:
        loaded, metadata = loader.load(args.model, lambda: None, reference_only=True)
        evaluate(
            args.model,
            args.root,
            loaded,
            metadata,
            data,
            resume_tq=stage_tq(args.model),
        )
    else:
        loaded, metadata = loader.load(args.model, lambda: None)
        evaluate(args.model, args.root, loaded, metadata, data, fit_only=args.fit_only)
