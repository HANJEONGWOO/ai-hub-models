# SPDX-License-Identifier: BSD-3-Clause
"""Run one frozen Qwen model. Data, model and scripts are checked on resume."""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import numpy as np
import torch
from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from kvef_calibration import EPS, MIN_PAIRS, SEED
from kvef_codec import METHODS
from kvef_cost import benchmark
from kvef_inputs import MODELS, ROOT, inputs, script_hashes
from kvef_replay import attach, calibrate, diagnostics, parameters, score
from projection_calibration import cleanup, load
from projection_scoring import scoring_model
from refinement_data import publish
from tree_replay import stage_weights

SCRIPTS = (
    "kvef_calibration",
    "kvef_codec",
    "kvef_measure",
    "kvef_replay",
    "kvef_cost",
    "kvef_metrics",
    "value_centroid_codec",
    "placement_centroid_attention",
    "local_kv_attention_scores",
    "projection_calibration",
    "placement_centroid_qwen",
    "relative_kv_attention",
    "scaling_kv_attention",
)


def save(folder: Path, name: str, data: dict, metadata: dict) -> None:
    if any(not np.isfinite(a).all() for a in data.values()):
        raise ValueError("Nonfinite " + name)
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    path = folder / (name + ".npz")
    publish(path, buf.getvalue())
    _freeze_json(folder / (name + ".json"), {**metadata, "sha256": digest(path)})


def restore(folder: Path, name: str, dependency: str) -> tuple:
    meta = read(folder / (name + ".json"))
    path = folder / (name + ".npz")
    checked(path, meta["sha256"])
    if meta["dependency"] != dependency:
        raise ValueError("Mismatched " + name + " input")
    with np.load(path, allow_pickle=False) as z:
        return dict(z), meta


def start() -> float:
    cleanup()
    torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def cost(begin: float) -> dict:
    torch.cuda.synchronize()
    return dict(
        seconds=time.perf_counter() - begin,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )


def verify(data: dict, baseline: dict, files: list, layer_count: int) -> None:
    if set(data) != {"histogram", "zero", *METHODS[1:]}:
        raise ValueError("Incomplete ablation")
    hist = data["histogram"]
    if (
        hist.shape != (layer_count, 8, 40)
        or (hist < 0).any()
        or not (hist.sum(-1) == 4096).all()
    ):
        raise ValueError("Missing KVEF-All cosine samples")
    for name, v in data.items():
        if name != "histogram":
            if v.shape != (8, 1023) or not np.isfinite(v).all() or (v < 0).any():
                raise ValueError("Invalid teacher-forced scores")
            np.testing.assert_array_equal(v[:, 0], data["zero"][:, 0])
    np.testing.assert_allclose(
        data["zero"].sum(1, dtype=np.float64),
        [baseline[f] for f in files],
        atol=0,
        rtol=1e-12,
    )


def evaluate(folder: Path, identity: dict, docs: dict, sha: str, base: dict) -> dict:
    mid = identity["model"]
    plan = identity["plan"]
    n = len(plan["bits"])
    if (folder / "test.json").is_file():
        a, _ = restore(folder, "calibration", sha)
        return parameters(a)
    print(mid, "loading baseline scoring graph", time.ctime(), flush=True)
    with scoring_model(mid, None, n) as model:
        stage_weights(model)
        taps = attach(model, plan)
        if not (folder / "calibration.json").is_file():
            print(mid, "calibration", time.ctime(), flush=True)
            begin = start()
            a, reference = calibrate(model, plan, docs["calibration"], taps)
            save(
                folder,
                "calibration",
                a,
                dict(
                    dependency=sha,
                    documents=list(docs["calibration"]),
                    reference=reference,
                    **cost(begin),
                ),
            )
        a, meta = restore(folder, "calibration", sha)
        print(
            "Calibrated",
            meta["seconds"],
            "s, fallback",
            a["fallback"].sum(),
            "/",
            a["fallback"].size,
            flush=True,
        )
        params = parameters(a)
        for i, tap in taps.items():
            tap.params = params[i]
        for split in ("validation", "test"):
            dependency = digest(
                folder
                / ("calibration.json" if split == "validation" else "validation.json")
            )
            files = list(docs[split])
            if not (folder / (split + ".json")).is_file():
                print(mid, split, time.ctime(), flush=True)
                begin = start()
                scores, hist = score(model, plan, docs[split], taps)
                data = {**scores, "histogram": hist}
                meta = dict(dependency=dependency, documents=files, **cost(begin))
                verify(data, base[split], files, n)
                if split == "validation":
                    meta["timings"] = benchmark(
                        {i: t.sample for i, t in taps.items()}, params
                    )
                    print("Packed validation checks passed", flush=True)
                save(folder, split, data, meta)
            data, meta = restore(folder, split, dependency)
            verify(data, base[split], files, n)
            if meta["documents"] != files:
                raise ValueError("Window mismatch")
            print(
                mid,
                split,
                "PPL",
                {
                    k: round(float(np.exp(v.mean(dtype=np.float64))), 5)
                    for k, v in data.items()
                    if k != "histogram"
                },
                time.ctime(),
                flush=True,
            )
            for t in taps.values():
                t.sample = None
        return params


@torch.inference_mode()
def run(mid: str, root: Path) -> None:
    folder = root / mid
    if (folder / "complete.json").exists():
        raise FileExistsError("Use an unused root for a fresh measurement")
    identity, docs = inputs(mid)
    identity.update(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
    )
    if (
        identity != read(folder / "identity.json")
        or torch.backends.cuda.matmul.allow_tf32
    ):
        raise ValueError("Baseline environment changed or TF32 enabled")
    base = read(folder / "baseline.json")
    checked(folder / "identity.json", base["identity"])
    sha = _freeze_json(
        folder / "protocol.json",
        dict(
            identity=base["identity"],
            baseline=digest(folder / "baseline.json"),
            scripts=script_hashes(SCRIPTS),
            methods=METHODS,
            seed=SEED,
            min_pairs=MIN_PAIRS,
            eps=EPS,
            cutoffs=[0.25, 0.75],
            primary="all",
        ),
    )
    params = evaluate(folder, identity, docs, sha, base["scores"])
    cleanup()
    dep = digest(folder / "test.json")
    if not (folder / "local.json").is_file():
        print(mid, "loading FP16-KV reference", time.ctime(), flush=True)
        model, source = load(mid)
        if torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("Unexpected TF32 setting")
        print(mid, "fixed-input diagnostics", time.ctime(), flush=True)
        begin = start()
        local, fields, ref = diagnostics(model, identity["plan"], docs["test"], params)
        save(
            folder,
            "local",
            local,
            dict(
                dependency=dep,
                fields=fields,
                documents=list(docs["test"]),
                source=source,
                reference=ref,
                **cost(begin),
            ),
        )
    restore(folder, "local", dep)
    files = (
        "baseline",
        "identity",
        "protocol",
        "calibration",
        "validation",
        "test",
        "local",
    )
    _freeze_json(
        folder / "complete.json",
        dict(
            model=mid,
            hashes={s + ".json": digest(folder / (s + ".json")) for s in files},
        ),
    )
    print(mid, "complete", time.ctime(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.model, args.root)
