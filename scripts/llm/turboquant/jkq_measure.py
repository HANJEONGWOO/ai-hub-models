# SPDX-License-Identifier: BSD-3-Clause
"""Frozen-placement GPU experiment with explicit calibration and selection barriers."""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_sweep_replay import replay
from jkq_codec import JOINT, METHODS, PRIMARY, prefix_size
from jkq_inputs import MODELS, PRIOR, ROOT, inputs, validate_runtime
from jkq_local import LOCAL_METHODS, Local
from jkq_replay import benchmark, score
from kv_plot_utils import rows
from projection_calibration import cleanup, load
from projection_scoring import authenticate, scoring_model
from refinement_data import publish
from tree_replay import stage_weights

SCRIPTS = (
    "jkq_inputs",
    "jkq_codec",
    "jkq_solver",
    "jkq_local",
    "jkq_replay",
    "jkq_measure",
    "tree_replay",
    "dp_sweep_replay",
    "allocation_offline_model",
    "projection_calibration",
    "projection_scoring",
    "placement_centroid_attention",
)


def save(folder: Path, name: str, values: dict, metadata: dict) -> str:
    if not all(np.isfinite(a).all() for a in values.values()):
        raise ValueError("Invalid numerical results")
    stream = io.BytesIO()
    np.savez_compressed(stream, **values)
    path = folder / (name + ".npz")
    publish(path, stream.getvalue())
    return _freeze_json(
        folder / (name + ".json"), dict(**metadata, sha256=digest(path))
    )


def restore(folder: Path, name: str, identity: str) -> tuple:
    meta = read(folder / (name + ".json"))
    if meta["identity"] != identity:
        raise ValueError("Different experiment identity")
    raw = folder / (name + ".npz")
    checked(raw, meta["sha256"])
    with np.load(raw, allow_pickle=False) as z:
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


def local_pass(model: Any, plan: dict, docs: dict, modules: dict, mode: str) -> list:
    old = []
    for p in model.parts:
        for i in p.macros:
            old.append((p, i, p.macros[i]))
            m = modules[i]
            m.mode = mode
            m.calls = 0
            p.macros[i] = m
    try:
        out = dict(replay(model, {"ctf": plan}, docs, [("ctf", f) for f in docs]))
        if len(out) != 8 or any(m.calls != 8 for m in modules.values()):
            raise ValueError("Incomplete local trajectory")
        return [out["ctf", f]["nll_sum"] for f in docs]
    finally:
        for p, i, original in old:
            p.macros[i] = original


def calibrate(
    folder: Path, identity: str, model: Any, plan: dict, docs: dict, modules: dict
) -> dict:
    if not (folder / "calibration.json").is_file():
        begin = start()
        reference = local_pass(model, plan, docs, modules, "calibration")
        prior = (
            PRIOR.parent / "output_projection_gpu" / folder.name / "calibration.json"
        )
        checked(
            prior,
            read(PRIOR / folder.name / "identity.json")["prior"]["calibration.json"],
        )
        np.testing.assert_allclose(
            reference, read(prior)["reference_nll_sums"], rtol=1e-12, atol=0
        )
        arrays = {
            f"{i}_{k}": v.cpu().numpy()
            for i, m in modules.items()
            for k, v in m.finish().items()
        }
        save(
            folder,
            "calibration",
            arrays,
            dict(
                identity=identity,
                **cost(begin),
                reference=reference,
                documents=list(docs),
            ),
        )
    arrays, meta = restore(folder, "calibration", identity)
    params = {}
    for i, m in modules.items():
        if m.kb == 4:
            m.params = {
                key: torch.as_tensor(arrays[f"{i}_{key}"], device="cuda")
                for key in ("weights", "kappa", "mean")
            }
            params[i] = m.params
    print("Calibration verified", meta["seconds"], len(params), "K4 layers", flush=True)
    return params


def choose(data: dict) -> dict:
    # Fixed order means that an exact tie prefers the shortest prefix.
    nll = {name: float(data[name].mean(dtype=np.float64)) for name in PRIMARY}
    return dict(validation_nll=nll, winner=min(PRIMARY, key=nll.__getitem__))


def verify(data: dict, mid: str, plan: dict, docs: list, split: str) -> None:
    original = {
        r["file"]: float(r["nll_sum"])
        for r in rows(PRIOR / mid / "document_nll.csv")
        if r["method"] == "A"
        and r["split"] == split
        and r["config_hash"] == plan["config_hash"]
    }
    if (
        len(original) != 8
        or set(data) != set(METHODS) | {"zero"}
        or any(a.shape != (8, 1023) or (a < 0).any() for a in data.values())
    ):
        raise ValueError("Missing scores")
    np.testing.assert_allclose(
        data["baseline"].sum(1, dtype=np.float64),
        [original[f] for f in docs],
        rtol=1e-12,
        atol=0,
    )
    np.testing.assert_array_equal(data["baseline"], data["zero"])
    for name in (*JOINT, "first", "fixed"):
        m = prefix_size(name)
        np.testing.assert_array_equal(
            data[name][:, :m],
            data["baseline"][:, :m],
            err_msg=f"noncausal prefix {name}",
        )


def evaluate(
    folder: Path,
    identity: str,
    model: Any,
    plan: dict,
    ids: dict,
    params: dict,
    qwen: bool,
) -> None:
    for split in ("validation", "test"):
        docs = ids[split]
        dependency = digest(
            folder / ("calibration.json" if split == "validation" else "selection.json")
        )
        if not (folder / (split + ".json")).is_file():
            print("Starting", split, time.ctime(), flush=True)
            begin = start()
            data, samples = score(model, plan, docs, params, qwen, verify_zero=True)
            timing = cost(begin)
            verify(data, folder.name, plan, list(docs), split)
            if split == "validation":
                timing["encoder"] = benchmark(samples, params)
            del samples
            save(
                folder,
                split,
                data,
                dict(
                    identity=identity,
                    dependency=dependency,
                    documents=list(docs),
                    **timing,
                ),
            )
        data, meta = restore(folder, split, identity)
        if meta["dependency"] != dependency or meta["documents"] != list(docs):
            raise ValueError("Different scoring dependency")
        verify(data, folder.name, plan, list(docs), split)
        if split == "validation":
            decision = choose(data)
            _freeze_json(
                folder / "selection.json",
                dict(**decision, validation_sha256=digest(folder / "validation.json")),
            )
            print("Validation frozen", decision, flush=True)
        print(
            split,
            "PPL",
            {
                m: round(float(np.exp(data[m].mean(dtype=np.float64))), 5)
                for m in METHODS
            },
            flush=True,
        )


def diagnostics(
    folder: Path, identity: str, model: Any, plan: dict, docs: dict, modules: dict
) -> None:
    dependency = digest(folder / "selection.json")
    if not (folder / "local.json").is_file():
        begin = start()
        ref = local_pass(model, plan, docs, modules, "test")
        active = [m for m in modules.values() if m.kb == 4]
        fields = list(active[0].metrics[0]["baseline"])
        # Small reductions stay on device until all eight documents have run.
        arrays = {}
        for m in active:
            if len(m.metrics) != 8:
                raise ValueError("Incomplete diagnostics")
            value = torch.stack(
                [
                    torch.stack(
                        [
                            torch.stack([one[name][k] for k in fields], 1)
                            for name in LOCAL_METHODS
                        ]
                    )
                    for one in m.metrics
                ]
            )
            arrays[str(m.layer)] = value.cpu().numpy()
        save(
            folder,
            "local",
            arrays,
            dict(
                identity=identity,
                dependency=dependency,
                fields=fields,
                methods=LOCAL_METHODS,
                documents=list(docs),
                reference=ref,
                **cost(begin),
            ),
        )
    _, meta = restore(folder, "local", identity)
    if meta["dependency"] != dependency:
        raise ValueError("Local diagnostics used another selection")


@torch.inference_mode()
def run(mid: str, root: Path) -> None:
    folder = root / mid
    plan, ids, identity = inputs(mid)
    n = len(plan["bits"])
    qwen = mid.startswith("qwen")
    auth = authenticate(mid)
    validate_runtime(mid, auth)
    identity.update(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        runtime=auth,
        scripts={s: digest(Path(__file__).with_name(s + ".py")) for s in SCRIPTS},
        methods=METHODS,
    )
    if (folder / "complete.json").exists():
        raise FileExistsError("Completed run. Choose a fresh directory.")
    print(mid, "loading W4A16 reference", time.ctime(), flush=True)
    reference, metadata = load(mid)
    identity["reference"] = metadata
    sha = _freeze_json(folder / "identity.json", identity)
    modules = {
        i: Local(m, plan["bits"][i], qwen)
        for part in reference.parts
        for i, m in part.macros.items()
    }
    if list(modules) != list(range(n)):
        raise ValueError("Unexpected layer count")
    params = calibrate(folder, sha, reference, plan, ids["calibration"], modules)
    stage_weights(reference)
    print("Preparing W4A16 scoring graph", time.ctime(), flush=True)
    with scoring_model(mid, None if qwen else reference, n) as model:
        evaluate(folder, sha, model, plan, ids, params, qwen)
    del model
    cleanup()
    print("Starting local test diagnostics", time.ctime(), flush=True)
    diagnostics(folder, sha, reference, plan, ids["test"], modules)
    hashes = {
        path.name: digest(path)
        for path in folder.glob("*.json")
        if path.name != "complete.json"
    }
    _freeze_json(folder / "complete.json", dict(model=mid, hashes=hashes))
    print(mid, "completed", time.ctime(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    run(args.model, args.root)
