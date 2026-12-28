# SPDX-License-Identifier: BSD-3-Clause
"""Capture Qwen3-1.7B FP16-KV trajectories for the decoder-only V experiment."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from adjacent_kv_inputs import checked, verify_inputs
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from refinement_data import ARCHIVE, publish
from relative_kv_attention import FourStateAttention, load_reference

TOOLS = Path(__file__).resolve().parent
REPORT = TOOLS / "experiments/value_centroids_gpu"
PROTOCOL = read(REPORT / "protocol.json")
BASE = REPORT.parent / PROTOCOL["baseline"]
STATES = tuple(map(tuple, PROTOCOL["states"]))
METHODS = tuple(PROTOCOL["methods"])
RUN = ARCHIVE / "value_centroids_20261228"
DATA = {"calibration": "relative_kv_20261124", "test": "group_kv_budget_20261202"}
ELEMENTS = 16 * 1024 * 128


def inputs() -> tuple[dict, dict]:
    for file, field in (
        ("selected_plan.json", "mask_sha256"),
        ("windows.json", "windows_sha256"),
        ("document_nll.csv", "baseline_scores_sha256"),
    ):
        checked(BASE / file, PROTOCOL[field])
    plan = read(BASE / "selected_plan.json")
    if plan["config_hash"] != PROTOCOL["config_hash"] or set(
        map(tuple, plan["bits"])
    ) != set(STATES):
        raise ValueError("Changed H09 allocation")
    windows = read(BASE / "windows.json")
    docs = [d for split in DATA for d in windows[split]]
    if any(len(windows[s]) != 8 for s in DATA) or any(
        len({d[k] for d in docs}) != 16
        for k in ("tokens_sha256", "document_sha256", "canonical_title")
    ):
        raise ValueError("Missing or overlapping calibration/test data")
    return plan, {s: windows[s] for s in DATA}


def tokens(split: str, doc: dict) -> np.ndarray:
    path = ARCHIVE / DATA[split] / "assets" / doc["file"]
    checked(path, doc["tokens_sha256"])
    data = np.fromfile(path, dtype="<i4")
    if data.shape != (1024,) or doc["scored_tokens"] != 1023:
        raise ValueError("Expected CL1024")
    return data


class Capture:
    """Propagate only the FP16-KV reference AV to downstream layers."""

    def __init__(self, macro: FourStateAttention) -> None:
        self.macro = macro
        self.calls = 0
        self.values: torch.Tensor

    def __call__(
        self, tensors: list[torch.Tensor], _layers: set[int]
    ) -> list[torch.Tensor]:
        q = torch.cat(tensors[:-2], 0).squeeze(1).float()
        k = tensors[-2].squeeze(1).transpose(1, 2).float()
        v = tensors[-1].squeeze(1).float()
        if (
            q.shape != (16, 1024, 128)
            or k.shape != (8, 1024, 128)
            or k.shape != v.shape
        ):
            raise ValueError("Unexpected Qwen3 QKV shapes")
        ref = self.macro.reference_av(
            q, k.repeat_interleave(2, 0), v.repeat_interleave(2, 0)
        )
        self.calls += 1
        self.values = torch.cat((q, k, v, ref))
        return list(ref.unsqueeze(1).split(1, 0))


@torch.inference_mode()
def capture(root: Path, cache: Path) -> None:
    start = time.monotonic()
    plan, windows = inputs()
    publish(root / "protocol.json", (REPORT / "protocol.json").read_bytes())
    source = ARCHIVE / DATA["calibration"]
    cache.mkdir(parents=True, exist_ok=True)
    runtime = verify_inputs(source)[1]
    path = source / "relative_scoring_identity.json"
    checked(path, PROTOCOL["reference_identity_sha256"])
    prior = ARCHIVE / "local_kv_scores_20261123/local_scoring_identity.json"
    checked(prior, read(path)["prior_calibration_identity_sha256"])
    for filename, sha in read(prior)["source_sha256"].items():
        checked(Path(filename), sha)
    checked(TOOLS / "relative_kv_attention.py", read(path)["source_sha256"])
    print("Verified input and model hashes", flush=True)
    with TemporaryDirectory() as tmp:
        model, macros = load_reference(ARCHIVE, Path(tmp), "cuda")
        wrappers = [Capture(m) for m in macros]
        for part in model.parts:
            for i in part.macros:
                part.macros[i] = wrappers[i]
        grids = torch.stack(
            [torch.stack([torch.stack(g) for g in m.grids]) for m in macros]
        )
        np.save(cache / "grids.npy", grids.cpu().numpy())
        timing = {"setup_s": time.monotonic() - start}
        hashes = {"grids.npy": digest(cache / "grids.npy")}
        for split, docs in windows.items():
            begin = time.monotonic()
            for doc in docs:
                data = tokens(split, doc)
                logits = model.logits(data, [])
                if not torch.isfinite(logits).all() or any(
                    m.calls != 1 for m in wrappers
                ):
                    raise ValueError("Invalid FP16-KV trajectory")
                del logits
                out = cache / Path(doc["file"]).with_suffix(".npy")
                frame = torch.stack([m.values for m in wrappers]).cpu().numpy()
                if not np.isfinite(frame).all():
                    raise ValueError("Non-finite QKV or AV")
                np.save(out, frame)
                del frame
                for w in wrappers:
                    del w.values
                    w.calls = 0
                hashes[out.name] = digest(out)
                print(out.name, round(time.monotonic() - begin, 2), flush=True)
            timing[split + "_s"] = time.monotonic() - begin
        _freeze_json(
            root / "capture.json",
            dict(
                runtime=runtime,
                config_hash=plan["config_hash"],
                cache_sha256=hashes,
                timing=timing,
                windows=windows,
                protocol_sha256=digest(root / "protocol.json"),
                capture_sha256=digest(Path(__file__)),
            ),
        )
        print(timing, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RUN)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    capture(args.root, args.cache)
