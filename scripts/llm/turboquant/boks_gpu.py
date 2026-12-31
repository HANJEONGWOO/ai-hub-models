# SPDX-License-Identifier: BSD-3-Clause
"""Qwen3 BOKS Phase 1. Replay unchanged GPU kernels from the embedding onward."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from typing import Any

import boks_design as design
import numpy as np
import torch
from boks_inputs import ROOT, TARGET, inputs
from compare_cross_model_budgets import digest
from cross_model_plans import _freeze_json
from jkq_measure import restore, save
from projection_scoring import scoring_model
from tree_replay import eager, stage_weights, sweep

from qai_hub_models.models.templates.llm.turboquant.cache import TurboQuantKVCache
from qai_hub_models.models.templates.llm.turboquant.config import (
    get_profile,
    mixed_kv_allocation_plan,
)


def allocated(masks: dict[int, str]) -> dict:
    """Verify real cache allocation for every feasible mask, with no weight loading."""
    out = {}
    for code, mask in masks.items():
        bits = [list(design.BITS[x]) for x in mask]
        plan = mixed_kv_allocation_plan(bits)
        config = get_profile(plan["profile"], layer_plan=plan)
        size = TurboQuantKVCache(config, len(mask), 8, 128, 1024).memory_report(1024)
        if size.allocated_bytes != design.kv_bytes(mask):
            raise ValueError("Payload/scale budget changed")
        out[str(code)] = dict(
            mask=mask,
            config_hash=plan["config_hash"],
            cache_bytes=size.allocated_bytes,
            payload_bytes=size.packed_payload_bytes,
            scale_bytes=size.norm_bytes,
        )
    if len({item["config_hash"] for item in out.values()}) != 256:
        raise ValueError("Duplicated cache identity")
    return out


def forward(model: Any, masks: dict, docs: dict, codes: list[int]) -> np.ndarray:
    # Unique document IDs ensure that different candidate masks never share
    # a partially quantized history, even if their early layer tiers match.
    ids = {f"{code:03d}/{f}": t for code in codes for f, t in docs.items()}
    keys = [(masks[code], f"{code:03d}/{f}") for code in codes for f in docs]
    if not codes or len(keys) != len(ids):
        raise ValueError("Empty or duplicated GPU request")
    result = dict(sweep(model, ids, keys))
    if set(result) != set(keys):
        raise ValueError("Incomplete replay")
    return np.stack([result[k] for k in keys]).reshape(len(codes), len(docs), 1023)


class Evaluator:
    """Hash-checked per-batch token loss checkpoints and exclusive GPU timings."""

    def __init__(
        self,
        folder: Path,
        identity: str,
        model: Any,
        masks: dict,
        docs: dict,
        prior: dict,
    ) -> None:
        self.folder = folder
        self.identity = identity
        self.model = model
        self.masks = masks
        self.docs = docs
        self.prior = prior
        self.losses = {
            s: {0: np.stack(list(rows.values()))} for s, rows in prior.items()
        }
        self.records = []

    def request(self, s: str, codes: list[int], owner: str) -> dict[int, float]:
        scores = self.losses.setdefault(s, {})
        fresh = [k for k in dict.fromkeys(codes) if k not in scores]
        docs = self.docs[s]
        # A batch is capped at 384 full CL1024 forwards, including the LM head.
        limit = 384 // len(docs)
        for start in range(0, len(fresh), limit):
            part = fresh[start : start + limit]
            label = f"batch{len(self.records):03d}"
            expected = dict(
                identity=self.identity,
                split=s,
                documents=list(docs),
                codes=part,
                owner=owner,
            )
            if not (self.folder / (label + ".json")).is_file():
                print(
                    label,
                    s,
                    owner,
                    len(part),
                    "masks",
                    len(docs),
                    "documents",
                    time.ctime(),
                    flush=True,
                )
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                before = time.monotonic()
                losses = forward(self.model, self.masks, docs, part)
                torch.cuda.synchronize()
                elapsed = time.monotonic() - before
                save(
                    self.folder,
                    label,
                    dict(loss=losses),
                    dict(
                        **expected,
                        seconds=elapsed,
                        peak_bytes=torch.cuda.max_memory_allocated(),
                        reserved_bytes=torch.cuda.max_memory_reserved(),
                    ),
                )
            arrays, meta = restore(self.folder, label, self.identity)
            if (
                any(meta[k] != v for k, v in expected.items())
                or arrays["loss"].shape != (len(part), len(docs), 1023)
                or (arrays["loss"] < 0).any()
            ):
                raise ValueError("Changed GPU batch or invalid losses")
            scores.update(zip(part, arrays["loss"], strict=True))
            self.records.append(
                dict(label=label, sha256=digest(self.folder / (label + ".json")))
            )
            print(
                label,
                "verified",
                round(meta["seconds"], 2),
                "s",
                time.ctime(),
                flush=True,
            )
        return {k: float(scores[k].mean(dtype=np.float64)) for k in codes}


@torch.inference_mode()
def run(mid: str, root: Path) -> None:
    folder = root / mid
    print(mid, "verifying baseline", time.ctime(), flush=True)
    baseline, prior, docs, source = inputs(mid)
    masks = design.plans(mid, baseline)
    cache = allocated(masks)
    if cache["0"]["config_hash"] != source["plan"]["config_hash"]:
        raise ValueError("Different baseline decoder")
    _freeze_json(folder / "cache.json", cache)
    _freeze_json(folder / "identity.json", source)
    print(mid, "loading W4A16", time.ctime(), flush=True)
    with scoring_model(mid, None, len(baseline)) as model:
        first = next(iter(docs["calibration"]))
        # Warm up cuDNN and the quantizer before CUDA Graph capture.
        control = eager(model, docs["calibration"][first], baseline)
        np.testing.assert_array_equal(prior["calibration"][first], control)
        stage_weights(model)
        actual = forward(model, masks, {first: docs["calibration"][first]}, [0])[0, 0]
        np.testing.assert_array_equal(prior["calibration"][first], actual)
        _freeze_json(
            folder / "parity.json",
            dict(
                file=first,
                n=actual.size,
                loss_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
                max_abs=0,
                archive=source["archive"],
            ),
        )
        print(mid, "exact parity", first, time.ctime(), flush=True)
        from boks_measure import experiment

        experiment(root, mid, docs, source, prior, masks, model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=TARGET)
    parser.add_argument("--root", type=Path, default=ROOT)
    a = parser.parse_args()
    run(a.model, a.root)
