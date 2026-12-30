# SPDX-License-Identifier: BSD-3-Clause
"""Freeze and check the original DP student before any gain calibration."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from adjacent_kv_inputs import checked
from cfkv_controls import MODELS, SPLITS, hashes, prepare
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_placement_inputs import ARCHIVE, OUT
from dp_sweep_replay import resident
from jkq_measure import cost, restore, save, start
from projection_scoring import scoring_model
from tree_replay import fragments, stage_weights

ROOT = ARCHIVE / "rqcal_20261230"
PRIOR = OUT.parent / "counterfactual_kv_gpu"
TAIL = {"qwen3_1_7b": [[4, 4], [4, 2]], "qwen3_4b": [[4, 2], [8, 4]]}
MUTATION = 191


def checked_old(mid: str) -> tuple:
    plan, ids, identity, _ = prepare(mid)
    prior = PRIOR / mid
    full = read(prior / "complete.json")
    for name, sha in full["hashes"].items():
        checked(prior / name, sha)
    if identity != read(prior / "identity.json") or plan["bits"][-2:] != TAIL[mid]:
        raise ValueError("Unexpected input, evaluator or placement")
    identity.update(
        cfkv=digest(prior / "complete.json"),
        prefix_scripts=hashes("rqcal_prefix", "cfkv_replay", "cfkv_attention"),
    )
    return plan, ids, identity


def previous(mid: str, s: str) -> np.ndarray:
    src = PRIOR / mid
    return restore(src, s, digest(src / "protocol.json"))[0]["L00"]


def common(model: Any) -> dict:
    return {
        "position_ids_cos": model.rope[0][None, None],
        "position_ids_sin": model.rope[1][None, None],
    }


def layer(b: Any, x: torch.Tensor, shared: dict, plan: dict) -> torch.Tensor:
    (source,) = b.inputs - shared.keys()
    return b({source: x, **shared}, set(plan["k8_layers"]), set(plan["v4_layers"]))[
        b.outputs[0]
    ]


def logits(head: Any, x: torch.Tensor) -> torch.Tensor:
    (source,) = head.inputs
    return head({source: x}, set())[head.outputs[0]].reshape(1024, -1)[:-1]


def suffix_change(x: np.ndarray) -> np.ndarray:
    y = x.copy()
    y[MUTATION:] = x[MUTATION:][::-1]
    if y[MUTATION] == x[MUTATION]:
        y[MUTATION] = (int(x[MUTATION]) + 1) % 1000
    return y


def embed(model: Any, docs: dict) -> dict:
    emb = model.parts[0]
    return {
        f: emb(
            {"input_ids": torch.as_tensor(t, device="cuda", dtype=torch.long)[None]},
            set(),
        )[emb.outputs[0]]
        for f, t in docs.items()
    }


@torch.inference_mode()
def student(model: Any, plan: dict, docs: dict) -> tuple:
    stage_weights(model)
    blocks, head = fragments(model)
    shared = common(model)
    states = embed(model, docs)
    before = time.monotonic()
    for i, b in enumerate(blocks):
        if i == len(blocks) - 2:
            prefix = np.stack([h.cpu().numpy() for h in states.values()])
            prefix_s = time.monotonic() - before
        with resident(b):
            for f in docs:
                states[f] = layer(b, states[f], shared, plan)
        if (i + 1) % 8 == 0 or i + 1 == len(blocks):
            print(
                "Student layer",
                i + 1,
                len(blocks),
                round(time.monotonic() - before, 2),
                flush=True,
            )
    scores = []
    with resident(head):
        for f, t in docs.items():
            y = logits(head, states.pop(f))
            loss = F.cross_entropy(
                y,
                torch.as_tensor(t[1:], device="cuda", dtype=torch.long),
                reduction="none",
            )
            scores.append(loss.cpu().numpy())
            del y
    return prefix, np.stack(scores), prefix_s


def cache(
    model: Any, plan: dict, docs: dict, root: Path, mid: str, s: str, sha: str
) -> None:
    folder = root / mid
    dest = folder / "cache"
    check = folder / ("baseline_" + s + ".json")
    if not check.exists():
        extended = docs.copy()
        if s == "calibration":
            extended["mutated"] = suffix_change(next(iter(docs.values())))
        begin = start()
        prefix, scores, prefix_s = student(model, plan, extended)
        timing = cost(begin)
        if s in SPLITS:
            np.testing.assert_array_equal(previous(mid, s), scores[:8])
        if s == "calibration":
            np.testing.assert_array_equal(
                scores[-1, : MUTATION - 1], scores[0, : MUTATION - 1]
            )
        file = dest / (s + ".npy")
        dest.mkdir(parents=True, exist_ok=True)
        with file.open("xb") as stream:
            np.save(stream, prefix, allow_pickle=False)
        save(
            folder,
            "baseline_" + s,
            {"loss": scores},
            dict(
                identity=sha,
                documents=list(extended),
                prefix_s=prefix_s,
                prefix_sha256=digest(file),
                **timing,
            ),
        )
    values, meta = restore(folder, "baseline_" + s, sha)
    checked(dest / (s + ".npy"), meta["prefix_sha256"])
    scores = values["loss"][: len(docs)]
    if s in SPLITS:
        np.testing.assert_array_equal(previous(mid, s), scores)
    print(
        mid,
        s,
        "student PPL",
        np.exp(scores.mean(dtype=np.float64)),
        meta["seconds"],
        flush=True,
    )


@torch.inference_mode()
def run(mid: str, root: Path) -> None:
    print(mid, "verifying sources", time.ctime(), flush=True)
    plan, ids, identity = checked_old(mid)
    folder = root / mid
    sha = _freeze_json(folder / "identity.json", identity)
    with scoring_model(mid, None, len(plan["bits"])) as model:
        for s in ("test", "calibration", "validation"):
            cache(model, plan, ids[s], root, mid, s, sha)
    print(mid, "verified original scores, 24 windows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--root", type=Path, default=ROOT)
    a = parser.parse_args()
    run(a.model, a.root)
