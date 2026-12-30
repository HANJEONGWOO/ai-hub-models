# SPDX-License-Identifier: BSD-3-Clause
"""Pin the original attention DP+CTF plans, W4A16 runtime and WikiText windows."""

from __future__ import annotations

import hashlib

from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from dp_placement_inputs import ARCHIVE, DP, OUT
from projection_plans import archived
from projection_score_inputs import SOURCE, historical

PRIOR = OUT.parent / "tree_dp_gpu"
ROOT = ARCHIVE / "jkq_20261230"
MODELS = {
    "qwen3_1_7b": (28, 9, 19.3136),
    "qwen3_8b": (36, 11, 12.3252),
    "qwen3_4b": (36, 10, 16.8220),
    "llama_v3_2_3b_instruct": (28, 5, 14.3323),
    "llama_v3_1_8b_instruct": (32, 0, 9.7068),
}


def inputs(mid: str) -> tuple:
    n, h, target = MODELS[mid]
    prior = PRIOR / mid
    manifest = read(prior / "complete.json")
    checked(prior / "identity.json", manifest["identity"])
    previous = read(prior / "identity.json")
    for name, sha in manifest["hashes"].items():
        checked(prior / name, sha)
    grid, windows, ids, _, controls = historical(mid)
    cal, _, ref = archived(mid)
    source = (
        DP / mid / "windows.json"
        if mid.startswith("qwen")
        else SOURCE / mid / "data_manifest.json"
    )
    w = read(source)
    windows["calibration"] = (w if mid.startswith("qwen") else w["windows"])[
        "calibration"
    ]
    ids["calibration"] = cal
    hashes = {
        s: {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in docs.items()}
        for s, docs in ids.items()
    }
    if (
        hashes != previous["tokens"]
        or len({d["document_sha256"] for s in hashes for d in windows[s]}) != 24
        or any(
            {d["file"]: d["tokens_sha256"] for d in windows[s]} != hashes[s]
            for s in hashes
        )
    ):
        raise ValueError("Overlapping documents or different token windows")
    mask = grid[f"h{h:02d}"]
    if (
        grid != ref
        or len(mask["bits"]) != n
        or mask != read(OUT / "manifest.json")[mid]["plans"]["ctf"]
        or mask != read(prior / "plans.json")["A"][f"h{h:02d}"]
        or manifest["summary"]["A_h"] != h
        or round(controls["ctf"], 4) != target
    ):
        raise ValueError("Frozen attention allocation or PPL changed")
    return (
        mask,
        ids,
        dict(
            model=mid,
            plan=mask,
            windows={s: windows[s] for s in hashes},
            prior_sha256=digest(prior / "complete.json"),
            baseline_ppl=controls["ctf"],
        ),
    )


def validate_runtime(mid: str, auth: dict) -> None:
    if auth != read(PRIOR / mid / "identity.json")["runtime"]:
        raise ValueError("Scoring runtime or W4A16 source changed")


if __name__ == "__main__":
    for model in MODELS:
        mask, _, data = inputs(model)
        print(model, mask["config_hash"], data["baseline_ppl"], flush=True)
