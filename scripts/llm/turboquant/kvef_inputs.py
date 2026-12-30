# SPDX-License-Identifier: BSD-3-Clause
"""Identify the unmodified attention-error DP controls, graphs and token windows."""

from __future__ import annotations

import hashlib
from pathlib import Path

from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from dp_placement_common import plan as make_plan
from dp_placement_inputs import ARCHIVE, DP, OUT
from kv_plot_utils import rows
from projection_plans import archived
from projection_score_inputs import historical

# Only the A control, never an interaction- or projection-derived plan.
PRIOR = OUT.parent / "tree_dp_gpu"
ROOT = ARCHIVE / "kvef_20261230"
MODELS = {"qwen3_1_7b": (28, 9, 19.3136), "qwen3_4b": (36, 10, 16.8220)}
BASE_SCRIPTS = (
    "kvef_inputs",
    "kvef_baseline",
    "dp_sweep_replay",
    "tree_replay",
    "allocation_offline_model",
    "projection_scoring",
    "dp_placement_inputs",
)


def script_hashes(names: tuple) -> dict:
    return {name: digest(Path(__file__).with_name(name + ".py")) for name in names}


def controls(mid: str, config: str, split: str) -> dict:
    return {
        r["file"]: float(r["nll_sum"])
        for r in rows(PRIOR / mid / "document_nll.csv")
        if r["method"] == "A" and r["split"] == split and r["config_hash"] == config
    }


def validate(record: dict) -> None:
    mid = record["model"]
    n, h, target = MODELS[mid]
    prior = PRIOR / mid
    checked(prior / "complete.json", record["prior_sha256"])
    manifest = read(prior / "complete.json")
    for name in ("identity.json", "plans.json", "document_nll.csv"):
        checked(prior / name, manifest["hashes"][name])
    old = read(prior / "identity.json")
    plan = record["plan"]
    windows = record["windows"]
    hashes = {
        s: {d["file"]: d["tokens_sha256"] for d in docs} for s, docs in windows.items()
    }
    if (
        plan != make_plan("ctf", plan["bits"])
        or plan != read(OUT / "manifest.json")[mid]["plans"]["ctf"]
        or plan != read(prior / "plans.json")["A"][f"h{h:02d}"]
        or len(plan["bits"]) != n
        or [plan["bits"].count(b) for b in ([8, 4], [4, 4], [4, 2])]
        != [h, n - 3 * h, 2 * h]
        or plan["cache_bytes"] != n * 1024 * 8 * 132
        or record["runtime"] != old["runtime"]
        or record["scripts"] != script_hashes(BASE_SCRIPTS)
        or round(record["baseline_ppl"], 4) != target
        or hashes != old["tokens"]
        or len({d["document_sha256"] for docs in windows.values() for d in docs}) != 24
        or len({v for d in hashes.values() for v in d.values()}) != 24
    ):
        raise ValueError("Changed model, allocation, token window, split or evaluator")


def inputs(mid: str) -> tuple:
    from projection_scoring import authenticate

    prior = PRIOR / mid
    grid, windows, ids, _, control = historical(mid)
    cal, _, ref = archived(mid)
    windows["calibration"] = read(DP / mid / "windows.json")["calibration"]
    ids["calibration"] = cal
    for split, docs in ids.items():
        if list(docs) != [w["file"] for w in windows[split]] or any(
            x.shape != (1024,)
            or hashlib.sha256(x.tobytes()).hexdigest() != w["tokens_sha256"]
            for x, w in zip(docs.values(), windows[split], strict=True)
        ):
            raise ValueError("Token bytes or order changed")
    if grid != ref:
        raise ValueError("Unexpected plan grid")
    plan = grid[f"h{MODELS[mid][1]:02d}"]
    identity = dict(
        model=mid,
        plan=plan,
        windows={s: windows[s] for s in ids},
        runtime=authenticate(mid),
        prior_sha256=digest(prior / "complete.json"),
        baseline_ppl=control["ctf"],
        scripts=script_hashes(BASE_SCRIPTS),
    )
    validate(identity)
    return identity, ids
