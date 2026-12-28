# SPDX-License-Identifier: BSD-3-Clause
"""Replay PU-K8 static placements against the frozen Qwen DP sweep test windows."""

from __future__ import annotations

import argparse
from pathlib import Path

from adjacent_kv_inputs import checked
from allocation_offline_model import Model
from compare_cross_model_budgets import digest, read
from cross_model_plans import MODELS, _freeze_json
from dp_placement_common import CONTROLS, controls, finish, plan, record, tokens
from dp_placement_inputs import ARCHIVE, DATA, DP, ROOT, TOOLS
from dp_sweep_evaluate import raw_path, verify_score
from dp_sweep_replay import replay
from dp_sweep_summary import PRIMARY, _rows, validated
from gain_kv_evaluate import SMALL, load_model, load_small_model

STATIC = ARCHIVE / "cross_model_pu_budget_20261120"


def evaluate(mid: str, root: Path, model: Model | None = None) -> None:
    folder, dest = DP / mid, root / mid
    prior = ARCHIVE / "dp_sweep_20261226" / mid
    src = read(dest / "source.json")
    checked(TOOLS / "dp_placement_inputs.py", src["verification_sha256"])
    for f in (folder, prior):
        checked(f / "evaluation_identity.json", src["dp_identity"])
    checked(folder / "windows.json", src["windows_sha256"])
    grid, _, _, search = validated(folder)
    choice = search[PRIMARY]["winner"]
    picked = read(folder / "selected_plan.json")
    if grid[choice] != picked:
        raise ValueError("Validation selection mismatch")
    n = len(picked["bits"])
    names = {"fixed": f"h{n // 4:02d}", "ctf": choice}
    plans = {k: plan(k, b) for k, b in controls(n).items()}
    manifest = read(STATIC / "selection_protocol.json")["plan_files_sha256"]
    for method, placement in CONTROLS.items():
        filename = f"plans/{mid}/k6_v2_{placement}.json"
        checked(STATIC / filename, manifest[filename])
        old = read(STATIC / filename)
        if old["model_id"] != mid or any(
            old[k] != plans[method][k]
            for k in ("bits", "config_hash", "k8_layers", "v4_layers")
        ):
            raise ValueError("Historical PU-K8 mask mismatch")
    docs = read(folder / "windows.json")["test"]
    data = tokens(DATA / mid / "assets", docs)
    table = {
        (x["plan"], x["file"]): x
        for x in _rows(folder / "document_nll.csv")
        if x["split"] == "test"
    }
    results = {}
    for method, name in names.items():
        p = plans[method] = plan(method, grid[name]["bits"])
        for doc in docs:
            f = doc["file"]
            published = table[name, f]
            raw = raw_path(prior, "test", name, f)
            checked(raw, published["raw_sha256"])
            loss = read(raw)
            verify_score(
                loss,
                dict(
                    plan=p["config_hash"],
                    evaluation=src["dp_identity"],
                    file=f,
                    tokens_sha256=doc["tokens_sha256"],
                    stage="test",
                ),
            )
            if loss["nll_sum"] != float(published["nll_sum"]):
                raise ValueError("Archived NLL mismatch")
            results[method, f] = record(
                mid, method, p, doc, "dp_sweep_gpu/" + name, raw, loss
            )
    identity = _freeze_json(
        dest / "identity.json",
        dict(
            model=mid,
            source=digest(dest / "source.json"),
            selection=names,
            plans=plans,
            windows=src["windows_sha256"],
            scripts={
                f: digest(TOOLS / f)
                for f in (
                    "dp_placement_qwen.py",
                    "dp_placement_common.py",
                    "dp_sweep_replay.py",
                )
            },
        ),
    )
    first = docs[0]["file"]
    keys = [("ctf", first), *((m, f) for f in data for m in CONTROLS)]
    pending = [key for key in keys if not raw_path(dest, "test", *key).exists()]
    if pending:
        if model is None:
            model = (
                load_small_model(ARCHIVE) if mid == SMALL else load_model(ARCHIVE, mid)
            )
        for (m, f), stats in replay(model, plans, data, pending):
            _freeze_json(
                raw_path(dest, "test", m, f),
                dict(**stats, evaluation=identity, method=m, file=f),
            )
    for m, f in keys:
        raw = raw_path(dest, "test", m, f)
        stats = read(raw)
        verify_score(stats, dict(evaluation=identity, method=m, file=f))
        if m == "ctf":
            if stats["nll_sum"] != results[m, f]["nll_sum"]:
                raise ValueError("Selection witness differs from DP replay")
            print("Exact reference NLL", mid, f, stats["nll_sum"], flush=True)
        else:
            d = next(x for x in docs if x["file"] == f)
            results[m, f] = record(mid, m, plans[m], d, "new", raw, stats)
    finish(root, mid, plans, docs, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    evaluate(args.model, args.root)
