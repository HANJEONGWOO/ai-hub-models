# SPDX-License-Identifier: BSD-3-Clause
"""Score joint DP allocations on the same archived Qwen W4A16 CUDA windows."""

from __future__ import annotations

import argparse
import fcntl
import math
import time
from pathlib import Path

import numpy as np
import torch
from adjacent_kv_inputs import checked
from allocation_offline_model import Model
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_sweep_plans import MODELS, REPORT, STUDY, prepare
from dp_sweep_replay import replay
from dp_sweep_search import run_search
from dp_sweep_summary import _rows
from evaluate_group_kv import summarize
from flexible_gain_kv_evaluate import verified_inputs
from gain_kv_evaluate import SMALL, TOOLS, load_model, load_small_model
from refinement_data import ARCHIVE
from report_local_kv_scores import export_csv

BASE = "flexible_gain_kv_20261206"


def verify_score(row: dict, key: dict) -> None:
    if (
        any(row[k] != v for k, v in key.items())
        or row["scored_tokens"] != 1023
        or not math.isfinite(row["nll_sum"])
        or row["nll_sum"] <= 0
        or not math.isclose(row["mean_nll"], row["nll_sum"] / 1023, rel_tol=1e-12)
    ):
        raise ValueError(f"Invalid document score: {key}")


def raw_path(root: Path, split: str, name: str, file: str) -> Path:
    return root / "nll" / split / name / Path(file).with_suffix(".json")


@torch.inference_mode()
def verify_replay(
    model: Model, plans: dict, tokens: dict, file: str, root: Path, center: str
) -> dict:
    """Check edge cases against the original scorer and the archived center score."""
    names = ["h00", center, max(k for k in plans if k.startswith("h"))]
    cached = raw_path(root, "validation", center, file)
    original = {center: read(cached)["nll_sum"]} if cached.exists() else {}
    for name in names:
        if name in original:
            continue
        p = plans[name]
        stats, logits = model.score(
            tokens[file], p["k8_layers"], v4_layers=p["v4_layers"]
        )
        del logits
        original[name] = stats["nll_sum"]
    tested = {
        key[0]: s["nll_sum"]
        for key, s in replay(
            model, plans, {file: tokens[file]}, [(k, file) for k in names]
        )
    }
    if tested != original:
        raise ValueError(
            f"Replay differs from canonical scoring: {tested} vs {original}"
        )
    print("Exact NLL parity", original, flush=True)
    return {
        "file": file,
        "source_nll_sum": original,
        "replay_nll_sum": tested,
        "archived_mask": center if cached.exists() else None,
    }


def inputs(mid: str, archive: Path, prior: tuple | None) -> tuple:
    root, output = archive / STUDY / mid, REPORT / mid
    plans = prepare(mid, archive)
    source = archive / BASE / mid
    controls = read(source / "plans.json")
    cohorts, baseline, _ = prior or verified_inputs(source, archive, mid, controls)
    windows = read(output / "windows.json")
    cal = read(root / "calibration_identity.json")
    if (
        any(windows[s] != cohorts[s] for s in ("validation", "test"))
        or cal["calibration_token_hashes"]
        != [d["tokens_sha256"] for d in windows["calibration"]]
        or any(
            len({d[field] for group in windows.values() for d in group}) != 24
            for field in ("document_sha256", "tokens_sha256")
        )
    ):
        raise ValueError("Changed or overlapping Qwen windows")
    published = read(
        REPORT.parent / "flexible_gain_kv_gpu" / mid / "scoring_identity.json"
    )
    if baseline != {k: v for k, v in published.items() if k != "identity_sha256"}:
        raise ValueError("Different CUDA environment or source experiment")
    scripts = {
        name: digest(TOOLS / name)
        for name in (
            "dp_sweep_plans.py",
            "dp_sweep_evaluate.py",
            "dp_sweep_replay.py",
            "dp_sweep_search.py",
            "allocation_offline_model.py",
            "select_mixed_layers.py",
        )
    }
    ident = dict(
        model_id=mid,
        source=baseline,
        scripts=scripts,
        calibration_sha256=digest(root / "calibration_identity.json"),
        protocol_sha256=digest(REPORT / "protocol.json"),
        plans_sha256=cal["plans_sha256"],
        windows_sha256=_freeze_json(output / "windows.json", windows),
    )
    sha = _freeze_json(root / "evaluation_identity.json", ident)
    _freeze_json(output / "evaluation_identity.json", ident)
    plans.update({k: controls[k] for k in ("early", "fixed")})
    return plans, cohorts, sha


def evaluate(
    mid: str, archive: Path, model: Model | None = None, prior: tuple | None = None
) -> None:
    root, output = archive / STUDY / mid, REPORT / mid
    plans, cohorts, sha = inputs(mid, archive, prior)
    center = f"h{plans['h00']['num_layers'] // 4:02d}"
    manifest = output / "document_nll.csv"
    published = (
        {
            (row["split"], row["plan"], row["file"]): row["raw_sha256"]
            for row in _rows(manifest)
        }
        if manifest.is_file()
        else {}
    )
    documents, comparison = [], []
    for split in ("validation", "test"):
        docs = cohorts[split]
        keys, tokens, pending = {}, {}, []
        for doc in docs:
            file = doc["file"]
            data = archive / BASE / mid / "assets" / file
            checked(data, doc["tokens_sha256"])
            tokens[file] = np.fromfile(data, dtype="<i4")
            for name, plan in plans.items():
                key = dict(
                    stage=split,
                    file=file,
                    plan=plan["config_hash"],
                    tokens_sha256=doc["tokens_sha256"],
                    evaluation=sha,
                )
                keys[name, file] = key
                path = raw_path(root, split, name, file)
                if path.exists():
                    if published:
                        checked(path, published[split, name, file])
                    verify_score(read(path), key)
                else:
                    pending.append((name, file))
        print(mid, split, len(pending), "new scores", flush=True)
        if pending:
            if model is None:
                model = (
                    load_small_model(archive)
                    if mid == SMALL
                    else load_model(archive, mid)
                )
            with (root.parent / "cuda.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if split == "validation" and not (root / "parity.json").exists():
                    parity = verify_replay(
                        model, plans, tokens, docs[0]["file"], root, center
                    )
                    _freeze_json(root / "parity.json", parity)
                start = time.monotonic()
                for (name, file), stats in replay(model, plans, tokens, pending):
                    row = {**keys[name, file], **stats, "source_kind": "new"}
                    verify_score(row, keys[name, file])
                    _freeze_json(raw_path(root, split, name, file), row)
                print(
                    split,
                    "replay seconds",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        if (root / "parity.json").exists():
            _freeze_json(output / "parity.json", read(root / "parity.json"))
        scores = {}
        for name, plan in plans.items():
            records = []
            for doc in docs:
                file = doc["file"]
                path = raw_path(root, split, name, file)
                row = read(path)
                verify_score(row, keys[name, file])
                records.append(row)
                documents.append(
                    dict(
                        split=split,
                        plan=name,
                        file=file,
                        title=doc["title"],
                        tokens_sha256=doc["tokens_sha256"],
                        scored_tokens=row["scored_tokens"],
                        nll_sum=row["nll_sum"],
                        mean_nll=row["mean_nll"],
                        ppl=math.exp(row["mean_nll"]),
                        config_hash=plan["config_hash"],
                        source_kind=row["source_kind"],
                        raw_sha256=digest(path),
                    )
                )
            agg = summarize(records)
            agg.pop("documents")
            comparison.append(
                dict(
                    split=split,
                    plan=name,
                    local_error_pct=plan["local_error_pct"],
                    config_hash=plan["config_hash"],
                    **agg,
                )
            )
            if name.startswith("h"):
                scores[name] = agg["mean_nll"]
            print(
                mid,
                split,
                name,
                "NLL",
                round(agg["mean_nll"], 6),
                "PPL",
                round(agg["ppl"], 4),
                flush=True,
            )
        if split == "validation":
            search = run_search(scores)
            for folder in (root, output):
                _freeze_json(folder / "search.json", search)
                for method, target in (
                    ("coarse_to_fine", "selected_plan"),
                    ("exhaustive", "exhaustive_plan"),
                ):
                    _freeze_json(
                        folder / (target + ".json"), plans[search[method]["winner"]]
                    )
            export_csv(root / "validation.csv", comparison)
            print(
                mid,
                "frozen",
                [(k, v["winner"], v["count"]) for k, v in search.items()],
                flush=True,
            )
    for folder in (root, output):
        export_csv(folder / "document_nll.csv", documents)
        export_csv(folder / "comparison.csv", comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    evaluate(args.model, args.archive)
