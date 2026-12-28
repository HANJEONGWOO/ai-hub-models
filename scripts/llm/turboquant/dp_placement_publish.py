# SPDX-License-Identifier: BSD-3-Clause
"""Verify raw test losses and archive the five matched GPU comparisons."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_placement_common import plan
from dp_placement_inputs import ARCHIVE, DP, OUT, REPORTS, ROOT, TOOLS
from dp_placement_report import METHODS, MODELS, publish
from dp_sweep_evaluate import raw_path, verify_score
from dp_sweep_search import _simulate
from dp_sweep_summary import _rows
from report_local_kv_scores import export_csv


def audit_model(root: Path, model: str) -> tuple[dict, list, list]:
    dest = root / model
    qwen = model.startswith("qwen")
    identity = read(dest / "identity.json")
    if identity["model"] != model:
        raise ValueError("Model mismatch")
    for f, sha in identity["scripts"].items():
        checked(TOOLS / f, sha)
    config = read(dest / "plans.json")
    rows = _rows(dest / "document_nll.csv")
    validation = []
    if qwen:
        checked(dest / "source.json", identity["source"])
        window_file = DP / model / "windows.json"
        checked(window_file, identity["windows"])
        windows = read(window_file)
        selection = read(DP / model / "search.json")["coarse_to_fine"]
        if (
            config != identity["plans"]
            or selection["winner"] != identity["selection"]["ctf"]
        ):
            raise ValueError("Changed Qwen mask or winner")
        witness = raw_path(dest, "test", "ctf", windows["test"][0]["file"])
        expected = next(
            float(r["nll_sum"])
            for r in rows
            if r["method"] == "ctf" and r["file"] == windows["test"][0]["file"]
        )
    else:
        prior = REPORTS / "llama_radius_gpu" / model
        checked(prior / "scoring_identity.json", identity["source"])
        window_file = prior.parent / "data_manifest.json"
        checked(
            window_file, read(prior / "scoring_identity.json")["data_manifest_sha256"]
        )
        manifest = read(window_file)
        calibration = REPORTS / "llama_kv_attention_gpu" / model
        checked(
            calibration / "data_manifest.json",
            manifest["calibration_manifest_sha256"][model],
        )
        checked(calibration / "relative_scores.json", identity["calibration_sha256"])
        windows = {
            **manifest["windows"],
            "calibration": read(calibration / "data_manifest.json")["windows"][
                "calibration"
            ],
        }
        selection = read(dest / "selection.json")
        if selection["evaluation"] != digest(dest / "identity.json"):
            raise ValueError("Llama evaluator mismatch")
        checked(dest / "validation.csv", selection["validation_sha256"])
        validation = _rows(dest / "validation.csv")
        grid = identity["grid"]
        metrics = {}
        for name in selection["visited"]:
            group = [r for r in validation if r["method"] == name]
            if [r["tokens_sha256"] for r in group] != [
                d["tokens_sha256"] for d in windows["validation"]
            ] or any(r["config_hash"] != grid[name]["config_hash"] for r in group):
                raise ValueError(
                    "Missing or different Llama validation masks or tokens"
                )
            metrics[name] = math.fsum(float(r["nll_sum"]) for r in group) / 8184
        # Reproduce the choices using only the windows that were actually scored.
        available = {key: metrics.get(key) for key in grid}
        result = _simulate("coarse_to_fine", available)
        if metrics != selection["validation"] or any(
            selection[k] != v for k, v in result.items()
        ):
            raise ValueError("Llama validation search mismatch")
        fixed = f"h{len(config['fixed']['bits']) // 4:02d}"
        if config != {
            **identity["controls"],
            "fixed": grid[fixed],
            "ctf": grid[result["winner"]],
        }:
            raise ValueError("Llama test masks differ from selection")
        f = windows["validation"][0]["file"]
        witness = raw_path(dest, "validation", "parity", f)
        expected = next(
            float(r["nll_sum"])
            for r in _rows(prior / "document_nll.csv")
            if r["split"] == "validation" and r["plan"] == "fixed" and r["file"] == f
        )
    for key in ("document_sha256", "tokens_sha256"):
        cohorts = [
            {d[key] for d in windows[s]} for s in ("calibration", "validation", "test")
        ]
        if any(len(c) != 8 for c in cohorts) or len(set.union(*cohorts)) != 24:
            raise ValueError(f"Incomplete or overlapping {key} in {model}")
    if read(witness)["nll_sum"] != expected:
        raise ValueError("Reference replay NLL differs from prior")
    for method in METHODS:
        if plan(method, config[method]["bits"]) != config[method]:
            raise ValueError("Invalid cache or precision plan")
    for split, table in (("validation", validation), ("test", rows)):
        docs = {d["file"]: d["tokens_sha256"] for d in windows[split]}
        for row in table:
            name, f = row["method"], row["file"]
            p = config[name] if split == "test" else identity["grid"][name]
            if row["source"] == "new":
                raw = raw_path(dest, split, name, f)
                key = dict(evaluation=digest(dest / "identity.json"))
                if qwen:
                    key["method"] = name
                else:
                    key["selection_sha256"] = (
                        digest(dest / "selection.json") if split == "test" else None
                    )
            else:
                kind, original = row["source"].split("/")
                study = {
                    "dp_sweep_gpu": "dp_sweep_20261226",
                    "llama_radius_gpu": "llama_radius_20261222",
                }[kind]
                raw = raw_path(ARCHIVE / study / model, split, original, f)
                if qwen:
                    key = dict(
                        evaluation=read(dest / "source.json")["dp_identity"],
                        plan=p["config_hash"],
                        stage=split,
                        tokens_sha256=docs[f],
                    )
                else:
                    key = dict(evaluation=identity["source"], plan=original)
            checked(raw, row["raw_sha256"])
            value = read(raw)
            if not qwen:
                key.update(
                    config_hash=p["config_hash"], split=split, tokens_sha256=docs[f]
                )
            verify_score(value, {**key, "file": f})
            if (
                row["model"] != model
                or row["config_hash"] != p["config_hash"]
                or row["tokens_sha256"] != docs[f]
                or int(row["scored_tokens"]) != 1023
                or value["nll_sum"] != float(row["nll_sum"])
                or value["nll_sum"] / value["scored_tokens"] != float(row["mean_nll"])
                or int(row["cache_bytes"]) != p["cache_bytes"]
                or any(float(row[key]) != p[key] for key in ("k_mean", "v_mean"))
            ):
                raise ValueError(f"Incorrect raw score in {raw}")
    return (
        dict(
            plans=config,
            search=selection,
            identity_sha256=digest(dest / "identity.json"),
            source_sha256=identity["source"],
            windows_sha256=digest(window_file),
            witness=dict(
                file=read(witness)["file"], nll_sum=expected, raw_sha256=digest(witness)
            ),
            scripts=identity["scripts"],
        ),
        rows,
        validation,
    )


def collect(root: Path, out: Path) -> None:
    results, documents, validation = {}, [], []
    for m in MODELS:
        info, test, val = audit_model(root, m)
        results[m] = info
        documents.extend(test)
        validation.extend(val)
    out.mkdir(parents=True, exist_ok=True)
    export_csv(out / "document_nll.csv", documents)
    export_csv(out / "llama_validation.csv", validation)
    _freeze_json(out / "manifest.json", results)
    publish(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    collect(args.root, args.output)
