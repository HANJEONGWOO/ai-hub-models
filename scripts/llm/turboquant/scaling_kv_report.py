# SPDX-License-Identifier: BSD-3-Clause
"""Verify calibration, validation rankings and masks for one model, then export CSVs."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from report_local_kv_scores import export_csv
from scaling_kv_plans import EXPERIMENTS, QUOTAS, build_plans


def layer_rows(root: Path, docs: list[dict], scores: dict, layers: int) -> list[dict]:
    energies, errors = [], []
    for doc in docs:
        file = doc["file"]
        path = root / "calibration" / Path(file).with_suffix(".json")
        row = read(path)
        if (
            row["tokens_sha256"] != doc["tokens_sha256"]
            or row["file"] != file
            or row["states"] != scores["states"]
            or row["reference_passes"] != 1
            or row["identity"] != scores["scoring_identity"]
            or digest(path) != scores["documents_sha256"][file]
        ):
            raise ValueError(f"Invalid calibration row: {path}")
        energies.append(row["reference_energy"])
        errors.append(row["error_sums"])
    if np.shape(energies) != (8, layers) or np.shape(errors) != (8, layers, 4):
        raise ValueError("Incomplete calibration layer/state coverage")
    energy = np.sum(energies, axis=0, dtype=np.float64)
    numerator = np.sum(errors, axis=0, dtype=np.float64)
    relative = numerator / (energy[:, None] + scores["epsilon"])
    if (
        scores["epsilon"] != 1e-12
        or not np.array_equal(energy, scores["reference_energy"])
        or not np.array_equal(numerator, scores["error_sums"])
        or not np.array_equal(relative, scores["relative_errors"])
    ):
        raise ValueError(
            "Document statistics do not reproduce layer-level relative errors"
        )
    return [
        {
            "model_id": scores["model_id"],
            "layer": i,
            "k_bits": k,
            "v_bits": v,
            "reference_energy": energy[i],
            "sum_squared_error": numerator[i, j],
            "relative_error": relative[i, j],
        }
        for i in range(layers)
        for j, (k, v) in enumerate(scores["states"])
    ]


def summarize_plan(
    root: Path, plan: dict, docs: list[dict], identity: str
) -> tuple[dict, list[dict]]:
    name = plan["plan_id"]
    rows = []
    for doc in docs:
        filename = Path(doc["file"]).with_suffix(".json")
        path = root / "nll/validation" / name / filename
        raw = read(path)
        expected = {
            "evaluation": identity,
            "plan": plan["config_hash"],
            "stage": "validation",
            "tokens_sha256": doc["tokens_sha256"],
            "file": doc["file"],
            "scored_tokens": doc["scored_tokens"],
        }
        loss, n = raw["nll_sum"], raw["scored_tokens"]
        if (
            any(raw[k] != v for k, v in expected.items())
            or not math.isfinite(loss)
            or loss < 0
            or n != 1023
            or not math.isclose(raw["mean_nll"], loss / n, rel_tol=1e-12)
        ):
            raise ValueError(f"Invalid raw score: {path}")
        if raw["source_kind"] == "alias":
            source = root / "nll/validation" / raw["source_plan_id"] / filename
            original = read(source)
            if (
                source == path
                or original["source_kind"] != "new"
                or digest(source) != raw["source_raw_sha256"]
                or any(original[k] != v for k, v in expected.items())
                or original["nll_sum"] != loss
            ):
                raise ValueError(f"Invalid source for aliased mask: {path}")
        elif raw["source_kind"] != "new":
            raise ValueError(f"Unexpected source of full-model score: {path}")
        rows.append(
            {
                "model_id": plan["model_id"],
                "plan_id": name,
                "file": doc["file"],
                "title": doc["title"],
                "tokens_sha256": doc["tokens_sha256"],
                "config_hash": plan["config_hash"],
                "nll_sum": loss,
                "scored_tokens": n,
                "mean_nll": loss / n,
                "ppl": math.exp(loss / n),
                "source_kind": raw["source_kind"],
                "source_plan_id": raw.get("source_plan_id", ""),
                "source_raw_sha256": raw.get("source_raw_sha256", ""),
                "raw_sha256": digest(path),
            }
        )
    tokens = sum(r["scored_tokens"] for r in rows)
    nll = math.fsum(r["nll_sum"] for r in rows)
    reused = sum(r["source_kind"] == "alias" for r in rows)
    return {
        "documents": {r["file"]: r["mean_nll"] for r in rows},
        "mean_nll": nll / tokens,
        "ppl": math.exp(nll / tokens),
        "nll_sum": nll,
        "scored_tokens": tokens,
        "reused": reused,
        "new": len(rows) - reused,
    }, rows


def report(model_id: str, root: Path, out: Path, prior: Path) -> None:
    protocol = read(root / "protocol.json")
    scores = read(root / "relative_scores.json")
    calibration = read(root / "relative_scoring_identity.json")
    inputs = read(root / "data_identity.json")
    evaluation = read(root / "evaluation_identity.json")
    ident = digest(root / "evaluation_identity.json")
    for field, filename in (
        ("weights_manifest_sha256", "weight_identity.json"),
        ("protocol_sha256", "protocol.json"),
        ("plans_sha256", "plans.json"),
        ("data_identity_sha256", "data_identity.json"),
        ("relative_scores_sha256", "relative_scores.json"),
    ):
        if evaluation[field] != digest(root / filename):
            raise ValueError(f"NLL evaluation used a different {filename}")
    result = read(root / "validation_result.json")
    windows = inputs["windows"]
    historical = read(prior / "data_manifest.json")["windows"]
    if (
        protocol["shared_protocol_sha256"]
        != digest(EXPERIMENTS / "adjacent_kv_scaling/protocol.json")
        or inputs["protocol_sha256"] != digest(root / "protocol.json")
        or inputs["data_manifest_sha256"] != digest(prior / "data_manifest.json")
        or evaluation["model_id"] != model_id
        or evaluation["data_manifest_sha256"] != inputs["data_manifest_sha256"]
        or scores["scoring_identity"] != digest(root / "relative_scoring_identity.json")
        or scores["reference_passes"] != 8
        or calibration["model_id"] != model_id
        or calibration["data_identity_sha256"] != evaluation["data_identity_sha256"]
        or calibration["protocol_sha256"] != evaluation["protocol_sha256"]
        or calibration["weights_identity_sha256"]
        != evaluation["weights_manifest_sha256"]
        or calibration["architecture"] != inputs["model"]["architecture"]
        or inputs["model_id"] != model_id
        or any(
            windows[split] != historical[split] or len(windows[split]) != 8
            for split in ("calibration", "validation")
        )
        or result["identity"] != ident
    ):
        raise ValueError("Model, cohort or evaluation identity differs")
    for docs in windows.values():
        for doc in docs:
            if (
                doc["tokens"] != 1024
                or digest(prior / "assets" / doc["file"]) != doc["tokens_sha256"]
            ):
                raise ValueError(f"Changed input window: {doc['file']}")
    layers = layer_rows(root, windows["calibration"], scores, protocol["num_layers"])
    plans = read(root / "plans.json")
    if plans != build_plans(model_id, protocol, scores) or set(plans) != set(
        result["summaries"]
    ):
        raise ValueError(
            "Frozen candidates do not match calibration, allocation or validation"
        )

    summaries, documents = {}, []
    for name, plan in sorted(plans.items()):
        summary, rows = summarize_plan(root, plan, windows["validation"], ident)
        saved = result["summaries"][name]
        if (
            any(saved[k] != v for k, v in summary.items())
            or summary["scored_tokens"] != 8184
        ):
            raise ValueError(f"Full-model result does not reproduce for {name}")
        summaries[name] = summary
        documents.extend(rows)
    anchor = protocol["anchor"]
    order = sorted(
        plans, key=lambda name: (summaries[name]["mean_nll"], name != anchor, name)
    )
    winner = order[0]
    if (
        result["ranking"] != order
        or result["selected"] != winner
        or result["selected_config_hash"] != plans[winner]["config_hash"]
        or any(
            result[k] != sum(s[k] for s in summaries.values())
            for k in ("new", "reused")
        )
    ):
        raise ValueError("Candidate ranking or provenance disagrees with the raw data")
    comparison = []
    for rank, name in enumerate(order, 1):
        p, s = plans[name], summaries[name]
        matched = summaries[f"early_{len(p['k8_layers']):02d}"]
        comparison.append(
            {
                "model_id": model_id,
                "rank": rank,
                "plan_id": name,
                "k8_count": len(p["k8_layers"]),
                "v4_count": len(p["v4_layers"]),
                "mean_k_bits": p["key_average_bits"],
                "mean_v_bits": p["value_average_bits"],
                "k8_layers": " ".join(map(str, p["k8_layers"])),
                "v4_layers": " ".join(map(str, p["v4_layers"])),
                "sum_relative_error": p["sum_relative_error"],
                **{k: v for k, v in s.items() if k != "documents"},
                "nll_minus_anchor": s["mean_nll"] - summaries[anchor]["mean_nll"],
                "nll_minus_matched_early": s["mean_nll"] - matched["mean_nll"],
                "documents_better_than_matched_early": sum(
                    v < matched["documents"][k] for k, v in s["documents"].items()
                ),
                "allocated_cache_bytes": p["allocated_cache_bytes"],
                "config_hash": p["config_hash"],
            }
        )
    export_csv(out / "comparison.csv", comparison)
    export_csv(out / "document_nll.csv", documents)
    export_csv(out / "layer_scores.csv", layers)
    _freeze_json(
        out / "selected_plan.json",
        {
            **plans[winner],
            "selected_mean_nll": summaries[winner]["mean_nll"],
            "selected_ppl": summaries[winner]["ppl"],
            "scored_tokens": summaries[winner]["scored_tokens"],
            "evaluation_sha256": ident,
            "validation_result_sha256": digest(root / "validation_result.json"),
            "relative_scores_sha256": digest(root / "relative_scores.json"),
            "plans_sha256": digest(root / "plans.json"),
        },
    )
    print(
        f"{model_id} {winner} NLL={summaries[winner]['mean_nll']:.8f} PPL={summaries[winner]['ppl']:.8f}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", choices=QUOTAS, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior", type=Path)
    args = parser.parse_args()
    report(
        args.model_id,
        args.root,
        args.out,
        args.prior or args.root.parent.parent / "relative_kv_20261124",
    )
