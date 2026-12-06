# SPDX-License-Identifier: BSD-3-Clause
"""Plot isolated HTP attention output and pooled distortion on the frozen calibration cohort."""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from local_kv_attention_scores import ARCHIVE

MODELS = {"qwen3_1_7b": ("1.7B", 28), "qwen3_4b": ("4B", 36), "qwen3_8b": ("8B", 36)}
STATES = ("K4/V2", "K4/V4", "K8/V2", "K8/V4")
COLORS = ("#a14428", "#b98512", "#00739b", "#168066")


def csv_file(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_vectors(out: Path, examples: dict) -> None:
    fig, axes = plt.subplots(
        len(examples),
        1,
        figsize=(10, 2.85 * len(examples) + 0.65),
        squeeze=False,
        constrained_layout=True,
    )
    for ax, (model, data) in zip(axes.flat, examples.items(), strict=True):
        ax.plot(
            data["vectors"]["ref"], color="#273142", lw=1.6, label="FP16 KV", zorder=2
        )
        for state, code, color in zip(
            STATES, ("e42", "e44", "e82", "e84"), COLORS, strict=True
        ):
            ax.plot(data["vectors"][code], label=state, color=color, alpha=0.78, lw=1)
        ax.set(
            xlim=(0, 127),
            ylabel="AV output",
            title=f"Qwen3-{MODELS[model][0]}   ·   layer 0, head 0, token 1023",
        )
        ax.grid(alpha=0.18)
    axes[-1, 0].set_xlabel("Head coordinate")
    axes[0, 0].legend(loc="upper left", ncols=5, frameon=False, fontsize=8)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def draw(out: Path, data: dict) -> None:
    fig, axes = plt.subplots(
        len(data),
        2,
        figsize=(12, 3.35 * len(data) + 0.45),
        sharey="col",
        squeeze=False,
        constrained_layout=True,
    )
    for (ax, group_ax), (model, (layers, groups, _)) in zip(
        axes, data.items(), strict=True
    ):
        title, n = MODELS[model]
        ax.set(
            title=f"Qwen3-{title} · by layer",
            xlabel="Layer (0-based)",
            ylabel="Relative squared error (%)",
            xlim=(-0.5, n - 0.5),
        )
        width = n // 4
        for i in range(1, 4):
            ax.axvline(i * width - 0.5, lw=0.8, color="#ccd4db")
        for j, state in enumerate(STATES):
            ax.plot(
                [r[state] for r in layers],
                label=state,
                marker="o",
                markersize=2.2,
                lw=1.4,
                color=COLORS[j],
            )
            pos = np.arange(4) + (j - 1.5) * 0.20
            group_ax.bar(
                pos,
                [r[state] for r in groups],
                width=0.19,
                color=COLORS[j],
                label=state,
            )
        ax.axhline(0.0, color="#4e5960", ls=":", lw=0.9, label="FP16-KV (0)")
        ax.grid(axis="y", alpha=0.2)
        group_ax.set(
            title=f"Qwen3-{title} · groups of {width} layers",
            ylabel="Mean of layer errors (%)",
            xticks=range(4),
            xticklabels=[
                f"G{g + 1}\n{g * width}-{(g + 1) * width - 1}" for g in range(4)
            ],
        )
        group_ax.grid(axis="y", alpha=0.18)
        ax.legend(ncols=2, fontsize=8, frameon=False)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def draw_plans(out: Path, data: dict) -> None:
    fig, axes = plt.subplots(
        1,
        len(data),
        figsize=(3.9 * len(data) + 0.5, 4.0),
        constrained_layout=True,
        squeeze=False,
    )
    all_values = [p["htp_error_pct"] for _, _, plans in data.values() for p in plans]
    lo, hi = min(all_values), max(all_values)
    for ax, (model, (_, _, plans)) in zip(axes.flat, data.items(), strict=True):
        values = np.full((4, 4), np.nan)
        for p in plans:
            values[int(p["plan"][1]) - 1, int(p["plan"][-1]) - 1] = p["htp_error_pct"]
        im = ax.imshow(
            values,
            cmap="YlGnBu",
            vmin=lo,
            vmax=hi,
            aspect="equal",
            interpolation="nearest",
        )
        mid = lo + 0.58 * (hi - lo)
        for i in range(4):
            for j in range(4):
                val = values[i, j]
                if np.isfinite(val):
                    ax.text(
                        j,
                        i,
                        f"{val:.2f}",
                        ha="center",
                        va="center",
                        color="white" if val > mid else "#172126",
                        fontsize=10,
                    )
        ax.set(
            title=f"Qwen3-{MODELS[model][0]}",
            xticks=range(4),
            yticks=range(4),
            xticklabels=["G1", "G2", "G3", "G4"],
            yticklabels=["G1", "G2", "G3", "G4"],
            xlabel="K4/V4 group",
            ylabel="K8/V4 group",
        )
    fig.colorbar(im, ax=list(axes.flat), shrink=0.64, label="Relative error (%)")
    fig.suptitle(
        "Fixed K5/V3 budget · mean local attention output error (%)", fontsize=13
    )
    fig.savefig(out, dpi=170)
    plt.close(fig)


def gather(
    study: Path, model: str, out: Path
) -> tuple[list[dict], list[dict], list[dict]] | None:
    _, n = MODELS[model]
    root = study / model
    layers, groups, placements, documents = [], [], [], []
    files = []
    controls = []
    manifest = read(root / "data_manifest.json")["windows"]["calibration"]
    gpu_path = (
        ARCHIVE / "relative_kv_20261124"
        if n == 28
        else ARCHIVE / "adjacent_kv_scaling_20261124" / model
    ) / "relative_scores.json"
    gpu = read(gpu_path)
    if gpu["states"] != [[4, 2], [4, 4], [8, 2], [8, 4]]:
        raise ValueError("GPU state order differs")
    runtime = read(study / "device/frozen_htp_runtime.json")
    libraries = {
        name: entry["sha256"]
        for name, entry in runtime["runtime_files"].items()
        if name.endswith(".so")
    }
    native_sha = digest(
        ARCHIVE
        / "uniform_k8_baseline_20261020/native/hexagon-v81/libTurboQuantNative.so"
    )
    count = (16 if n == 28 else 32) * 1024 * 128
    for l in range(n):
        path = root / "attention/results" / f"layer_{l:02d}_0_8.json"
        if not path.exists():
            return None
        rec = read(path)
        log = path.with_suffix(".log")
        device_rows = [
            line.split()[1:]
            for line in log.read_text().splitlines()
            if line.startswith("ATTN ")
        ]
        if (
            rec["log_sha256"] != digest(log)
            or rec["qairt_sha256"] != libraries
            or rec["device_sha256"]["libTurboQuantNative.so"] != native_sha
            or rec["serial"] != runtime["serial"]
            or len(device_rows) != len(manifest)
        ):
            raise ValueError(f"Invalid raw device log or runtime at {path}")
        for doc, (fields, row) in enumerate(zip(device_rows, rec["rows"], strict=True)):
            if [int(fields[0]), int(fields[1])] != [doc, row["n"]] or [
                float(x) for x in fields[2:]
            ] != [row["reference_energy"], *row["error_sums"]]:
                raise ValueError(f"Device output differs from result JSON at {path}")
        if (
            rec["layer"] != l
            or rec["model_id"] != model
            or rec["states"] != list(STATES)
            or [r["tokens_sha256"] for r in rec["rows"]]
            != [m["tokens_sha256"] for m in manifest]
            or any(r["n"] != count for r in rec["rows"])
        ):
            raise ValueError(f"Unexpected HTP metadata: {path}")
        files.append((str(path), digest(path)))
        for i, r in enumerate(rec["rows"]):
            controls.append(rec["device_reference_energy_vs_host_relative_delta"][i])
            documents.append(
                {
                    "model": model,
                    "layer": l,
                    "document": r["file"],
                    "tokens_sha256": r["tokens_sha256"],
                    "element_count": r["n"],
                    "reference_energy": r["reference_energy"],
                    **dict(zip(STATES, r["error_sums"], strict=True)),
                }
            )
        denom = math.fsum(r["reference_energy"] for r in rec["rows"])
        err = [
            100 * math.fsum(r["error_sums"][j] for r in rec["rows"]) / denom
            for j in range(4)
        ]
        layers.append(
            {
                "model": model,
                "layer": l,
                "group": 1 + l // (n // 4),
                "FP16-KV": 0.0,
                **dict(zip(STATES, err, strict=True)),
            }
        )
    for g in range(4):
        lo = g * n // 4
        hi = (g + 1) * n // 4
        groups.append(
            {
                "model": model,
                "group": g + 1,
                "first_layer": lo,
                "last_layer": hi - 1,
                **{
                    s: math.fsum(r[s] for r in layers[lo:hi]) / (hi - lo)
                    for s in ("FP16-KV", *STATES)
                },
            }
        )
    for plan_id, plan in sorted(read(root / "plans.json").items()):
        bits = plan["bits"]
        if len(bits) != n:
            raise ValueError(f"Invalid layer plan {plan_id}")
        states = [f"K{k}/V{v}" for k, v in bits]
        local = math.fsum(layers[i][s] for i, s in enumerate(states)) / n
        old = (
            100
            * math.fsum(
                gpu["relative_errors"][i][STATES.index(s)] for i, s in enumerate(states)
            )
            / n
        )
        placements.append(
            {
                "model": model,
                "plan": plan_id,
                "config_hash": plan["config_hash"],
                "htp_error_pct": local,
                "gpu_error_pct": old,
                "htp_minus_gpu_pp": local - old,
            }
        )
    if len(placements) != 12:
        raise ValueError("Incomplete plan set")
    out.mkdir(parents=True, exist_ok=True)
    csv_file(out / "per_document_error_sums.csv", documents)
    csv_file(out / "per_layer_error_pct.csv", layers)
    csv_file(out / "per_group_error_pct.csv", groups)
    csv_file(out / "per_placement_error_pct.csv", placements)
    _freeze_json(
        out / "provenance.json",
        {
            "input_model": model,
            "dataset_sha256": digest(root / "data_manifest.json"),
            "source_results_sha256": dict(files),
            "prior_gpu_attention_sha256": digest(gpu_path),
            "doc_and_layer_ref_energy_htp_vs_gpu_relative_min": min(controls),
            "doc_and_layer_ref_energy_htp_vs_gpu_relative_max": max(controls),
            "all_layer_state_max_abs_htp_vs_gpu_pp": max(
                abs(layers[i][state] - 100 * gpu["relative_errors"][i][j])
                for i in range(n)
                for j, state in enumerate(STATES)
            ),
            "attention_output": "Per-head AV before output projection; quantized V has been inverse-rotated.",
            "scope": "Paired local Qualcomm HTP attention on identical W4A16 CUDA reference-trajectory Q/K/V.",
            "metric": "100 * sum of squared differences / sum of squared HTP FP16-KV output values; pooled over all 1,024 queries, heads, coordinates and 8 frozen documents for each layer. Depth groups and plans assign equal weight to all layers.",
        },
    )
    return layers, groups, placements


def controls(study: Path, out: Path) -> None:
    archive = study / "attention_tools/archive_control/result.json"
    checks = {
        (m, l): study
        / "attention_tools/padding_control"
        / m
        / f"layer_{l:02d}"
        / "comparison.json"
        for m, (_, n) in MODELS.items()
        for l in (0, n - 1)
    }
    if not archive.is_file() or not all(p.is_file() for p in checks.values()):
        return
    fp = read(archive)
    padding = [read(p) for p in checks.values()]
    for (m, l), p in checks.items():
        base = study / m / "attention/results" / f"layer_{l:02d}_0_8.json"
        if digest(base) != read(p)["compact_result_sha256"]:
            raise ValueError("Padding control refers to a different primary run")
    _freeze_json(
        out / "controls.json",
        {
            "fp16_actual_htp_tap_archive_sha256": fp["source_sha256"],
            "fp16_tap_model": fp["model"],
            "fp16_tap_layer": fp["layer"],
            "fp16_tap_coordinates": fp["coordinates"],
            "fp16_tap_relative_l2": fp["relative_l2"],
            "fp16_tap_max_abs_error": fp["max_abs_error"],
            "fp16_tap_tolerance": fp["historical_relative_l2_tolerance"],
            "fp16_tap_pass": fp["meets_historical_control"],
            "padding_tests": padding,
            "identical_document_state_error_sums": sum(
                x["identical_sums"] for x in padding
            ),
            "compared_document_state_error_sums": sum(
                x["compared_error_sums"] for x in padding
            ),
            "max_padding_delta_pp": max(
                x["max_abs_relative_error_delta_pp"] for x in padding
            ),
            "reference_input_model_files_sha256": {
                m: digest(study / m / "attention/inputs/trajectory_identity.json")
                for m in MODELS
            },
        },
    )


def report(study: Path, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    available, vectors = {}, {}
    for model in MODELS:
        local = out / model
        vector = study / model / "attention/results/example_vector.json"
        if vector.is_file():
            vectors[model] = read(vector)
            local.mkdir(parents=True, exist_ok=True)
            example = vectors[model]
            csv_file(
                local / "example_vector.csv",
                [
                    {
                        "coordinate": j,
                        **{s: y[j] for s, y in example["vectors"].items()},
                    }
                    for j in range(128)
                ],
            )
            plot_vectors(local / "example_vector.png", {model: example})
        info = gather(study, model, local)
        if info:
            available[model] = info
            draw(local / "attention_error.png", {model: info})
            draw_plans(local / "attention_placements.png", {model: info})
    if available:
        summary = []
        for model, (layers, _, plans) in available.items():
            prior = min(plans, key=lambda r: (r["gpu_error_pct"], r["plan"]))
            local = min(plans, key=lambda r: (r["htp_error_pct"], r["plan"]))
            early = next(p for p in plans if p["plan"] == "H1_M2")
            identity = read(out / model / "provenance.json")
            summary.append(
                {
                    "model": model,
                    "layers": len(layers),
                    "calibration_windows": 8,
                    "queries_per_window": 1024,
                    "htp_lowest_local_error_plan": local["plan"],
                    "htp_lowest_error_pct": local["htp_error_pct"],
                    "early_error_pct": early["htp_error_pct"],
                    "gpu_lowest_local_error_plan": prior["plan"],
                    "max_abs_gpu_htp_diff_pp_across_four_states_and_layers": identity[
                        "all_layer_state_max_abs_htp_vs_gpu_pp"
                    ],
                }
            )
        csv_file(out / "summary.csv", summary)
    if len(available) == 3:
        draw(out / "attention_error.png", available)
        draw_plans(out / "attention_placements.png", available)
    if len(vectors) == 3:
        plot_vectors(out / "example_vector.png", vectors)
    controls(study, out)
    print("Complete model reports", list(available), flush=True)
    return list(available)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--watch",
        action="store_true",
        help="Publish each complete model as soon as its last HTP result appears",
    )
    p.add_argument(
        "--wait-controls",
        action="store_true",
        help="Also wait for the full-model reference and six physical-padding HTP controls",
    )
    a = p.parse_args()
    out = a.out or a.root / "attention_report"
    current = report(a.root, out)
    while (a.watch or a.wait_controls) and len(current) < len(MODELS):
        time.sleep(20)
        ready = [
            m
            for m, (_, n) in MODELS.items()
            if (
                a.root / m / "attention" / "results" / f"layer_{n - 1:02d}_0_8.json"
            ).is_file()
        ]
        if ready != current:
            current = report(a.root, out)

    while a.wait_controls and not (out / "controls.json").is_file():
        controls(a.root, out)
        if not (out / "controls.json").is_file():
            time.sleep(20)
