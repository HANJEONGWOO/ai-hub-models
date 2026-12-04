# SPDX-License-Identifier: BSD-3-Clause
"""Plot FP16-KV-relative local attention errors and K5/V3 group allocations."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from compare_cross_model_budgets import read
from group_scaling_plans import verified_layers
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from report_attention_by_depth import STATES, STYLES
from report_local_kv_scores import export_csv

MODELS = {"qwen3_4b": "Qwen3-4B", "qwen3_8b": "Qwen3-8B"}
PRECISIONS = ("k8v4", "k8v2", "k4v4", "k4v2")


def summarize_layers(model: str, prior: Path) -> tuple[list[dict], list[dict]]:
    rows = [{"layer": i, "group": i // 9 + 1, "fp16_kv_pct": 0.0} for i in range(36)]
    for row in verified_layers(prior, model):
        key = STATES[row["k_bits"], row["v_bits"]] + "_pct"
        rows[row["layer"]][key] = 100 * row["relative_error"]
    groups = []
    for g in range(4):
        start = g * 9
        groups.append(
            {
                "group": g + 1,
                "first_layer": start,
                "last_layer": start + 8,
                **{
                    key: math.fsum(row[key] for row in rows[start : start + 9]) / 9
                    for key in ("fp16_kv_pct", *(s + "_pct" for s in PRECISIONS))
                },
            }
        )
    return rows, groups


def draw_depth(out: Path, layer_tables: dict, group_tables: dict) -> None:
    fig, axes = plt.subplots(
        2, 2, figsize=(14.4, 8.4), height_ratios=[1.45, 1], sharey="row"
    )
    fig.subplots_adjust(
        left=0.072, right=0.975, top=0.80, bottom=0.09, hspace=0.44, wspace=0.10
    )
    fig.suptitle(
        "Attention output error across model depth",
        x=0.072,
        ha="left",
        y=0.98,
        size=22,
        weight="bold",
    )
    fig.text(
        0.072,
        0.915,
        "W4A16  ·  FP16-KV reference  ·  8 WikiText-2 calibration windows  ·  CL1024",
        color="#475569",
        size=12,
    )
    handles = []
    group_names = [f"G{i + 1}\n{9 * i}-{9 * i + 8}" for i in range(4)]
    for j, (model, title) in enumerate(MODELS.items()):
        layer_ax, group_ax = axes[:, j]
        rows, groups = layer_tables[model], group_tables[model]
        for start in (0, 18):
            layer_ax.axvspan(start - 0.5, start + 8.5, color="#f0f4f6", zorder=0)
        for end in (8.5, 17.5, 26.5):
            layer_ax.axvline(end, color="#b9c5cc", linewidth=0.8)
        for idx, state in enumerate(PRECISIONS):
            name, color, marker = STYLES[state]
            (line,) = layer_ax.plot(
                [r["layer"] for r in rows],
                [r[state + "_pct"] for r in rows],
                color=color,
                marker=marker,
                ms=3.8,
                lw=1.8,
                label=name,
            )
            if j == 0:
                handles.append(line)
            x = np.arange(4) + (idx - 1.5) * 0.20
            values = [r[state + "_pct"] for r in groups]
            bars = group_ax.bar(x, values, width=0.175, color=color)
            group_ax.bar_label(
                bars,
                labels=[f"{v:.1f}" for v in values],
                padding=2,
                size=8,
                color=color,
            )
        baseline = layer_ax.axhline(
            0, color="#596673", dashes=(4, 2), lw=1.4, label="FP16-KV (0%)"
        )
        if j == 0:
            handles.append(baseline)
        layer_ax.set_title(title, loc="left", weight="bold", size=16)
        layer_ax.set_yscale("symlog", linthresh=1, linscale=0.55)
        ticks = [0, 0.5, 1, 2, 5, 10, 20, 40]
        layer_ax.set(
            ylim=(-0.13, 55),
            xlim=(-0.5, 35.5),
            yticks=ticks,
            yticklabels=[f"{v:g}" for v in ticks],
            xticks=[0, 4, 8, 12, 17, 21, 26, 30, 35],
            xlabel="Layer (zero-based)",
        )
        group_ax.set(
            xticks=np.arange(4),
            xticklabels=group_names,
            ylim=(0, 20.8),
            yticks=[0, 5, 10, 15, 20],
        )
        group_ax.set_title(
            "Mean across nine layers", loc="left", size=12, weight="bold", pad=7
        )
        layer_ax.grid(axis="y", color="#dbe2e8", lw=0.7)
        group_ax.grid(axis="y", color="#dbe2e8", lw=0.7)
        for a in (layer_ax, group_ax):
            a.set_axisbelow(True)
            a.spines[["top", "right", "left"]].set_visible(False)
            a.spines["bottom"].set_color("#b9c5cc")
            a.tick_params(length=0, pad=4)
    axes[0, 0].set_ylabel("Relative squared error (%)")
    axes[1, 0].set_ylabel("Mean relative squared error (%)")
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.069, 0.895),
        ncol=len(handles),
        frameon=False,
        handlelength=2.3,
    )
    fig.text(
        0.072,
        0.022,
        "Layer curves use a linear scale to 1% and a logarithmic scale above 1%. Group means use a linear scale and equal layer weights.",
        size=10,
        color="#475569",
    )
    fig.savefig(out / "attention_error.png", dpi=165)
    plt.close(fig)


def draw_placements(out: Path, rankings: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    fig.subplots_adjust(left=0.08, right=0.88, top=0.78, bottom=0.14, wspace=0.14)
    fig.suptitle(
        "Local attention error for each K5/V3 placement",
        x=0.07,
        ha="left",
        y=0.975,
        size=21,
        weight="bold",
    )
    fig.text(
        0.07,
        0.895,
        "One K8/V4 group, one K4/V4 group, and two K4/V2 groups. Each group has nine layers.",
        size=11.5,
        color="#475569",
    )
    data_values = [
        v for rank in rankings.values() for v in rank["local_error_pct"].values()
    ]
    norm = Normalize(
        vmin=math.floor(min(data_values) * 2) / 2,
        vmax=math.ceil(max(data_values) * 2) / 2,
    )
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#eff1f3")
    for ax, (model, title) in zip(axes, MODELS.items(), strict=True):
        ranked = rankings[model]
        grid = np.full((4, 4), np.nan)
        for i, j in np.ndindex(grid.shape):
            if i != j:
                grid[i, j] = ranked["local_error_pct"][f"H{i + 1}_M{j + 1}"]
        image = ax.imshow(grid, cmap=cmap, norm=norm)
        ax.set(
            xticks=np.arange(4),
            yticks=np.arange(4),
            xticklabels=[f"G{x}" for x in range(1, 5)],
            yticklabels=[f"G{x}" for x in range(1, 5)],
            xlabel="Medium group (K4/V4)",
        )
        ax.set_title(title, loc="left", weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        for i, j in np.ndindex(grid.shape):
            key = f"H{i + 1}_M{j + 1}"
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", color="#9aa7b2")
                continue
            color = "white" if norm(grid[i, j]) > 0.57 else "#122b44"
            ax.text(
                j,
                i,
                f"{grid[i, j]:.3f}" + (" *" if key == ranked["selected"] else ""),
                ha="center",
                va="center",
                weight="bold",
                size=13,
                color=color,
            )
            if key == "H1_M2":
                ax.add_patch(
                    Rectangle(
                        (j - 0.476, i - 0.476),
                        0.952,
                        0.952,
                        fill=False,
                        lw=2.2,
                        ec="#222d35",
                    )
                )
    axes[0].set_ylabel("High group (K8/V4)")
    fig.colorbar(
        image,
        cax=fig.add_axes([0.91, 0.24, 0.015, 0.43]),
        label="Relative squared error (%)",
    )
    fig.text(
        0.07,
        0.047,
        "Outline = Early (H1_M2)     * = lowest local error     — = disallowed overlap",
        size=10.5,
        color="#475569",
    )
    fig.savefig(out / "attention_by_placement.png", dpi=165)
    plt.close(fig)


def export(run: Path, prior: Path, out: Path) -> None:
    layers, groups, rankings = {}, {}, {}
    for model in MODELS:
        layers[model], groups[model] = summarize_layers(model, prior / model)
        rankings[model] = read(run / model / "local_comparison.json")
        plans = read(run / model / "plans.json")
        for name, plan in plans.items():
            values = [
                row[STATES[tuple(state)] + "_pct"]
                for row, state in zip(groups[model], plan["group_states"], strict=True)
            ]
            if not math.isclose(
                math.fsum(values) / 4,
                rankings[model]["local_error_pct"][name],
                rel_tol=1e-14,
            ):
                raise ValueError(f"Group plot values differ from {model}/{name}")
        export_csv(out / model / "layer_errors.csv", layers[model])
        export_csv(out / model / "group_errors.csv", groups[model])
    draw_depth(out, layers, groups)
    draw_placements(out, rankings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    export(args.run_root, args.prior, args.out)
