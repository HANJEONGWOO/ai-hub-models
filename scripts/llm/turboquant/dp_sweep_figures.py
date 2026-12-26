# SPDX-License-Identifier: BSD-3-Clause
"""Plot Qwen3 DP assignments and validation-selected budgets at four bits per value."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dp_sweep_search import run_search
from kv_plot_utils import COLORS, LABELS, rows
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).parent / "experiments"
REPORT = ROOT / "dp_sweep_gpu"
MODELS = {
    "qwen3_1_7b": ("Qwen3-1.7B", 28),
    "qwen3_4b": ("Qwen3-4B", 36),
    "qwen3_8b": ("Qwen3-8B", 36),
}
INK, MUTE, BLUE, GREEN = "#193044", "#516579", "#315a91", "#007564"
GOLD, PALE = "#a85c13", "#e9eef3"
TIERS = ("low", "medium", "high")


def scores(folder: Path, ids: list[str]) -> dict:
    data = [r for r in rows(folder / "comparison.csv") if r["plan"] in ids]
    grid = {(r["split"], r["plan"]): r for r in data}
    if len(grid) != len(data) or set(grid) != {
        (split, p) for split in ("validation", "test") for p in ids
    }:
        raise ValueError(f"Incomplete or duplicated scores in {folder}")
    for row in data:
        if int(row["scored_tokens"]) != 8184 or not math.isclose(
            float(row["ppl"]), math.exp(float(row["mean_nll"])), rel_tol=1e-12
        ):
            raise ValueError(f"Inconsistent perplexity in {folder}")
    return grid


def load(folder: Path, ids: list[str]) -> tuple[dict, dict]:
    plans = json.loads((folder / "plans.json").read_text())
    grid = scores(folder, ids)
    n = MODELS[folder.name][1]
    for h, p in enumerate(ids):
        tiers = plans[p]["tiers"]
        if len(tiers) != n or [tiers.count(t) for t in ("high", "medium", "low")] != [
            h,
            n - 3 * h,
            2 * h,
        ]:
            raise ValueError(f"Invalid quotas at {folder}/{p}")
        for split in ("validation", "test"):
            if grid[split, p]["config_hash"] != plans[p]["config_hash"]:
                raise ValueError(f"Unmatched {split} score at {folder}/{p}")
    return plans, grid


def style(ax: plt.Axes) -> None:
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTE, length=0, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=PALE)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def layer_error_table(folder: Path, layers: list[dict], selected: list[str]) -> None:
    half = len(layers) // 2
    fig, axes = plt.subplots(1, 2, figsize=(13, 1.6 + 0.33 * (half + 1)))
    fig.subplots_adjust(
        left=0.025,
        right=0.975,
        top=1 - 1.17 / fig.get_figheight(),
        bottom=0.04,
        wspace=0.055,
    )
    fig.text(
        0.025,
        0.92,
        f"{MODELS[folder.name][0]}   ·   Relative attention output error by layer",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.025,
        0.86,
        f"Relative squared error vs. FP16-KV (%)   /   Colors show the DP assignment selected by coarse-to-fine search (H={selected.count('high')}).",
        fontsize=11,
        color=MUTE,
    )
    for ax, start in zip(axes, (0, half), strict=True):
        ax.set_axis_off()
        body = []
        for i in range(start, start + half):
            values = [float(layers[i][t + "_error_pct"]) for t in TIERS]
            body.append([i, *(f"{v:.3f}" for v in values), selected[i].title()])
        table = ax.table(
            cellText=body,
            colLabels=["Layer", "L · K4/V2", "M · K4/V4", "H · K8/V4", "Selected"],
            colWidths=[0.13, 0.21, 0.21, 0.21, 0.24],
            cellLoc="center",
            bbox=(0, 0, 1, 1),
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10.5)
        for (i, j), cell in table.get_celld().items():
            cell.set(edgecolor="white", linewidth=0.8)
            if i == 0:
                cell.set_facecolor(INK)
                cell.set_text_props(weight="bold", color="white")
                continue
            tier = selected[start + i - 1]
            if j in (1 + TIERS.index(tier), 4):
                cell.set_facecolor(COLORS[tier])
                cell.set_text_props(
                    weight="bold", color="white" if tier == "high" else INK
                )
            else:
                cell.set_facecolor(PALE if i % 2 else "#f7f9fb")
                cell.set_text_props(color=INK)
    fig.savefig(folder / "layer_error_table.png", dpi=155)
    plt.close(fig)


def allocation(folder: Path, ids: list[str], plans: dict, ctf: int, full: int) -> None:
    name, n = MODELS[folder.name]
    layers = sorted(rows(folder / "layers.csv"), key=lambda r: int(r["layer"]))
    depth = range(n)
    if [int(r["layer"]) for r in layers] != list(depth):
        raise ValueError(f"Incomplete layers in {folder}")
    fig, (gain, grid) = plt.subplots(
        2, 1, figsize=(15, 8), sharex=True, height_ratios=(2, 3)
    )
    fig.subplots_adjust(left=0.145, right=0.98, top=0.82, bottom=0.11, hspace=0.24)
    fig.text(
        0.04,
        0.925,
        f"{name}   ·   Joint DP layer assignments",
        weight="bold",
        fontsize=17,
        color=INK,
    )
    fig.text(
        0.04,
        0.865,
        "DP minimizes the sum of relative attention errors for each quota. Each column corresponds to one layer.",
        fontsize=11,
        color=MUTE,
    )
    fig.legend(
        handles=[Patch(color=COLORS[t], label=LABELS[t]) for t in COLORS],
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.97),
        frameon=False,
        labelcolor=INK,
    )
    style(gain)
    for tier, transition, label, marker in (
        ("high", "medium_to_high", "Medium → High", "s"),
        ("medium", "low_to_medium", "Low → Medium", "o"),
    ):
        values = [float(r[f"gain_{transition}_pp"]) for r in layers]
        gain.plot(depth, values, color=COLORS[tier], marker=marker, ms=4, label=label)
    gain.set_yscale("symlog", linthresh=1, linscale=0.5)
    ticks = [0, 1, 2, 5, 10, 20, 40]
    gain.set_yticks(ticks, labels=ticks)
    gain.set_ylabel("Attention error reduction\n(percentage points)", color=INK)
    gain.legend(loc="upper right", ncol=2, frameon=False, labelcolor=INK)
    labels = []
    for h, p in enumerate(ids):
        tag = " + ".join(t for t, x in (("CTF", ctf), ("Full", full)) if h == x)
        labels.append(f"{tag}   H={h}" if tag else f"H={h}")
        tiers = plans[p]["tiers"]
        grid.bar(
            depth, 0.94, width=0.96, bottom=h - 0.47, color=[COLORS[t] for t in tiers]
        )
        for i, tier in enumerate(tiers):
            grid.text(
                i,
                h,
                tier[0].upper(),
                ha="center",
                va="center",
                fontsize=8,
                weight="bold",
                color="white" if tier == "high" else INK,
            )
    grid.set(xlim=(-0.5, n - 0.5), ylim=(len(ids) - 0.5, -0.5))
    grid.set_xticks(depth, labels=depth)
    grid.set_yticks(range(len(ids)), labels=labels)
    grid.xaxis.tick_top()
    grid.tick_params(colors=INK, length=0, pad=6, labelsize=9)
    grid.spines[:].set_visible(False)
    for h, color in ((full, GOLD), (ctf, GREEN)):
        grid.get_yticklabels()[h].set(color=color, weight="bold")
    fig.text(
        0.04,
        0.03,
        "CTF = coarse-to-fine, Full = exhaustive over H.   /   Both select by validation NLL.   /   Gain scale is logarithmic above 1 pp.",
        color=MUTE,
        fontsize=10,
    )
    fig.savefig(folder / "layer_allocation.png", dpi=155)
    plt.close(fig)
    layer_error_table(folder, layers, plans[ids[ctf]]["tiers"])


def plot(report: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.subplots_adjust(
        left=0.07, right=0.985, top=0.82, bottom=0.335, wspace=0.22, hspace=0.43
    )
    fig.text(
        0.035,
        0.94,
        "Qwen3   ·   DP allocation at an average of four index bits per K or V element",
        weight="bold",
        fontsize=18,
        color=INK,
    )
    summary = []
    for col, (model, (name, n)) in enumerate(MODELS.items()):
        folder = report / model
        ids = [f"h{h:02d}" for h in range(n // 3 + 1)]
        x = range(len(ids))
        plans, grid = load(folder, ids)
        search = run_search({p: float(grid["validation", p]["mean_nll"]) for p in ids})
        if search != json.loads((folder / "search.json").read_text()):
            raise ValueError(f"Search mismatch for {model}")
        trace = search["coarse_to_fine"]
        ctf = ids.index(trace["winner"])
        full = ids.index(search["exhaustive"]["winner"])
        allocation(folder, ids, plans, ctf, full)
        selected = plans[ids[ctf]]
        summary.append(
            [
                name,
                f"{trace['count']} / {len(ids)}",
                f"{ctf} / {n - 3 * ctf} / {2 * ctf}",
                f"{selected['key_average_bits']:.3f} / {selected['value_average_bits']:.3f}",
                f"{selected['local_error_pct']:.4f}%",
                *(
                    f"{float(grid[s, ids[ctf]]['ppl']):.4f}"
                    for s in ("validation", "test")
                ),
            ]
        )
        for j, split in enumerate(("validation", "test")):
            ax = axes[j, col]
            style(ax)
            values = [float(grid[split, p]["ppl"]) for p in ids]
            ax.plot(x, values, "o-", ms=4, color=BLUE, label="DP allocation by H")
            if j == 0:
                visited = [ids.index(p) for p in trace["visited"]]
                ax.scatter(
                    visited,
                    [values[i] for i in visited],
                    s=65,
                    facecolor="none",
                    edgecolor=GREEN,
                    zorder=3,
                    label="CTF validation probes",
                )
            ax.scatter(
                full,
                values[full],
                marker="s",
                s=240,
                facecolor="none",
                edgecolor=GOLD,
                zorder=3,
                label="Full sweep winner",
            )
            ax.scatter(
                ctf,
                values[ctf],
                marker="*",
                s=160,
                color=GREEN,
                zorder=4,
                label="Coarse-to-fine winner (CTF)",
            )
            ax.set_xticks(x, labels=x)
            ax.margins(x=0.065, y=0.12)
            if not col:
                ax.set_ylabel(f"{split.title()} PPL", color=INK, weight="bold")
            if not j:
                ax.set_title(
                    name, loc="left", color=INK, weight="bold", pad=24, fontsize=14
                )
            else:
                ax.set_xlabel("High layers (H)", color=MUTE)
            caption = f"CTF H={ctf}   {values[ctf]:.4f}       Full H={full}   {values[full]:.4f}"
            if ctf == full:
                caption = f"Both searches    H={ctf}   ·   {values[ctf]:.4f}"
                if split == "test":
                    lowest = min(x, key=values.__getitem__)
                    caption = f"H={ctf}   {values[ctf]:.4f}      Test minimum   H={lowest}   {values[lowest]:.4f}"
            ax.text(
                0,
                1.045,
                caption,
                transform=ax.transAxes,
                color=INK,
                fontsize=10,
            )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.027, 0.927),
        ncol=4,
        frameon=False,
        fontsize=11,
        labelcolor=INK,
    )
    fig.text(
        0.035,
        0.22,
        "Coarse-to-fine selections   ·   H = K8/V4, M = K4/V4, L = K4/V2",
        fontsize=13,
        weight="bold",
        color=INK,
    )
    panel = fig.add_axes((0.035, 0.078, 0.93, 0.12))
    panel.axis("off")
    table = panel.table(
        cellText=summary,
        colLabels=[
            "Model",
            "Probes / total",
            "H / M / L",
            "Mean K / V bits",
            "Attention error",
            "Validation PPL",
            "Test PPL",
        ],
        cellLoc="center",
        bbox=(0, 0, 1, 1),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if i == 0 else PALE if i % 2 else "#f7f9fb")
        cell.set_text_props(
            color="white" if i == 0 else INK,
            weight="bold" if i == 0 or j == 6 else "normal",
        )
    fig.text(
        0.035,
        0.03,
        "W4A16   /   CL1024   /   Lower PPL is better. Both searches choose H by validation NLL. Test minima are shown for reference only.",
        fontsize=10.5,
        color=MUTE,
    )
    fig.savefig(report / "budget_sweep.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    plot(parser.parse_args().report_dir)
