# SPDX-License-Identifier: BSD-3-Clause
"""Plot GQA head sensitivity, K5/V3 assignments and matched Qwen3 perplexities."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from ranked_kv_figures import COLORS, LABELS, rows

REPORT = Path(__file__).parent / "experiments/head_kv_gpu"
MODELS = {
    "qwen3_1_7b": ("Qwen3-1.7B", 28),
    "qwen3_4b": ("Qwen3-4B", 36),
    "qwen3_8b": ("Qwen3-8B", 36),
}
METHODS = {
    "early": "Early",
    "fixed": "Layer Fixed",
    "head": "Head",
    "head_weighted": "Head weighted",
}
SPLITS = {
    "validation": ("Validation", "#1766a2", "o"),
    "test": ("Test", "#bc510f", "D"),
}
TIERS = ("low", "medium", "high")
ERRORS = ("low_pct", "medium_pct", "high_pct")
GAINS = ("low_to_medium_pp", "medium_to_high_pp")
PLANS = ("fixed", "head_plan", "head_weighted")
INK, MUTED = "#1d3245", "#43576c"

# Fixed bins keep all three models comparable. Use a separate shade for negative gains.
CUTS = np.array([0.5, 1, 2, 5, 10, 20, 40])
ERROR_MAP = [
    "#f1f7f8",
    "#dcefee",
    "#bae3de",
    "#8fd0c6",
    "#54b2ac",
    "#2b8b8b",
    "#146565",
    "#0d414d",
]
V_MAP = [
    "#81609d",
    "#f8f7f3",
    "#fcead7",
    "#fbd8af",
    "#f9bf7c",
    "#f39948",
    "#df6c21",
    "#b84611",
    "#81320b",
]
K_MAP = [
    "#81609d",
    "#f7f8fa",
    "#e4effb",
    "#caddf2",
    "#9bc0ea",
    "#69a3dc",
    "#367bc2",
    "#215998",
    "#153669",
]


def matrices(folder: Path, n: int) -> dict[str, np.ndarray]:
    data = sorted(
        rows(folder / "heads.csv"), key=lambda r: (int(r["layer"]), int(r["head"]))
    )
    if [(int(r["layer"]), int(r["head"])) for r in data] != list(np.ndindex(n, 8)):
        raise ValueError(f"Missing or duplicate KV head in {folder}")
    arrays = {
        key: np.array([float(r[key]) for r in data]).reshape(n, 8)
        for key in ERRORS + GAINS
    }
    if not all(np.isfinite(a).all() for a in arrays.values()) or any(
        np.any(arrays[k] < 0) for k in ERRORS
    ):
        raise ValueError(f"Invalid attention errors in {folder}")
    for i, key in enumerate(GAINS):
        if not np.allclose(
            arrays[ERRORS[i]] - arrays[ERRORS[i + 1]], arrays[key], atol=1e-6
        ):
            raise ValueError(f"Inconsistent {key} in {folder}")
    for key in ("early", *PLANS):
        values = np.array([TIERS.index(r[key]) for r in data]).reshape(n, 8)
        if list(np.bincount(values.ravel())) != [4 * n, 2 * n, 2 * n]:
            raise ValueError(f"Incorrect H/M/L counts for {folder}/{key}")
        arrays[key] = values
    return arrays


def heatmap(
    ax: Axes, values: np.ndarray, palette: list[str], title: str, show_layers: bool
) -> None:
    n = len(values)
    ax.pcolormesh(
        values,
        cmap=ListedColormap(palette),
        vmin=-0.5,
        vmax=len(palette) - 0.5,
        edgecolors="white",
        linewidth=0.45,
        antialiased=True,
    )
    ax.set_ylim(n, 0)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(8) + 0.5, range(8))
    ax.set_yticks(np.arange(n) + 0.5, range(n))
    ax.tick_params(length=0, labelsize=8.5, labelleft=show_layers, pad=3, colors=MUTED)
    ax.set_title(title, pad=7, fontsize=11, color=INK, weight="bold")
    for y in range(n // 4, n, n // 4):
        ax.axhline(y, lw=1.05, color="#6b8095")
    ax.spines[:].set_visible(False)


def scale(ax: Axes, palettes: list[list[str]]) -> None:
    labels = ["0-0.5", "0.5-1", "1-2", "2-5", "5-10", "10-20", "20-40", "40+"]
    if len(palettes) == 2:
        labels.insert(0, "<0")
    for j, colors in enumerate(palettes):
        for i, color in enumerate(colors):
            ax.bar(i, 1, bottom=j, width=1, color=color, ec="white", lw=0.8)
    ax.set(xlim=(-0.5, len(labels) - 0.5), ylim=(len(palettes), 0))
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks([])
    ax.tick_params(length=0, labelsize=8, colors=MUTED, pad=3)
    ax.spines[:].set_visible(False)


def head_map(report: Path, model_id: str) -> None:
    name, n = MODELS[model_id]
    folder = report / model_id
    data = matrices(folder, n)
    height = 3.1 + n * 0.22
    fig = plt.figure(figsize=(17.6, height))
    fig.text(
        0.036,
        1 - 0.44 / height,
        f"{name}   ·   KV head sensitivity and precision allocation",
        weight="bold",
        size=19,
        color=INK,
    )
    fig.text(
        0.036,
        1 - 0.77 / height,
        f"Rows are layers 0-{n - 1}. Columns are KV heads 0-7.   /   W4A16   /   FP16-KV reference   /   {n * 2} high, {n * 2} medium and {n * 4} low heads",
        color=MUTED,
        size=11,
    )
    blocks = [(0.036, 0.34), (0.414, 0.225), (0.677, 0.313)]
    titles = (
        "Relative attention output error (%)",
        "Error reduction (pp)",
        "Assigned precision   ·   K5/V3",
    )
    for (left, _width), label in zip(blocks, titles, strict=True):
        fig.text(left, 1 - 1.21 / height, label, weight="bold", size=13, color=INK)
    for b, keys in enumerate((ERRORS, GAINS, PLANS)):
        left, width = blocks[b]
        gap = 0.011
        size = (width - gap * (len(keys) - 1)) / len(keys)
        for i, key in enumerate(keys):
            ax = fig.add_axes(
                [left + i * (size + gap), 1.28 / height, size, (height - 3.1) / height]
            )
            if b == 0:
                values = np.searchsorted(CUTS, data[key], side="right")
                heatmap(ax, values, ERROR_MAP, LABELS[TIERS[i]], i == 0)
            elif b == 1:
                values = np.searchsorted(np.r_[0, CUTS], data[key], side="right")
                heatmap(
                    ax,
                    values,
                    [V_MAP, K_MAP][i],
                    ["Low → Medium", "Medium → High"][i],
                    i == 0,
                )
            else:
                heatmap(
                    ax,
                    data[key],
                    [COLORS[t] for t in TIERS],
                    METHODS["head" if key == "head_plan" else key],
                    i == 0,
                )
    for (x, w), palettes in zip(blocks[:2], [[ERROR_MAP], [V_MAP, K_MAP]], strict=True):
        scale(fig.add_axes([x, 0.82 / height, w, 0.25 / height]), palettes)
    fig.legend(
        handles=[Patch(facecolor=COLORS[t], label=LABELS[t]) for t in TIERS],
        loc="center",
        bbox_to_anchor=(0.833, 0.86 / height),
        frameon=False,
        labelcolor=INK,
        ncol=3,
        fontsize=10,
        columnspacing=1.4,
        handlelength=1.2,
    )
    fig.text(
        0.036,
        0.24 / height,
        "Orange shows V2 → V4 gains. Blue shows K4 → K8 gains.   /   Head gives equal weight to each KV head. Head weighted uses its share of FP16-KV output energy within the layer.",
        fontsize=10.5,
        color=MUTED,
    )
    fig.savefig(folder / "head_map.png", dpi=165)
    plt.close(fig)


def scores(folder: Path) -> dict[tuple[str, str], dict[str, float]]:
    records = rows(folder / "comparison.csv")
    data = {
        (r["split"], r["plan"]): {
            k: float(r[k])
            for k in ("mean_nll", "ppl", "local_error_pct", "mean_head_error_pct")
        }
        for r in records
    }
    if len(records) != len(data) or set(data) != {
        (s, m) for s in SPLITS for m in METHODS
    }:
        raise ValueError(f"Invalid plan/split list in {folder}")
    for r in data.values():
        if not all(math.isfinite(x) and x >= 0 for x in r.values()) or not math.isclose(
            math.log(r["ppl"]), r["mean_nll"], abs_tol=1e-9
        ):
            raise ValueError(f"Inconsistent losses in {folder}")
    return data


def quality(report: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.subplots_adjust(left=0.606, right=0.966, top=0.762, bottom=0.172)
    fig.text(
        0.033,
        0.93,
        "Qwen3   ·   K5/V3 quality by allocation method",
        size=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.033,
        0.885,
        "W4A16   /   WikiText-2   /   8 documents per split   /   1,023 targets per document   /   Lower perplexity is better",
        color=MUTED,
        size=11.5,
    )
    for x, title in zip(
        (0.033, 0.145, 0.324, 0.412, 0.503, 0.566, 0.786),
        (
            "Model",
            "Allocation",
            "Layer\nerror (%)",
            "Head\nerror (%)",
            "Validation\nPPL",
            "Test\nPPL",
            "PPL change vs. Layer Fixed (%)",
        ),
        strict=True,
    ):
        fig.text(
            x,
            0.779,
            title,
            ha="left" if x < 0.3 else "center",
            color=INK,
            weight="bold",
            fontsize=10,
        )
    trans = ax.get_yaxis_transform()
    ax.set_ylim(13.5, -0.65)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="x", length=0, labelcolor=MUTED)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.grid(axis="x", alpha=0.2)
    ax.axvline(0, color="#536a7c", lw=1)
    for j, (model_id, (name, _)) in enumerate(MODELS.items()):
        data = scores(report / model_id)
        best = {s: min(data[s, m]["ppl"] for m in METHODS) for s in SPLITS}
        for i, method in enumerate(METHODS):
            y = j * 4.5 + i
            if i == 0:
                ax.text(
                    (0.033 - 0.606) / 0.36,
                    y,
                    name,
                    transform=trans,
                    va="center",
                    color=INK,
                    fontsize=11,
                    weight="bold",
                )
                ax.axhline(
                    y - 0.68,
                    xmin=-1.598,
                    xmax=1.01,
                    color="#c5d2dc",
                    clip_on=False,
                    lw=0.85,
                )
            if method == "fixed":
                ax.axhspan(
                    y - 0.49,
                    y + 0.49,
                    xmin=-1.598,
                    xmax=1.01,
                    color="#f0f4f7",
                    clip_on=False,
                    zorder=0,
                )
            ax.text(
                (0.145 - 0.606) / 0.36,
                y,
                METHODS[method],
                transform=trans,
                va="center",
                color=INK,
                fontsize=11,
            )
            for x, k in zip(
                (0.324, 0.412), ("local_error_pct", "mean_head_error_pct"), strict=True
            ):
                ax.text(
                    (x - 0.606) / 0.36,
                    y,
                    f"{data['test', method][k]:.3f}",
                    transform=trans,
                    ha="center",
                    va="center",
                    color=MUTED,
                    fontsize=11,
                )
            for h, (split, (label, color, marker)) in enumerate(SPLITS.items()):
                value = data[split, method]["ppl"]
                change = 100 * (value / data[split, "fixed"]["ppl"] - 1)
                row = y + (h - 0.5) * 0.36
                ax.hlines(row, 0, change, lw=2, color=color)
                ax.plot(
                    change,
                    row,
                    marker=marker,
                    ms=6,
                    color=color,
                    label=label if i == j == 0 else None,
                )
                ax.text(
                    ((0.503, 0.566)[h] - 0.606) / 0.36,
                    y,
                    f"{value:.4f}",
                    transform=trans,
                    ha="center",
                    va="center",
                    fontsize=11,
                    color=color,
                    weight="bold" if value == best[split] else "normal",
                )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.055), frameon=False, ncol=2)
    fig.text(
        0.033,
        0.091,
        "Calibration errors average over layers or KV heads. Bold indicates minimum PPL in each model and split.",
        fontsize=10.2,
        color=MUTED,
    )
    fig.text(
        0.033,
        0.05,
        "Head weights each KV head equally. Head weighted uses each head's share of reference output energy within its layer.",
        fontsize=10.2,
        color=MUTED,
    )
    fig.savefig(report / "quality.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report-dir", type=Path, default=REPORT)
    p.add_argument("--model-id", choices=tuple(MODELS))
    args = p.parse_args()
    if args.model_id:
        head_map(args.report_dir, args.model_id)
    else:
        for mid in MODELS:
            head_map(args.report_dir, mid)
        quality(args.report_dir)
