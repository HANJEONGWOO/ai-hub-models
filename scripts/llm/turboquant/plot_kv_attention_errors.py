# SPDX-License-Identifier: BSD-3-Clause
"""Plot the three KV precision tiers from published GPU calibration tables."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from kv_plot_utils import COLORS, rows
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parent / "experiments"
MODELS = {
    "qwen3": (
        ("Qwen3-1.7B", 28, "relative_kv/attention_by_depth/layers.csv"),
        ("Qwen3-4B", 36, "group_kv_scaling/qwen3_4b/layer_errors.csv"),
        ("Qwen3-8B", 36, "group_kv_scaling/qwen3_8b/layer_errors.csv"),
    ),
    "llama": (
        (
            "Llama 3.2 3B Instruct",
            28,
            "llama_kv_attention_gpu/llama_v3_2_3b_instruct/layers.csv",
        ),
        (
            "Llama 3.1 8B Instruct",
            32,
            "llama_kv_attention_gpu/llama_v3_1_8b_instruct/layers.csv",
        ),
    ),
}
SERIES = (
    ("k8v4_pct", "K8/V4", COLORS["high"], "s"),
    ("k4v4_pct", "K4/V4", COLORS["medium"], "o"),
    ("k4v2_pct", "K4/V2", "#687480", "^"),
)
INK = "#1e3045"
MUTED = "#495e71"
LIMITS = (0.2, 65)


def draw(ax: Axes, name: str, count: int, source: str) -> None:
    data = rows(ROOT / source)
    depth = [int(row["layer"]) for row in data]
    if depth != list(range(count)):
        raise ValueError(f"Missing, reordered or duplicate layers in {source}")
    for column, label, color, marker in SERIES:
        # The archived ratios have already been converted to percentages.
        values = [float(row[column]) for row in data]
        if not all(math.isfinite(v) and LIMITS[0] < v < LIMITS[1] for v in values):
            raise ValueError(f"Invalid or off-scale measurements for {name} {label}")
        ax.plot(
            depth,
            values,
            label=label,
            color=color,
            marker=marker,
            lw=2,
            ms=5.8,
            markeredgewidth=0.6,
            markeredgecolor="white",
        )

    ax.set_title(name, loc="left", weight="bold", size=14, color=INK, pad=9)
    ax.set_yscale("log")
    ticks = [0.25, 0.5, 1, 2, 5, 10, 20, 50]
    ax.set_yticks(ticks, [f"{v:g}%" for v in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks(depth)
    ax.set(xlim=(-0.4, count - 0.6), ylim=LIMITS)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c5d0da")
    ax.tick_params(axis="both", labelsize=10, colors=MUTED, length=0, pad=6)
    ax.grid(axis="y", color="#dfe6ed", linewidth=0.8)
    ax.set_axisbelow(True)


def plot(models: tuple[tuple[str, int, str], ...]) -> Figure:
    n = len(models)
    height = 1.34 + 3.18 * n
    fig, panels = plt.subplots(n, 1, figsize=(12, height), squeeze=False)
    fig.subplots_adjust(
        left=0.071,
        right=0.979,
        top=1 - 1.31 / height,
        bottom=0.64 / height,
        hspace=0.38,
    )
    for ax, model in zip(panels[:, 0], models, strict=True):
        draw(ax, *model)
    fig.text(
        0.032,
        1 - 0.36 / height,
        "Relative Attention Output Error",
        fontsize=19,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.032,
        1 - 0.65 / height,
        "Squared error relative to FP16-KV output energy    ·    Log scale    ·    W4A16    ·    CL1024",
        size=11,
        color=MUTED,
    )
    fig.legend(
        *panels[0, 0].get_legend_handles_labels(),
        loc="center right",
        bbox_to_anchor=(0.985, 1 - 0.34 / height),
        frameon=False,
        ncols=3,
        labelcolor=INK,
        fontsize=12,
        columnspacing=1.5,
        handlelength=2.1,
        handletextpad=0.55,
    )
    fig.text(0.525, 0.11 / height, "Layer index", ha="center", size=11, color=MUTED)
    return fig


def render(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (
        plt.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}),
        PdfPages(output / "attention_output_error.pdf") as pdf,
    ):
        for family, models in MODELS.items():
            fig = plot(models)
            fig.savefig(output / f"{family}.png", dpi=165)
            plt.close(fig)
            for model in models:
                fig = plot((model,))
                pdf.savefig(fig)
                plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "attention_output_error")
    render(parser.parse_args().output)
