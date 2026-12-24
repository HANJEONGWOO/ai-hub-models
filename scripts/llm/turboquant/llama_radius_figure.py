# SPDX-License-Identifier: BSD-3-Clause
"""Compare Llama validation and held-out perplexity against each split's Fixed mask."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

REPORT = Path(__file__).parent / "experiments/llama_radius_gpu"
MODELS = {
    "llama_v3_2_3b_instruct": ("Llama 3.2 3B Instruct", 7),
    "llama_v3_1_8b_instruct": ("Llama 3.1 8B Instruct", 8),
}
OFFSETS = {"minus2": -2, "minus1": -1, "fixed": 0, "plus1": 1, "plus2": 2}
PLANS = (*OFFSETS, "early", "k4v4")
SPLITS = {
    "validation": ("Val. PPL", "#15669c", "o"),
    "test": ("Test PPL", "#b54b13", "D"),
}
INK, MUTED = "#182e42", "#475e70"


def read_scores(folder: Path) -> tuple[dict[tuple[str, str], float], str]:
    winner = json.loads((folder / "selection.json").read_text())["winner"]
    scores = {}
    with (folder / "comparison.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["split"], row["plan"]
            ppl = float(row["ppl"])
            if (
                key in scores
                or key[0] not in SPLITS
                or key[1] not in PLANS
                or not math.isfinite(ppl)
                or ppl < 1
                or not math.isclose(
                    math.log(ppl), float(row["mean_nll"]), abs_tol=1e-10
                )
            ):
                raise ValueError(f"Inconsistent PPL in {folder.name} for {key}")
            scores[key] = ppl
    if (
        len(scores) != len(SPLITS) * len(PLANS)
        or winner not in OFFSETS
        or scores["validation", winner]
        != min(scores["validation", plan] for plan in OFFSETS)
    ):
        raise ValueError(
            f"Incomplete comparisons or incorrect winner for {folder.name}"
        )
    return scores, winner


def draw_panel(
    ax: Axes,
    title: str,
    fixed: int,
    scores: dict[tuple[str, str], float],
    winner: str,
) -> None:
    # Keep numeric labels aligned in axes coordinates regardless of the PPL range.
    labels = ax.get_yaxis_transform()
    ax.text(
        -0.44, -1.68, title, transform=labels, weight="bold", color=INK, fontsize=15
    )
    ax.text(-0.44, -1.13, "K8/V4 layers", transform=labels, weight="bold", color=MUTED)
    ax.text(
        0.5,
        -1.13,
        "PPL change vs Fixed (%)",
        transform=labels,
        ha="center",
        weight="bold",
        color=MUTED,
    )
    for j, (label, color, marker) in enumerate(SPLITS.values()):
        x = 1.18 + 0.37 * j
        ax.plot(
            x - 0.125,
            -1.24,
            marker=marker,
            color=color,
            ms=6,
            transform=labels,
            clip_on=False,
        )
        ax.text(
            x + 0.026,
            -1.13,
            label,
            transform=labels,
            color=color,
            ha="center",
            weight="bold",
        )
    ax.set_ylim(6.72, -0.63)
    ax.set_axisbelow(True)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.tick_params(axis="x", length=0, color=MUTED, labelcolor=MUTED)
    ax.grid(axis="x", color="#d7e1e9", lw=0.7)
    ax.axvline(0, color="#647d91", lw=1)
    ax.axhline(4.6, xmin=-0.44, xmax=1.72, clip_on=False, color="#c9d6e0")
    for i, plan in enumerate(PLANS):
        y = i + (0.22 if plan not in OFFSETS else 0)
        name = {"early": "Early", "k4v4": "K4/V4"}.get(plan)
        if name is None:
            delta = OFFSETS[plan]
            name = f"{fixed + delta}  ({delta:+d})" if delta else f"{fixed}  (Fixed)"
        weight = "bold" if plan == winner else "normal"
        if plan == winner:
            ax.axhspan(
                y - 0.46,
                y + 0.46,
                xmin=-0.48,
                xmax=1.72,
                clip_on=False,
                color="#e5f3ec",
                zorder=0,
            )
        ax.text(
            -0.44,
            y,
            name,
            color=INK,
            transform=labels,
            va="center",
            weight=weight,
            fontsize=11,
        )
        for j, split in enumerate(SPLITS):
            _, color, marker = SPLITS[split]
            value = scores[split, plan]
            change = 100 * (value / scores[split, "fixed"] - 1)
            row = y + (j - 0.5) * 0.34
            ax.hlines(row, 0, change, color=color, lw=1.8)
            ax.plot(change, row, marker=marker, color=color, ms=6, zorder=4)
            ax.text(
                1.18 + 0.37 * j,
                y,
                f"{value:.3f}",
                transform=labels,
                ha="center",
                va="center",
                weight=weight,
                fontsize=11,
                color=color,
            )
    ax.margins(x=0.08)


def plot(report: Path) -> None:
    panels = [read_scores(report / model_id) for model_id in MODELS]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.15), sharex=True)
    fig.subplots_adjust(left=0.123, right=0.825, top=0.699, bottom=0.146, wspace=1.28)
    fig.text(
        0.029,
        0.94,
        "Perplexity across Llama KV allocations",
        color=INK,
        weight="bold",
        fontsize=19,
    )
    fig.text(
        0.029,
        0.885,
        "W4A16   /   WikiText-2   /   1,024-token windows   /   8 bits per K/V pair on average",
        color=MUTED,
        fontsize=11,
    )
    for ax, (title, fixed), (scores, winner) in zip(
        axes, MODELS.values(), panels, strict=True
    ):
        draw_panel(ax, title, fixed, scores, winner)
    fig.text(
        0.029,
        0.037,
        "Green highlights the lowest validation NLL among five candidates. Early and K4/V4 are controls. Negative changes mean lower perplexity.",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(
        report / "quality_comparison.png", dpi=165, bbox_inches="tight", pad_inches=0.22
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    plot(parser.parse_args().report_dir)
