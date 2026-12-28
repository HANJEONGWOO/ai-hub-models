# SPDX-License-Identifier: BSD-3-Clause
"""Compare local attention and downstream effects at the same frozen CTF mask."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from dp_placement_figure import INK, MUTE, NAMES
from dp_placement_report import MODELS
from kv_plot_utils import rows
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def plot(folder: Path) -> None:
    pairs = {
        (r["model"], r["method"]): r
        for r in rows(folder / "paired.csv")
        if r["control"] == "baseline"
    }
    errors = {
        (r["model"], r["method"]): float(r["reduction_vs_ctf_pct"])
        for r in rows(folder / "attention.csv")
    }
    fig = Figure(figsize=(13.2, 6.9), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(
        0.028,
        0.922,
        "Effect of fitting the value decoder at a fixed KV allocation",
        weight="bold",
        size=19,
        color=INK,
    )
    fig.text(
        0.028,
        0.866,
        "Reduction from the original decoder on eight test documents per model. Positive values indicate improvement.",
        size=11.5,
        color=MUTE,
    )
    palette = {"layer": "#ad5e16", "head": "#12669b"}
    a, b = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.18, right=0.967, bottom=0.184, top=0.762, wspace=0.18)
    for col, (ax, title) in enumerate(
        ((a, "Attention output MSE reduction (%)"), (b, "Test PPL reduction (%)"))
    ):
        ax.set_title(title, weight="bold", color=INK, size=12, pad=13)
        ax.axvline(0, color="#8995a4", ls="--", lw=1.1)
        ax.spines[:].set_visible(False)
        ax.set_yticks(range(5), NAMES if not col else [""] * 5)
        ax.set_ylim(4.52, -0.55)
        ax.tick_params(length=0, pad=8, colors=INK, labelsize=10.3)
        ax.locator_params(axis="x", nbins=6)
        for y in (0.5, 1.5, 2.5, 3.5):
            ax.axhline(y, color="#dce3eb", lw=0.9)
        for i, mid in enumerate(MODELS):
            for method, offset in (("layer", -0.19), ("head", 0.19)):
                y = i + offset
                color = palette[method]
                if not col:
                    value = errors[mid, method]
                    ax.barh(y, value, height=0.23, color=color)
                    right = max(0, value)
                else:
                    row = pairs[mid, method]
                    value = float(row["ppl_reduction_pct"])
                    left, right = [
                        -100 * math.expm1(float(row[k]))
                        for k in ("upper_95", "lower_95")
                    ]
                    ax.plot([left, right], [y, y], "|-", lw=1.5, ms=7, color=color)
                    ax.plot(value, y, "o", ms=6, color=color)
                label = f"{value:+.4f}%" if 0 < abs(value) < 0.005 else f"{value:+.2f}%"
                ax.annotate(
                    label,
                    (right, y),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9.6,
                    weight="bold",
                    color=color,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.1),
                )
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + 0.18 * (hi - lo))
    fig.text(
        0.029, 0.068, "●  Layer-wise", weight="bold", color=palette["layer"], size=11
    )
    fig.text(
        0.165, 0.068, "●  KV head-wise", weight="bold", color=palette["head"], size=11
    )
    fig.text(
        0.325,
        0.068,
        "PPL intervals use 20,000 paired document bootstrap samples (95% confidence).",
        color=MUTE,
        size=10.5,
    )
    fig.savefig(folder / "centroid_effect.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
