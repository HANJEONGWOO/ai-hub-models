# SPDX-License-Identifier: BSD-3-Clause
"""Show layer masks, cache budgets and matched test perplexity side by side."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from dp_placement_report import METHODS, MODELS
from kv_plot_utils import COLORS, rows
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

NAMES = (
    "Qwen3-1.7B",
    "Qwen3-4B",
    "Qwen3-8B",
    "Llama 3.2 3B Instruct",
    "Llama 3.1 8B Instruct",
)
LABELS = ("Odd", "Boundary", "DP Fixed", "DP + CTF")
INK, MUTE, EMPH = "#162d47", "#53647b", "#006954"
TINT = {
    (8, 2): "#8561ad",
    (8, 4): COLORS["high"],
    (4, 4): COLORS["medium"],
    (4, 2): COLORS["low"],
}


def plot(folder: Path) -> None:
    plans = json.loads((folder / "manifest.json").read_text())
    scores = {
        (r["model"], r["method"]): float(r["ppl"]) for r in rows(folder / "summary.csv")
    }
    fig = Figure(figsize=(12.6, 11), facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.04, 0.02, 0.92, 0.96])
    ax.set_xlim(0, 58)
    ax.set_ylim(50, 0)
    ax.axis("off")

    def put(
        x: float,
        y: float,
        s: str,
        size: float = 10,
        *,
        tone: str = INK,
        bold: bool = False,
        align: str = "left",
    ) -> None:
        ax.text(
            x,
            y,
            s,
            color=tone,
            fontsize=size,
            weight="bold" if bold else "normal",
            ha=align,
            va="center",
        )

    put(0, 1.2, "KV precision by layer and test perplexity", 21, bold=True)
    put(
        0,
        2.85,
        "W4A16   /   RTX 3090   /   1,024 tokens per window   /   8 test windows per model   /   4 bits per value on average",
        11,
        tone=MUTE,
    )
    for i, ((k, v), color) in enumerate(TINT.items()):
        x = i * 10.1
        ax.add_patch(Rectangle((x, 3.97), 0.9, 0.82, fc=color))
        put(x + 1.3, 4.38, ("PU-" if k == 8 else "") + f"K{k}/V{v}", 10, bold=True)
    put(57.8, 4.38, "Lower PPL is better", 10, tone=EMPH, bold=True, align="right")
    for i, (mid, name) in enumerate(zip(MODELS, NAMES, strict=True)):
        y = 6.35 + i * 8.12
        ax.axhline(y - 0.71, color="#d2dce7", lw=1)
        masks = plans[mid]["plans"]
        n = len(masks["fixed"]["bits"])
        put(0, y + 0.25, name, 13.5, bold=True)
        put(
            19.8,
            y + 0.25,
            f"{n} layers   ·   {masks['fixed']['cache_bytes'] / 2**20:g} MiB KV",
            10,
            tone=MUTE,
        )
        put(48.0, y + 0.25, "Mean K / V", 10, bold=True, align="center")
        put(57.8, y + 0.25, "Test PPL", 10, bold=True, align="right")
        put(0, y + 1.48, "Layer ID", 8.6, tone=MUTE)
        for j in [*range(0, n, 4), n - 1]:
            put(7.7 + j * 0.94, y + 1.48, str(j), 8.6, tone=MUTE, align="center")
        best = min(scores[mid, p] for p in METHODS)
        for r, (p, label) in enumerate(zip(METHODS, LABELS, strict=True)):
            cy = y + 2.7 + r * 1.33
            mask = masks[p]
            put(0, cy, label, 10.5)
            for j, bits in enumerate(mask["bits"]):
                ax.add_patch(
                    Rectangle(
                        (7.27 + 0.94 * j, cy - 0.45), 0.86, 0.90, fc=TINT[tuple(bits)]
                    )
                )
            put(
                48,
                cy,
                f"{mask['k_mean']:.2f} / {mask['v_mean']:.2f}",
                10.5,
                align="center",
            )
            value = scores[mid, p]
            put(
                57.8,
                cy,
                f"{value:.4f}",
                11.5,
                tone=EMPH if value == best else INK,
                bold=value == best,
                align="right",
            )
    ax.axhline(46.4, color="#d2dce7", lw=1)
    put(
        0,
        47.48,
        "Odd and Boundary use V2 throughout. DP Fixed uses K5/V3 on average. DP + CTF selects the budget by validation NLL.",
        10,
        tone=MUTE,
    )
    put(
        0,
        48.82,
        "All methods use the same test tokens within each model. Test sets differ across model groups. Green marks the lowest observed PPL.",
        10,
        tone=MUTE,
    )
    fig.savefig(folder / "placements.png", dpi=160)


def intervals(folder: Path) -> None:
    """Show the change from each control, preserving the NLL pairing by document."""
    data = {
        (r["model"], r["control"]): r
        for r in rows(folder / "paired.csv")
        if r["method"] == "ctf"
    }
    fig = Figure(figsize=(13, 5.2), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(
        0.03,
        0.91,
        "How much did DP + CTF reduce test perplexity?",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.03,
        0.84,
        "Positive values favor DP + CTF. Each panel uses its own percentage scale.",
        fontsize=11,
        color=MUTE,
    )
    for i, (control, label) in enumerate(zip(METHODS[:3], LABELS[:3], strict=True)):
        ax = fig.add_axes([0.19 + 0.275 * i, 0.235, 0.235, 0.49])
        ax.set_title(f"vs. {label}", color=INK, size=13, weight="bold", pad=10)
        ax.axvline(0, color="#647386", lw=1, ls="--")
        ax.set_ylim(4.50, -0.75)
        ax.set_yticks(range(5), NAMES if not i else [""] * 5)
        ax.tick_params(axis="both", colors=INK, labelsize=10, length=0, pad=7)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e9eef4")
        for j, mid in enumerate(MODELS):
            r = data[mid, control]
            # PPL reduction is a decreasing transform of the paired NLL difference.
            lo, hi = [-100 * math.expm1(float(r[k])) for k in ("upper_95", "lower_95")]
            value = float(r["ppl_reduction_pct"])
            color = MUTE if lo <= 0 <= hi else (EMPH if lo > 0 else "#a9432e")
            ax.plot([lo, hi], [j, j], "|-", lw=2, ms=8, color=color)
            ax.plot(value, j, "o", ms=7, color=color)
            ax.text(
                value,
                j - 0.17,
                f"{value:+.2f}%",
                ha="center",
                va="bottom",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.25},
                color=color,
                size=10,
                weight="bold",
            )
        ax.margins(x=0.14)
        ax.locator_params(axis="x", nbins=5)
    fig.text(
        0.03,
        0.092,
        "Intervals use 20,000 paired bootstrap draws over eight documents per model. Gray intervals include zero.",
        fontsize=10,
        color=MUTE,
    )
    fig.text(
        0.03,
        0.042,
        "All methods share the same input tokens within each model. The three model groups use different test sets.",
        fontsize=10,
        color=MUTE,
    )
    fig.savefig(folder / "paired.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    target = parser.parse_args().folder
    plot(target)
    intervals(target)
