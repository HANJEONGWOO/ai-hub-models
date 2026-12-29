# SPDX-License-Identifier: BSD-3-Clause
"""Plot paired mask changes, full H sweeps and Spearman rank diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from dp_placement_figure import INK, MUTE, NAMES
from dp_placement_report import MODELS
from kv_plot_utils import COLORS, rows
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
from projection_report import METHODS, SPLITS
from scipy.stats import rankdata

PALETTE = {"attention": "#714994", "projection": "#007c70"}
GRID = "#dce4eb"


def _figure(width: float, height: float, title: str, subtitle: str) -> Figure:
    fig = Figure(figsize=(width, height), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.04, 1 - 0.47 / height, title, color=INK, weight="bold", size=18)
    fig.text(0.04, 1 - 0.83 / height, subtitle, color=MUTE, size=11)
    return fig


def _style(ax: Axes) -> None:
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTE, labelsize=9, pad=5)


def _legend(fig: Figure, diamond: bool = False) -> None:
    items = [
        Line2D(
            [],
            [],
            marker="s" if diamond and m == "projection" else "o",
            ls=("--" if m == "projection" else "-") if diamond else "",
            color=PALETTE[m],
            label=label,
            lw=2,
        )
        for m, label in zip(
            METHODS, ("Attention output", "Projected output"), strict=True
        )
    ]
    if diamond:
        items.append(
            Line2D(
                [],
                [],
                marker="D",
                color=INK,
                ls="",
                mfc="white",
                mew=1.5,
                label="CTF selection on validation",
            )
        )
    fig.legend(
        handles=items,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=len(items),
        frameon=False,
        labelcolor=INK,
    )


def placement(folder: Path, label: str, data: list[dict], selected: dict) -> None:
    n = len(data[0]["attention_mask"])
    h = np.arange(len(data))
    changed = np.array([list(r["attention_mask"]) for r in data]) != np.array(
        [list(r["projection_mask"]) for r in data]
    )
    palette = ListedColormap([COLORS[k] for k in ("low", "medium", "high")])
    fig = _figure(
        14.2,
        6.7,
        f"{label}   /   KV precision by budget and layer",
        "Each row fixes the number of High layers (H). White dots mark layers that changed between objectives at that H.",
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(top=0.747, bottom=0.19, left=0.072, right=0.917, wspace=0.127)
    for ax, m, title in zip(
        axes, METHODS, ("Attention output", "Projected output"), strict=True
    ):
        _style(ax)
        mat = np.array([["LMH".index(t) for t in r[m + "_mask"]] for r in data])
        ax.imshow(
            mat, cmap=palette, vmin=0, vmax=2, aspect="auto", interpolation="nearest"
        )
        ax.set_title(title, fontsize=13, color=PALETTE[m], weight="bold", pad=12)
        ax.set_yticks(h)
        ax.set_xticks([*range(0, n, 4), n - 1])
        ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(h) + 1) - 0.5, minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", lw=1.1, color="white")
        ax.set_xlabel("Layer index", color=MUTE, labelpad=8)
        ax.text(
            -0.022,
            1.052,
            "H",
            color=INK,
            transform=ax.transAxes,
            ha="center",
            fontsize=9,
            weight="bold",
        )
        winner = int(selected[m + "_h"])
        ax.scatter(
            [-0.055],
            [winner],
            marker=">",
            s=32,
            color=PALETTE[m],
            clip_on=False,
            transform=ax.get_yaxis_transform(),
        )
        ax.set_xlim(-0.5, n - 0.5)
        if m == "projection":
            row, col = np.nonzero(changed)
            ax.scatter(col, row, s=15, ec=INK, fc="white", lw=0.5)
            ax.text(
                n + 0.6,
                -0.98,
                "Changed",
                fontsize=9,
                color=MUTE,
                weight="bold",
                ha="left",
            )
            for y, count in enumerate(changed.sum(axis=1)):
                ax.text(
                    n + 0.65,
                    y,
                    f"{count} / {n}",
                    fontsize=9,
                    color=INK,
                    ha="left",
                    va="center",
                )
    handles = [
        Patch(fc=COLORS[t], label=s)
        for t, s in zip(
            ("low", "medium", "high"),
            ("Low · K4/V2", "Medium · K4/V4", "High · PU-K8/V4"),
            strict=True,
        )
    ]
    handles.append(
        Line2D(
            [], [], ls="", marker=">", color=INK, label="CTF selection on validation"
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.017),
        frameon=False,
        labelcolor=INK,
    )
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "placement.png", dpi=150)


def test_curves(folder: Path, budgets: dict, selected: dict) -> None:
    fig = _figure(
        13.4,
        13.6,
        "Test perplexity across the full budget grid",
        "Lower PPL is better. Positive reductions favor projected output at the same H. Scales vary by model.",
    )
    axes = fig.subplots(5, 2, gridspec_kw={"width_ratios": [1.4, 1]})
    fig.subplots_adjust(
        left=0.098, right=0.963, top=0.866, bottom=0.084, wspace=0.19, hspace=0.64
    )
    fig.text(0.328, 0.9, "Test PPL", ha="center", size=12, color=INK, weight="bold")
    fig.text(
        0.786,
        0.9,
        "PPL reduction at matched H",
        ha="center",
        size=12,
        color=INK,
        weight="bold",
    )
    for (left, right), mid, label in zip(axes, MODELS, NAMES, strict=True):
        data = budgets[mid]
        h = np.arange(len(data))
        for ax in (left, right):
            _style(ax)
            ax.set_xticks(h)
            ax.set_xlim(-0.6, len(h) - 0.4)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis="y", color=GRID, lw=0.75)
        left.set_title(label, loc="left", color=INK, size=11, weight="bold", pad=10)
        for m in METHODS:
            values = np.array([float(r[f"{m}_test_ppl"]) for r in data])
            winner = int(selected[mid][m + "_h"])
            left.plot(
                h,
                values,
                "o-" if m == "attention" else "s--",
                color=PALETTE[m],
                lw=1.7,
                ms=4.6,
            )
            # Concentric diamonds keep both selectors visible on a shared mask.
            left.plot(
                winner,
                values[winner],
                marker="D",
                ms=10 if m == "attention" else 6.5,
                mew=1.8,
                mec=PALETTE[m],
                mfc="white",
                zorder=5 if m == "projection" else 4,
            )
        left.margins(y=0.15)
        left.ticklabel_format(axis="y", style="plain", useOffset=False)
        change = np.array([float(r["test_ppl_reduction_pct"]) for r in data])
        right.bar(
            h,
            change,
            width=0.68,
            color=[
                PALETTE["projection"] if x > 0 else PALETTE["attention"] for x in change
            ],
        )
        right.axhline(0, color=MUTE, lw=0.85)
        right.yaxis.set_major_formatter(PercentFormatter(100))
        if not change.any():
            right.set_ylim(-1, 1)
            right.text(
                0.5,
                0.66,
                "All masks tie",
                transform=right.transAxes,
                ha="center",
                color=MUTE,
            )
    for ax in axes[-1]:
        ax.set_xlabel("High layer count (H)", color=MUTE, labelpad=9)
    _legend(fig, True)
    fig.savefig(folder / "test_ppl.png", dpi=150)


def correlations(folder: Path, coeff: dict) -> None:
    fig = _figure(
        12.8,
        8.4,
        "How well do local errors rank whole-model NLL?",
        "Spearman \u03c1 closer to +1 means stronger agreement. The common set counts each distinct mask once.",
    )
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(
        left=0.176, right=0.952, top=0.797, bottom=0.142, wspace=0.23, hspace=0.44
    )
    for col, split in enumerate(SPLITS):
        for row, mode in enumerate(("union", "own")):
            ax = axes[row, col]
            _style(ax)
            ax.set_title(
                split.title()
                + "   /   "
                + ("Common masks" if not row else "Each objective's own masks"),
                weight="bold",
                color=INK,
                size=12,
                pad=10,
            )
            ax.set_yticks(range(5), NAMES if not col else [""] * 5)
            ax.set_ylim(4.53, -0.55)
            ax.set_xlim(-1.05, 1.05)
            ax.set_xticks([-1, -0.5, 0, 0.5, 1])
            ax.grid(axis="x", lw=0.8, color=GRID)
            ax.axvline(0, color=MUTE, lw=0.8)
            for line in (0.5, 1.5, 2.5, 3.5):
                ax.axhline(line, color=GRID, lw=0.65)
            for i, mid in enumerate(MODELS):
                for method, dy in zip(METHODS, (-0.175, 0.175), strict=True):
                    populated = coeff[mid, method if mode == "own" else mode, split][
                        method + "_rho"
                    ]
                    if not populated:
                        ax.text(0, i + dy, "undefined", color=MUTE, fontsize=8)
                        continue
                    value = float(populated)
                    color = PALETTE[method]
                    ax.plot(value, i + dy, "o", color=color, ms=6)
                    ax.annotate(
                        f"{value:+.3f}",
                        (value, i + dy),
                        xytext=(-8 if value > 0.72 else 8, 0),
                        textcoords="offset points",
                        va="center",
                        ha="right" if value > 0.72 else "left",
                        color=color,
                        fontsize=9,
                        weight="bold",
                    )
    _legend(fig)
    fig.savefig(folder / "spearman.png", dpi=150)


def rank_scatter(folder: Path, coeff: dict) -> None:
    fig = _figure(
        15.4,
        7.8,
        "Rank agreement on identical candidate sets",
        "Each panel uses the union of distinct masks. Rank 1 marks the lowest error or NLL. The diagonal shows exact rank agreement.",
    )
    axes = fig.subplots(2, 5)
    fig.subplots_adjust(
        top=0.783, bottom=0.17, left=0.071, right=0.974, hspace=0.51, wspace=0.28
    )
    candidates = rows(folder / "union.csv")
    for col, (mid, label) in enumerate(zip(MODELS, NAMES, strict=True)):
        group = [r for r in candidates if r["model"] == mid]
        n = len(group)
        for row, split in enumerate(SPLITS):
            ax = axes[row, col]
            _style(ax)
            if not row:
                ax.set_title(
                    label + f"\n{n} masks", color=INK, weight="bold", size=10, pad=9
                )
            if not col:
                ax.set_ylabel(f"{split.title()} NLL rank", color=MUTE, labelpad=6)
            if row:
                ax.set_xlabel("Error rank", color=MUTE)
            ax.set(
                xlim=(0.2, n + 0.8),
                ylim=(0.2, n + 0.8),
                xticks=[1, (n + 1) // 2, n],
                yticks=[1, (n + 1) // 2, n],
            )
            ax.grid(color=GRID, lw=0.65)
            ax.plot([1, n], [1, n], "--", color=MUTE, lw=1)
            y = rankdata([float(r[split + "_nll"]) for r in group])
            for m in METHODS:
                x = rankdata([float(r[m + "_error"]) for r in group])
                color = PALETTE[m]
                if m == "attention":
                    ax.scatter(x, y, marker="o", s=39, fc="none", ec=color, lw=1.2)
                else:
                    ax.scatter(x, y, marker="+", s=32, color=color, lw=1.6)
                value = coeff[mid, "union", split][m + "_rho"]
                ax.text(
                    0.05 if m == "attention" else 0.95,
                    -0.255 if row else -0.14,
                    f"\u03c1={float(value):+.3f}" if value else "\u03c1 n/a",
                    transform=ax.transAxes,
                    ha="left" if m == "attention" else "right",
                    va="top",
                    color=color,
                    fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.8),
                )
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            mfc="none",
            color=PALETTE["attention"],
            label="Attention output",
        ),
        Line2D(
            [],
            [],
            ls="",
            marker="+",
            color=PALETTE["projection"],
            label="Projected output",
            mew=1.7,
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.012),
        frameon=False,
        labelcolor=INK,
    )
    fig.savefig(folder / "spearman_ranks.png", dpi=150)


def plot(folder: Path) -> None:
    data = rows(folder / "budgets.csv")
    selected = {r["model"]: r for r in rows(folder / "summary.csv")}
    budgets = {
        m: sorted((r for r in data if r["model"] == m), key=lambda r: int(r["h"]))
        for m in MODELS
    }
    for mid, label in zip(MODELS, NAMES, strict=True):
        placement(folder / mid, label, budgets[mid], selected[mid])
    test_curves(folder, budgets, selected)
    coeff = {
        (r["model"], r["cohort"], r["split"]): r for r in rows(folder / "spearman.csv")
    }
    correlations(folder, coeff)
    rank_scatter(folder, coeff)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
