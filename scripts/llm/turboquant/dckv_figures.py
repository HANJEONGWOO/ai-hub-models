# SPDX-License-Identifier: BSD-3-Clause
"""Render DCKV Phase 1 from verified CPU summary tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from boks_figures import GRID, INK, MODELS, MUTED, _page, _save
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

BLUE, GOLD, GREEN = "#215eac", "#ad530a", "#00745f"
SEARCHES = {
    "A": ("DP + CTF", INK),
    "B": ("Random mean", GOLD),
    "C": ("Greedy", MUTED),
    "D": ("Single + pairs", MUTED),
    "E": ("BOKS main", BLUE),
    "F": ("BOKS full", BLUE),
    "G": ("DCKV flat", GREEN),
    "H": ("DCKV anchor", GREEN),
    "I": ("DCKV full", GREEN),
}


def _style(ax: Axes, grid: str) -> None:
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, lw=0.7, color=GRID)
    ax.tick_params(length=0, colors=MUTED, labelsize=9, pad=6)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(4))
        axis.set_major_formatter("{x:g}")


def _ppl(dst: Path, out: dict) -> None:
    fig = _page(
        (15.3, 9.1),
        "Test perplexity after validation selection",
        "Lower is better. Each panel has its own scale. Dashed lines mark the DP + CTF baseline.",
    )
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(
        left=0.16, right=0.93, top=0.84, bottom=0.10, hspace=0.41, wspace=0.48
    )
    for row, (mid, model) in zip(axes, MODELS.items(), strict=True):
        for col, (split, name) in enumerate(
            (
                ("test", "Original · 8 docs"),
                ("heldout", "BOKS · 32 docs"),
                ("new", "New · 32 docs"),
            )
        ):
            ax = row[col]
            _style(ax, "x")
            rows = [
                r
                for r in out["summary"]
                if r["model"] == mid and r["split"] == split and r["method"] in SEARCHES
            ]
            values = {r["method"]: float(r["ppl"]) for r in rows}
            if len(rows) != 9 or values.keys() != SEARCHES.keys():
                raise ValueError(f"Incomplete scores for {mid}/{split}")
            ax.set_title(
                f"{model}   /   {name}",
                loc="left",
                color=GREEN if col == 2 else INK,
                weight="bold",
                size=11,
                pad=12,
            )
            ax.set_yticks(
                range(9),
                [m if col else m + "   " + label for m, (label, _) in SEARCHES.items()],
            )
            ax.set_ylim(8.5, -0.5)
            ax.axvline(values["A"], ls="--", lw=1.1, color=MUTED)
            ax.axhspan(5.5, 8.5, color="#e8f6f3", zorder=-1)
            ax.margins(x=0.08)
            if len(set(values.values())) == 1:
                ax.set_xlim(values["A"] - 0.01, values["A"] + 0.01)
            for i, (m, (_, color)) in enumerate(SEARCHES.items()):
                val = values[m]
                ax.get_yticklabels()[i].set(
                    color=color, weight="bold" if m in "AI" else "normal"
                )
                ax.plot([values["A"], val], [i, i], lw=2, color=color, alpha=0.55)
                ax.scatter(
                    val,
                    i,
                    s=58,
                    marker="D" if m == "I" else "o",
                    color=color,
                    edgecolor="white",
                    zorder=4,
                )
                ax.text(
                    1.04,
                    i,
                    f"{val:.4f}",
                    transform=ax.get_yaxis_transform(),
                    color=color,
                    va="center",
                    size=9.5,
                    weight="bold" if m in "AI" else "normal",
                )
    _save(
        fig,
        dst / "ppl.png",
        "The rightmost column is the independent test. Random search averages the perplexities of seeds 42, 43 and 44.",
    )


def _scatter(dst: Path, out: dict) -> None:
    fig = _page(
        (15.8, 9.7),
        "Predicted and measured calibration NLL",
        "Each row uses the same unseen placements for all four predictors. The dashed diagonal indicates perfect prediction.",
    )
    panels = fig.subplots(2, 4)
    fig.subplots_adjust(
        left=0.094, right=0.974, top=0.84, bottom=0.15, wspace=0.26, hspace=0.52
    )
    methods = {"Single": MUTED, "Pairwise": GOLD, "BOKS": BLUE, "DCKV": GREEN}
    for axes, (mid, model) in zip(panels, MODELS.items(), strict=True):
        rows = [r for r in out["prediction_pairs"] if r["model"] == mid and r["common"]]
        stats = {
            r["method"]: r
            for r in out["prediction_metrics"]
            if r["model"] == mid and r["support"] == "common"
        }
        bounds = np.array([(r["actual"], r["predicted"]) for r in rows], dtype=float)
        pad = max(np.ptp(bounds) * 0.055, 0.001)
        limits = (bounds.min() - pad, bounds.max() + pad)
        reference = {r["code"]: r["actual"] for r in rows}
        for ax, (m, color) in zip(axes, methods.items(), strict=True):
            data = sorted(
                (r for r in rows if r["method"] == m), key=lambda r: r["code"]
            )
            if (
                len(data) != len(reference)
                or {r["code"]: r["actual"] for r in data} != reference
            ):
                raise ValueError(
                    "Scatter requires identical measured targets for every predictor"
                )
            x, y = np.array(
                [(r["actual"], r["predicted"]) for r in data], dtype=float
            ).T
            _style(ax, "both")
            ax.set_aspect("equal", adjustable="box")
            ax.set(xlim=limits, ylim=limits)
            ax.plot(limits, limits, ls="--", lw=1, color=MUTED)
            ax.scatter(x, y, s=21, c=color, alpha=0.68, linewidths=0)
            k = int(x.argmin())
            ax.scatter(x[k], y[k], s=83, facecolor="none", edgecolor=INK, lw=1.4)
            a = stats[m]
            title = "BOKS surrogate" if m == "BOKS" else m
            ax.set_title(
                f"{title}   ·   \u03c1 = {a['spearman']:.3f}",
                weight="bold",
                color=color,
                size=11,
                pad=10,
            )
            ax.set_xlabel(
                f"RMSE {a['rmse']:.4f}   ·   rank {a['predicted_rank']}/{len(x)}",
                size=9,
                color=MUTED,
                labelpad=8,
            )
            if ax is axes[0]:
                ax.set_ylabel(f"{model}\nPredicted NLL", size=11, color=INK, labelpad=8)
    fig.text(
        0.53,
        0.069,
        "Measured NLL   ·   nats per token",
        ha="center",
        color=INK,
        size=10.5,
    )
    _save(
        fig,
        dst / "scatter.png",
        "\u03c1 is Spearman rank correlation. The ring marks the lowest measured NLL in each panel. Rank shows where the predictor placed it.",
    )


def _depth(dst: Path, out: dict) -> None:
    fig = _page(
        (13.4, 6.2),
        "Document variability by first changed layer",
        "Bars show the standard deviation of each group's NLL change across eight calibration documents, in 10⁻³ nats per token.",
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.96, top=0.75, bottom=0.20, wspace=0.14)
    rows = out["depth_groups"]
    high = max(r["delta_sd"] for r in rows) * 1000 or 1.0
    for ax, (mid, model) in zip(axes, MODELS.items(), strict=True):
        _style(ax, "y")
        items = sorted((r for r in rows if r["model"] == mid), key=lambda r: r["depth"])
        if [r["side"] for r in items] != ["Early"] * 5 + ["Late"] * 3:
            raise ValueError("Expected five Early and three Late groups")
        ax.set_title(model, color=INK, size=12, weight="bold", pad=15)
        ax.set_ylim(0, high * 1.2)
        ax.set_xticks(range(8), [f"{r['group']}\nL{r['depth']}" for r in items])
        for i, item in enumerate(items):
            color = BLUE if item["side"] == "Early" else GOLD
            sd = item["delta_sd"] * 1000
            ax.bar(i, sd, width=0.65, color=color)
            ax.text(
                i,
                sd + high * 0.025,
                f"{sd:.2f}",
                ha="center",
                color=color,
                weight="bold",
                size=9,
            )
        ax.axvline(4.5, color=GRID, lw=1.2, ls="--")
        for x, label, color in ((2, "Early", BLUE), (6, "Late", GOLD)):
            ax.text(
                x, high * 1.11, label, ha="center", color=color, weight="bold", size=10
            )
    _save(
        fig,
        dst / "depth.png",
        "Each group is switched on alone against DP + CTF. L is the first changed layer, indexed from zero. Groups are ordered by depth.",
    )


def _recalibration(dst: Path, out: dict) -> None:
    fig = _page(
        (13.7, 6.2),
        "Validation NLL prediction error",
        "Only measured placements with an observed Early anchor are included. The anchor observations themselves are excluded.",
    )
    methods = {
        "raw": "Calibration NLL",
        "centered": "Global shift",
        "anchor": "Anchor only",
        "corrected": "DCKV correction",
    }
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.16, right=0.955, top=0.74, bottom=0.25, wspace=0.21)
    data = out["recalibration"]
    limit = max(r["rmse"] for r in data) * 1000 or 1.0
    for col, (mid, model) in enumerate(MODELS.items()):
        ax = axes[col]
        _style(ax, "x")
        rows = {r["method"]: r for r in data if r["model"] == mid}
        n = rows["raw"]["count"]
        if any(rows[m]["count"] != n for m in methods):
            raise ValueError("Recalibration scores must share the same support")
        ax.set_title(
            f"{model}   ·   {n} placements", weight="bold", size=12, color=INK, pad=13
        )
        ax.set_yticks(range(len(methods)), list(methods.values()) if not col else [])
        ax.set_ylim(3.5, -0.5)
        ax.set_xlim(0, limit * 1.23)
        ax.axhspan(2.5, 3.5, color="#e8f6f3", zorder=-1)
        for field, offset, color in (("rmse", -0.16, BLUE), ("mae", 0.16, GOLD)):
            h = np.arange(len(methods)) + offset
            bars = ax.barh(
                h,
                [1000 * rows[m][field] for m in methods],
                height=0.25,
                color=color,
                label=field.upper(),
            )
            ax.bar_label(bars, fmt="%.2f", padding=5, size=9, color=color)
    axes[0].get_yticklabels()[-1].set(color=GREEN, weight="bold")
    axes[0].legend(
        loc="upper left", bbox_to_anchor=(-0.02, -0.12), ncol=2, frameon=False
    )
    fig.text(
        0.95,
        0.113,
        "Error in 10⁻³ nats per token    ·    Lower is better",
        ha="right",
        size=10,
        color=INK,
    )
    _save(
        fig,
        dst / "recalibration.png",
        "Global shift uses the baseline's validation offset. DCKV uses a separate offset for each measured Early setting.",
    )


def plot(dst: Path, out: dict) -> None:
    _ppl(dst, out)
    _scatter(dst, out)
    _depth(dst, out)
    _recalibration(dst, out)
