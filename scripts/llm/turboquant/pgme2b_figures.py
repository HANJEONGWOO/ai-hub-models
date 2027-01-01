# SPDX-License-Identifier: BSD-3-Clause
"""Plots for the two retrospective Test sets and calibration-only diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from boks_figures import GRID, INK, MUTED, _page, _save
from dckv_figures import BLUE, GOLD, GREEN, _style
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from pgme2b_search import PRIMARY, SIZES
from pgme_figures import _index, _table

LABEL = {"dp": "DP + CTF", "early": "PGME-Early", "gate": "LCB Gate", "lcb": "PGME-LCB"}
PGME = PRIMARY[1:]
COLOR = dict(dp=MUTED, early=GREEN, gate=GOLD, lcb=BLUE)
POINT = dict(dp="s", early="^", gate="D", lcb="o")
SPLITS = {"old": "Previous Test", "new": "Phase 2-A Test"}
HEAT = LinearSegmentedColormap.from_list(
    "proportions", ["#f2f6fa", "#cde4f4", "#70b0db", "#154f94"]
)


def _legend(fig: Figure, methods: tuple, y: float) -> None:
    fig.legend(
        handles=[
            Line2D([], [], color=COLOR[k], marker=POINT[k], label=LABEL[k], lw=2)
            for k in methods
        ],
        ncol=len(methods),
        frameon=False,
        loc="center",
        bbox_to_anchor=(0.5, y),
        labelcolor=INK,
    )


def quality(path: Path, summary: list, metric: str) -> None:
    nll = metric == "test_nll"
    name = "NLL" if nll else "perplexity"
    rows = _index(
        [r for r in summary if r["method"] in PRIMARY],
        ("split", "method", "n"),
        {(s, k, n) for s in SPLITS for k in PRIMARY for n in SIZES},
    )
    fig = _page(
        (13.8, 7.9),
        f"Qwen3-4B    /    Test {name} by calibration size",
        "Both Test sets are retrospective. Lower is better. Values use the same 32 documents within each panel.",
    )
    axes = fig.subplots(2, 2, height_ratios=[1.8, 1])
    fig.subplots_adjust(
        left=0.126, right=0.964, top=0.745, bottom=0.085, hspace=0.43, wspace=0.46
    )
    _legend(fig, PRIMARY, 0.837)
    for j, (s, title) in enumerate(SPLITS.items()):
        ax, table = axes[:, j]
        _style(ax, "y")
        ax.set_title(title, weight="bold", color=INK, pad=10)
        a = np.array([[rows[s, k, n][metric] for n in SIZES] for k in PRIMARY])
        ax.set_xticks(range(3), SIZES)
        ax.set_xlabel("Calibration documents", color=MUTED)
        ax.set_xlim(-0.25, 2.25)
        ax.yaxis.set_major_formatter("{x:.5f}" if nll else "{x:.3f}")
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.axvspan(1.77, 2.25, color="#f2f6fa", zorder=-1)
        for i, k in enumerate(PRIMARY):
            ax.plot(
                np.arange(3) + 0.038 * (i - 1.5),
                a[i],
                marker=POINT[k],
                ls="--" if k == "dp" else "-",
                lw=2,
                color=COLOR[k],
                ms=8,
                mec="white",
            )
        _table(
            table,
            a,
            (a.max() - a) / (np.ptp(a) or 1),
            list(LABEL.values()),
            SIZES,
            ".6f" if nll else ".4f",
        )
        for tick, k in zip(table.get_yticklabels(), PRIMARY, strict=True):
            tick.set(color=COLOR[k], weight="bold")
    _save(
        fig,
        path,
        "32 and 48 use 100 nested document orders. 64 uses one selection. Horizontal offsets separate overlapping markers.",
    )


def group_plot(path: Path, stats: list) -> None:
    fig = _page(
        (14, 6.4),
        "Single-group effects and lower bounds",
        "Each segment extends from the mean change in NLL to one standard error below it. Negative values favor the change.",
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.072, right=0.976, top=0.72, bottom=0.16, wspace=0.21)
    fig.legend(
        handles=[
            Line2D([], [], color=GOLD, marker="o", ls="none", label="Mean change"),
            Line2D([], [], color=BLUE, marker="D", ls="none", label="Lower bound"),
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.81),
        ncol=2,
        frameon=False,
        labelcolor=INK,
    )
    tags = [f"G{i}" for i in range(1, 9)]
    for ax, n in zip(axes, SIZES, strict=True):
        _style(ax, "x")
        y = np.arange(8)
        mu, bound = (
            np.array(
                [
                    [
                        np.mean(
                            [r[k] for r in stats if r["group"] == tag and r["n"] == n]
                        )
                        for tag in tags
                    ]
                    for k in ("mu", "lcb")
                ]
            )
            * 1000
        )
        ax.hlines(y, bound, mu, color="#adc3d6", lw=3)
        ax.axvline(0, color=MUTED, ls="--", lw=1)
        ax.scatter(mu, y, color=GOLD, edgecolors="white", s=55, zorder=3)
        ax.scatter(bound, y, color=BLUE, marker="D", edgecolors="white", s=44, zorder=4)
        ax.set_yticks(y, tags)
        ax.set_ylim(7.6, -0.6)
        ax.set_xlim(-9, 9)
        ax.set_xticks([-8, -4, 0, 4, 8])
        ax.set_xlabel("Change vs. DP  (10⁻³ nats per token)", color=MUTED)
        ax.set_title(f"{n} calibration documents", color=INK, weight="bold", pad=9)
    _save(
        fig,
        path,
        "Averages across selections at each size. Candidate rankings are computed separately for every document order.",
    )


def heat(ax: Axes, data: np.ndarray, labels: list, columns: list) -> None:
    ax.imshow(data, cmap=HEAT, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(columns)), columns)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.tick_params(length=0, pad=7, labelsize=10, colors=MUTED)
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    for j in range(1, len(labels)):
        ax.axhline(j - 0.5, color="white", lw=2)
    for (i, j), v in np.ndenumerate(data):
        ax.text(
            j,
            i,
            f"{v:.0%}" if v > 0 else "-",
            ha="center",
            va="center",
            fontsize=10,
            weight="bold" if v >= 0.5 else "normal",
            color="white" if v > 0.71 else INK,
        )


def candidates(path: Path, rows: list) -> None:
    fig = _page(
        (13.5, 9.6),
        "Which groups reach the three-candidate probe stage?",
        "Share of all document orders. Fallback selections do not enter this stage. The gate and LCB methods spend the same budget.",
    )
    axes = fig.subplots(3, 1)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.816, bottom=0.067, hspace=0.60)
    tags = [f"G{i}" for i in range(1, 9)]
    lookup = {(r["n"], r["method"], r["group"]): r["candidate_rate"] for r in rows}
    for ax, n in zip(axes, SIZES, strict=True):
        values = np.array([[lookup[n, m, g] for g in tags] for m in PGME])
        heat(ax, values, [LABEL[m] for m in PGME], tags)
        ax.set_title(
            f"{n} calibration documents",
            loc="left",
            fontsize=12,
            weight="bold",
            color=INK,
            pad=10,
        )
        for tick, m in zip(ax.get_yticklabels(), PGME, strict=True):
            tick.set(color=COLOR[m], weight="bold")
    _save(
        fig,
        path,
        "Dashes denote 0%. The 64-document panel shows a single decision. G2 and G6 together form code 34.",
    )


def frequency(path: Path, out: dict) -> None:
    fig = _page(
        (15.8, 8.2),
        "Final mask frequency and selection stability",
        "Left, percentage of calibration orders selecting each mask code. Right, percentage of distinct order pairs that agree.",
    )
    axes = fig.subplots(1, 2, width_ratios=[4.6, 1])
    fig.subplots_adjust(left=0.126, right=0.972, top=0.794, bottom=0.096, wspace=0.055)
    rows = out["selection_frequency"]
    codes = sorted({r["code"] for r in rows if r["method"] in PGME and r["count"]})
    keys = [(n, m) for n in SIZES for m in PGME]
    count = {(r["n"], r["method"], r["code"]): r["rate"] for r in rows}
    stable = {(r["n"], r["method"]): r["same_choice"] for r in out["stability"]}
    left, bars = axes
    heat(
        left,
        np.array([[count[n, m, c] for c in codes] for n, m in keys]),
        [f"{n}   /   {LABEL[m]}" for n, m in keys],
        codes,
    )
    left.get_xticklabels()[codes.index(34)].set(color=BLUE, weight="bold")
    for tick, (_, m) in zip(left.get_yticklabels(), keys, strict=True):
        tick.set(color=COLOR[m], weight="bold")
    bars.set_ylim(len(keys) - 0.5, -0.5)
    bars.set_xlim(0, 1.03)
    bars.set_xticks([])
    bars.set_yticks([])
    bars.spines[:].set_visible(False)
    bars.set_title("Agreement", color=MUTED, pad=8, fontsize=11)
    for i, key in enumerate(keys):
        p = stable[key]
        if p is None:
            bars.text(0.03, i, "One order", va="center", color=MUTED, fontsize=10)
        else:
            bars.barh(i, p, height=0.42, color=COLOR[key[1]])
            bars.text(p + 0.045, i, f"{p:.1%}", va="center", color=INK)
        if i in (2, 5):
            for ax in axes:
                ax.axhline(i + 0.5, color=GRID, lw=2)
    _save(
        fig,
        path,
        "Only codes selected at least once are shown. A dash denotes 0%. Code 34 is G2 + G6. Agreement cannot be estimated from a single order.",
    )


def cost(path: Path, summary: list) -> None:
    fig = _page(
        (13.5, 7.4),
        "Calibration cost and Test PPL improvement",
        "Each point is one method at a given calibration size. Positive values indicate lower perplexity than DP + CTF.",
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.087, right=0.975, top=0.735, bottom=0.157, wspace=0.25)
    _legend(fig, PGME, 0.825)
    for ax, (s, title) in zip(axes, SPLITS.items(), strict=True):
        _style(ax, "y")
        rows = {(r["method"], r["n"]): r for r in summary if r["split"] == s}
        ax.axhline(0, color=MUTED, ls="--", lw=1)
        ax.set_xlim(322, 1048)
        ax.set_xticks([400, 500, 600, 720, 840, 960])
        ax.set_title(title, color=INK, weight="bold", pad=10)
        ax.set_xlabel("Mask-document evaluations", labelpad=8, color=MUTED)
        ax.set_ylabel("PPL improvement (%)", color=MUTED)
        ax.yaxis.set_major_formatter("{x:.2f}")
        ax.margins(y=0.17)
        for j, m in enumerate(PGME):
            values = [rows[m, n] for n in SIZES]
            x = [r["evaluations"] for r in values]
            y = [r["dp_ppl_improvement_pct"] for r in values]
            ax.plot(
                x,
                y,
                lw=1.8,
                marker=POINT[m],
                color=COLOR[m],
                ms=10 - j * 2,
                mec="white",
            )
        for n in SIZES:
            ax.text(
                rows["lcb", n]["evaluations"],
                0.96,
                f"{n} docs",
                transform=ax.get_xaxis_transform(),
                va="top",
                ha="center",
                color=INK,
                fontsize=9,
                weight="bold",
            )
    _save(
        fig,
        path,
        "Labels follow the matched LCB and Gate costs. The three methods coincide at 64 documents. Lines connect separate searches.",
    )


def intervals(path: Path, rows: list) -> None:
    fig = _page(
        (13.4, 6.6),
        "Does LCB improve the candidate set at equal cost?",
        "PPL improvement over LCB Gate with paired 95% bootstrap intervals. Positive values favor PGME-LCB.",
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.125, right=0.968, top=0.745, bottom=0.163, wspace=0.48)
    for ax, (s, title) in zip(axes, SPLITS.items(), strict=True):
        _style(ax, "x")
        data = {
            r["n"]: r
            for r in rows
            if r["method"] == "lcb" and r["reference"] == "gate" and r["split"] == s
        }
        ax.axvline(0, color=INK, lw=1)
        ax.set_title(title, weight="bold", pad=14, color=INK)
        ax.set_xlabel("PPL improvement (%)", color=MUTED, labelpad=7)
        ax.set_yticks(range(3), [f"{n} docs" for n in SIZES])
        ax.set_ylim(2.5, -0.65)
        for i, n in enumerate(SIZES):
            row = data[n]
            key = "ppl_improvement_pct"
            x, lo, hi = [row[key + suffix] for suffix in ("", "_lo", "_hi")]
            x = 0.0 if x == 0 else x
            ax.errorbar(
                x,
                i,
                xerr=[[x - lo], [hi - x]],
                color=BLUE,
                fmt="o",
                capsize=5,
                lw=2,
                ms=7,
            )
            ax.text(
                0.5,
                i - 0.23,
                "0.000%   [0, 0]"
                if lo == hi == 0
                else f"{x:+.3f}%   [{lo:+.3f}, {hi:+.3f}]",
                bbox=dict(facecolor="white", edgecolor="none", pad=2),
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="center",
                color=INK,
                fontsize=10,
            )
        ax.xaxis.set_major_formatter("{x:.2f}")
        ax.margins(x=0.12)
    _save(
        fig,
        path,
        "20,000 paired resamples of Test documents with choices fixed. At 64 documents the two methods select the same mask.",
    )


def plot(dst: Path, out: dict) -> list[str]:
    for key in ("ppl", "nll"):
        quality(dst / (key + ".png"), out["summary"], "test_" + key)
    group_plot(dst / "bounds.png", out["group_stats"])
    candidates(dst / "candidates.png", out["candidate_frequency"])
    frequency(dst / "stability.png", out)
    cost(dst / "cost.png", out["summary"])
    intervals(dst / "intervals.png", out["paired"])
    return [
        k + ".png"
        for k in (
            "ppl",
            "nll",
            "bounds",
            "candidates",
            "stability",
            "cost",
            "intervals",
        )
    ]
