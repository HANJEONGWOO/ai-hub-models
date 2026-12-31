# SPDX-License-Identifier: BSD-3-Clause
"""Plot BOKS test scores, calibration contrasts and per-method search traces."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from boks_design import PAIRS
from boks_search import RANDOM
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from refinement_data import publish

MODELS = {"qwen3_1_7b": "Qwen3-1.7B", "qwen3_4b": "Qwen3-4B"}
INK, MUTED, GRID = "#142b45", "#4d6278", "#dae3ec"
COLORS = {
    "A": "#536779",
    "B": "#b4500f",
    "B42": "#a53f07",
    "B43": "#cc720d",
    "B44": "#845523",
    "C": "#8a3e96",
    "D": "#036592",
    "E": "#3753bb",
    "F": "#007359",
}
LABELS = {
    "A": "A    DP + CTF",
    "B": "B    Random mean",
    **{m: f"seed {m[1:]}" for m in RANDOM},
    "C": "C    Greedy",
    "D": "D    Single + pairs",
    "E": "E    BOKS main",
    "F": "F    BOKS full",
}
HEAT = LinearSegmentedColormap.from_list(
    "interaction", ["#74b5f3", "#f4f7fb", "#ffa771"]
)


def _page(size: tuple[float, float], title: str, caption: str) -> Figure:
    fig = Figure(figsize=size, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.04, 1 - 0.45 / size[1], title, fontsize=18, weight="bold", color=INK)
    fig.text(0.04, 1 - 0.78 / size[1], caption, fontsize=10.5, color=MUTED)
    return fig


def _save(fig: Figure, file: Path, footer: str) -> None:
    fig.text(
        0.5, 0.20 / fig.get_figheight(), footer, fontsize=10, color=MUTED, ha="center"
    )
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=150)
    publish(file, stream.getvalue())


def _ppl(dst: Path, out: dict) -> None:
    fig = _page(
        (13.9, 10.1),
        "Perplexity after validation selection",
        "Lower is better. The dashed line marks DP + CTF. Each panel uses its own perplexity scale.",
    )
    panels = fig.subplots(2, 2)
    fig.subplots_adjust(
        left=0.15, right=0.925, top=0.86, bottom=0.09, wspace=0.68, hspace=0.35
    )
    for axes, (mid, name) in zip(panels, MODELS.items(), strict=True):
        for ax, split, desc in zip(
            axes,
            ("test", "heldout"),
            ("Original test · 8 documents", "New test · 32 documents"),
            strict=True,
        ):
            rows = [
                r
                for r in out["summary"]
                if r["model"] == mid and r["split"] == split and r["method"] != "B"
            ]
            scores = {r["method"]: float(r["ppl"]) for r in rows}
            if set(scores) != set(LABELS) - {"B"} or len(rows) != len(scores):
                raise ValueError("Missing or duplicate BOKS score")
            scores["B"] = float(np.mean([scores[key] for key in RANDOM]))
            ax.set_title(
                f"{name}   /   {desc}",
                loc="left",
                fontsize=12,
                color=INK,
                weight="bold",
                pad=16,
            )
            ax.spines[:].set_visible(False)
            ax.set_ylim(len(LABELS) - 0.5, -0.5)
            ax.set_yticks(range(len(LABELS)), list(LABELS.values()))
            ax.tick_params(length=0, labelsize=9, colors=MUTED, pad=7)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
            if len(set(scores.values())) == 1:
                ax.set_xlim(scores["A"] - 0.01, scores["A"] + 0.01)
            ax.set_axisbelow(True)
            ax.grid(axis="x", lw=0.7, color=GRID)
            ax.axvline(scores["A"], ls="--", lw=1.1, color=MUTED)
            ax.axhspan(0.5, 4.5, color="#fff7ed", zorder=-1)
            ax.axhspan(6.5, 8.5, color="#ecf6f7", zorder=-1)
            ax.margins(x=0.08)
            for y, (method, tick) in enumerate(
                zip(LABELS, ax.get_yticklabels(), strict=True)
            ):
                seed = method in RANDOM
                color = COLORS[method]
                weight = "normal" if seed else "bold"
                tick.set(color=color, weight=weight)
                ax.plot(
                    [scores["A"], scores[method]],
                    [y, y],
                    lw=1.0 if seed else 2.1,
                    alpha=0.55,
                    color=color,
                )
                ax.scatter(
                    scores[method],
                    y,
                    marker="D" if method in {"B", "F"} else "o",
                    s=32 if seed else 55,
                    facecolors="white" if seed else color,
                    edgecolors=color,
                    lw=1.4,
                    zorder=5,
                )
                ax.text(
                    1.04,
                    y,
                    f"{scores[method]:.4f}",
                    transform=ax.get_yaxis_transform(),
                    color=color,
                    fontsize=9.5,
                    ha="left",
                    va="center",
                    weight=weight,
                )
    _save(
        fig,
        dst / "ppl.png",
        "B shows the arithmetic mean of the three independently selected seed results. All other rows show one selected placement.",
    )


def _interactions(dst: Path, out: dict) -> None:
    fig = _page(
        (14.2, 8.7),
        "Group interactions in next-token NLL",
        r"Upper triangle   ·   Hadamard estimate $4B_{ij}$       /       Lower triangle   ·   Measured four-way contrast at the baseline settings",
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.064, right=0.970, top=0.78, bottom=0.19, wspace=0.19)
    limit = (
        max(
            abs(float(r[k])) * 1000
            for r in out["interactions"]
            for k in ("estimate", "baseline_actual")
        )
        or 1.0
    )
    labels = [f"G{i + 1}" for i in range(8)]
    for ax, (mid, name) in zip(axes, MODELS.items(), strict=True):
        items = [r for r in out["interactions"] if r["model"] == mid]
        if len(items) != 28 or {(r["i"], r["j"]) for r in items} != set(PAIRS):
            raise ValueError("Expected 28 indexed interactions per model")
        (chosen,) = [r for r in items if r["selected"]]
        i, j = chosen["i"], chosen["j"]
        matrix = np.full((8, 8), np.nan)
        for item in items:
            u, v = item["i"], item["j"]
            matrix[u, v] = 1000 * item["estimate"]
            matrix[v, u] = 1000 * item["baseline_actual"]
        ax.set_title(name, color=INK, weight="bold", size=13, pad=12)
        ax.spines[:].set_visible(False)
        ax.set_facecolor("#dde5ef")
        ax.imshow(
            matrix,
            cmap=HEAT,
            vmin=-limit,
            vmax=limit,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_xticks(range(8), labels)
        ax.set_yticks(range(8), labels)
        ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10)
        ax.xaxis.tick_top()
        for (u, v), value in np.ndenumerate(matrix):
            selected = (u, v) in ((i, j), (j, i))
            ax.add_patch(
                Rectangle((v - 0.5, u - 0.5), 1, 1, fill=False, edgecolor="white", lw=1)
            )
            if selected:
                ax.add_patch(
                    Rectangle(
                        (v - 0.475, u - 0.47),
                        0.95,
                        0.94,
                        fill=False,
                        edgecolor=COLORS["F"],
                        lw=2.0,
                    )
                )
            label = "—" if u == v else ("0" if value == 0 else f"{value:+.2f}")
            ax.text(
                v,
                u,
                label,
                size=9.0,
                ha="center",
                va="center",
                color=MUTED if u == v else INK,
                weight="bold" if selected else "normal",
            )
        pair = f"G{i + 1} \u00d7 G{j + 1}"
        ax.text(
            0.5,
            -0.089,
            f"{pair}   ·   Measured with the other six groups fixed by BOKS main",
            ha="center",
            size=10,
            color=COLORS["F"],
            weight="bold",
            transform=ax.transAxes,
        )
        for x, key, label in (
            (0.24, "calibration_actual", "Calibration"),
            (0.76, "validation_actual", "Validation"),
        ):
            ax.text(
                x,
                -0.153,
                f"{label}   {1000 * chosen[key]:+.3f}",
                ha="center",
                size=11,
                color=INK,
                transform=ax.transAxes,
            )
    fig.text(
        0.04,
        0.875,
        "All contrasts in 10⁻³ nats per token. Blue is negative, orange is positive. Green outlines identify the selected pair.",
        ha="left",
        size=10,
        color=MUTED,
    )
    _save(
        fig,
        dst / "interactions.png",
        "Hadamard contrasts can include other pairs. Direct measurements use I = F₁₁ \u2212 F₁₀ \u2212 F₀₁ + F₀₀.",
    )


def _curves(dst: Path, out: dict) -> None:
    fig = _page(
        (14.4, 8.3),
        "Best observed calibration NLL by evaluation count",
        "Lower is better. Each step counts a distinct placement within one method. Dashed gray lines mark the DP + CTF baseline.",
    )
    panels = fig.subplots(2, 3, sharey="row")
    fig.subplots_adjust(
        left=0.083, right=0.973, top=0.795, bottom=0.19, wspace=0.115, hspace=0.36
    )
    symbols = {
        "B42": "o",
        "B43": "s",
        "B44": "^",
        "C": "o",
        "D": "s",
        "E": "o",
        "F": "D",
    }
    styles = {"B43": "--", "B44": ":", "D": "--"}
    for row, (mid, name) in enumerate(MODELS.items()):
        traces = {}
        for m in symbols:
            values = sorted(
                (int(r["evaluations"]), float(r["best_nll"]))
                for r in out["curve"]
                if r["model"] == mid and r["method"] == m
            )
            x, y = np.array(values).T
            if (
                not np.array_equal(x, np.arange(1, len(y) + 1))
                or not np.isfinite(y).all()
                or np.any(np.diff(y) > 0)
            ):
                raise ValueError("Expected contiguous measured calibration NLL minima")
            traces[m] = y
        if len(traces["E"]) != 32 or not np.array_equal(traces["E"], traces["F"][:32]):
            raise ValueError(
                "BOKS main and full must share the same 32 observed design rows"
            )
        for col, (methods, label) in enumerate(
            zip(
                (RANDOM, ("C", "D"), ("E", "F")),
                (
                    "Random search",
                    "Greedy and direct pairs",
                    "BOKS design and verification",
                ),
                strict=True,
            )
        ):
            ax = panels[row, col]
            if not row:
                ax.set_title(label, fontsize=11.5, weight="bold", color=INK, pad=13)
            if not col:
                ax.set_ylabel(name + "   ·   NLL", color=INK, fontsize=10, labelpad=9)
            ax.spines[:].set_visible(False)
            ax.tick_params(colors=MUTED, length=0, labelsize=9, pad=5)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.set_xticks([1, 8, 16, 24, 32, 37])
            ax.set_xlim(0, 38)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.axhline(traces["C"][0], ls="--", lw=1, color=MUTED)
            for m in methods:
                start = 31 if m == "F" else 0
                y = traces[m]
                x = np.arange(1 + start, len(y) + 1)
                ax.step(
                    x,
                    y[start:],
                    where="post",
                    color=COLORS[m],
                    ls=styles.get(m, "-"),
                    lw=1.8,
                )
                if len(x) > 1:
                    ax.scatter(
                        x[-1],
                        y[-1],
                        marker=symbols[m],
                        s=40,
                        color=COLORS[m],
                        edgecolor="white",
                        lw=0.6,
                        zorder=4,
                    )
    fig.text(
        0.5,
        0.119,
        "Distinct calibration placements evaluated",
        ha="center",
        size=10,
        color=INK,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker=symbols[m],
                color=COLORS[m],
                ls=styles.get(m, "-"),
                label=m if m in RANDOM else LABELS[m],
                lw=1.8,
            )
            for m in symbols
        ],
        frameon=False,
        ncol=7,
        bbox_to_anchor=(0.5, 0.056),
        loc="lower center",
        fontsize=9.5,
        labelcolor=INK,
    )
    _save(
        fig,
        dst / "convergence.png",
        "E and F share evaluations 1 to 32. Only new F measurements extend the trace. Validation and surrogate scores are excluded.",
    )


def plot(dst: Path, out: dict) -> None:
    _ppl(dst, out)
    _interactions(dst, out)
    _curves(dst, out)
