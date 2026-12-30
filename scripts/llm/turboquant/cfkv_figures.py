# SPDX-License-Identifier: BSD-3-Clause
"""Plot the four first-Key interventions and label-dependent headroom."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
from refinement_data import publish

NAMES = {"qwen3_1_7b": "Qwen3-1.7B", "qwen3_4b": "Qwen3-4B"}
INK, MUTE, GRID = "#162d47", "#53647b", "#dce4eb"
TEAL, ORANGE, BLUE = "#007769", "#bb521e", "#3869b4"
STATES = [
    ("G", "Current query", "K4 history", "Protected history"),
    ("H", "Past state", "Use K4 first key", "Use FP16 first key"),
]
Data = dict[str, dict[str, dict[str, np.ndarray]]]


def _panels(
    data: Data, title: str, subtitle: str, *, rows: int = 1, height: float = 5.8
) -> tuple[Figure, list[list[Axes]]]:
    fig = Figure(figsize=(12, height), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.046, 1 - 0.46 / height, title, color=INK, weight="bold", size=18)
    fig.text(0.046, 1 - 0.81 / height, subtitle, color=MUTE, size=10.5)
    grid = fig.add_gridspec(
        rows,
        len(data),
        left=0.09,
        right=0.965,
        top=1 - 1.62 / height,
        bottom=(1.04 if rows == 1 else 0.78) / height,
        wspace=0.2,
        hspace=0.39,
    )
    panels = []
    for row in range(rows):
        panels.append([])
        for col, mid in enumerate(data):
            ax = fig.add_subplot(grid[row, col])
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, colors=MUTE, labelsize=9, pad=5)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.grid(axis="y", color=GRID, lw=0.8)
            if row == 0:
                ax.set_title(
                    NAMES[mid], loc="left", color=INK, size=12, weight="bold", pad=21
                )
            panels[-1].append(ax)
    return fig, panels


def _save(fig: Figure, path: Path, note: str) -> None:
    fig.text(0.5, 0.2 / fig.get_figheight(), note, ha="center", color=MUTE, size=10)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    publish(path, buffer.getvalue())


def _scatter(dst: Path, data: Data) -> None:
    fig, (axes,) = _panels(
        data,
        "Does protecting the first key help under both histories?",
        "Each point represents one test query. Positive gain means lower NLL with correction. Both axes compress the tails.",
        height=7.55,
    )
    bound = max(np.abs(x["test"][k]).max() for x in data.values() for k in ("G0", "G1"))
    limit = max(0.5, 1.2 * float(bound))
    positive = [t for t in (0.1, 0.5, 2, 10, 50) if t <= limit]
    ticks = [-t for t in reversed(positive)] + [0, *positive]
    for ax, model in zip(axes, data.values(), strict=True):
        x, y = (model["test"][k].ravel() for k in ("G0", "G1"))
        ax.set_xscale("asinh", linear_width=0.1)
        ax.set_yscale("asinh", linear_width=0.1)
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
        ax.minorticks_off()
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.axvline(0, color=MUTE, lw=1)
        ax.axhline(0, color=MUTE, lw=1)
        zero = (x == 0) | (y == 0)
        ax.scatter(x[zero], y[zero], alpha=0.4, s=9, c=MUTE, edgecolors="none")
        for right, top, color, text in (
            (True, True, TEAL, "Both help"),
            (False, False, ORANGE, "Both hurt"),
            (True, False, BLUE, "Reversal"),
            (False, True, BLUE, "Reversal"),
        ):
            mask = ((x > 0) == right) & ((y > 0) == top) & ~zero
            ax.scatter(x[mask], y[mask], alpha=0.32, s=9, c=color, edgecolors="none")
            ax.text(
                0.98 if right else 0.02,
                1.012 if top else -0.034,
                f"{text}   {mask.mean():.1%}",
                transform=ax.transAxes,
                color=color,
                ha="right" if right else "left",
                weight="bold",
                size=9.5,
            )
        ax.set_title(
            f"G₀ or G₁ equals zero   {zero.mean():.1%}",
            loc="right",
            size=10,
            color=MUTE,
            pad=21,
        )
        ax.tick_params(axis="x", pad=18)
    fig.supylabel(
        "Gain with a protected history  ·  G₁ (nats)", x=0.018, color=MUTE, size=11
    )
    _save(fig, dst / "scatter.png", "Gain with a K4 history  ·  G₀ (nats)")


def _effects(dst: Path, data: Data, *, positions: bool) -> None:
    if positions:
        title = "First-key correction by query position"
        subtitle = "Mean test gain in groups of 64 positions across eight documents. The final group contains 63 scored positions."
        name = "positions"
        note = "Zero-based query position   ·   Positive gains reduce next-token NLL"
    else:
        title = "Distribution of current and propagated effects"
        subtitle = "Test queries in 0.1-nat bins. The outer bins collect all gains below -1.5 and at or above +1.5 nats."
        name = "histogram"
        note = (
            "NLL reduction per test query (nats)   ·   Positive gains favor correction"
        )
    fig, panels = _panels(data, title, subtitle, rows=2, height=7.8)
    for row, (metric, label, first, second) in enumerate(STATES):
        for ax, model in zip(panels[row], data.values(), strict=True):
            for i, (line, color) in enumerate(((first, BLUE), (second, ORANGE))):
                x = model["test"][f"{metric}{i}"].astype(float)
                legend = f"{metric}{'₀₁'[i]}   {line}"
                if positions:
                    starts = np.arange(0, x.shape[1], 64)
                    ys = [x[:, start : start + 64].mean() for start in starts]
                    ax.plot(
                        (starts + np.minimum(starts + 63, x.shape[1] - 1)) / 2,
                        ys,
                        ("o-", "s--")[i],
                        lw=1.8,
                        ms=4,
                        label=legend,
                        color=color,
                    )
                else:
                    edges = np.r_[-np.inf, np.arange(-15, 16) / 10, np.inf]
                    ys = np.histogram(x, bins=edges)[0] / x.size
                    ax.bar(
                        np.arange(-15.5, 16) / 10 + (i - 0.5) * 0.044,
                        ys,
                        width=0.044,
                        color=color,
                        label=legend,
                    )
            if positions:
                ax.axhline(0, color=MUTE, lw=1)
                ax.set_xticks([0, 256, 512, 768, 1022])
                ax.set_xlim(0, 1022)
            else:
                ax.axvline(0, color=MUTE, lw=0.8)
                ax.set_xticks([-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
                ax.set_xlim(-1.64, 1.64)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1),
                borderaxespad=0,
                frameon=False,
                labelcolor=INK,
                fontsize=9,
                ncol=2,
                columnspacing=1.4,
                handlelength=1.6,
            )
        panels[row][0].set_ylabel(
            label + (" gain (nats)" if positions else " · Share of queries"),
            color=MUTE,
            size=10,
            labelpad=10,
        )
        lo, hi = zip(*(ax.get_ylim() for ax in panels[row]), strict=True)
        for ax in panels[row]:
            ax.set_ylim(min(lo), max(hi))
    _save(fig, dst / f"{name}.png", note)


def _potential(dst: Path, data: Data) -> None:
    fig, (axes,) = _panels(
        data,
        "Potential benefit of selective correction",
        "This local oracle uses the correct next token. An inference policy may achieve much smaller gains or increase loss.",
    )
    peak = 0.0
    for ax, model in zip(axes, data.values(), strict=True):
        for i, (split, color) in enumerate(
            (("calibration", BLUE), ("validation", ORANGE), ("test", TEAL))
        ):
            u = [
                np.maximum(model[split][key], 0).mean(dtype=float)
                for key in ("R0", "R05", "R1")
            ]
            y = -np.expm1(-np.array(u))
            peak = max(peak, y.max())
            bars = ax.bar(
                np.arange(3) + (i - 1) * 0.28,
                y,
                width=0.25,
                color=color,
                label=split.capitalize(),
            )
            ax.bar_label(
                bars, labels=[f"{v:.1%}" for v in y], color=INK, padding=4, fontsize=8.5
            )
        ax.set_xticks([0, 1, 2], ["λ = 0", "λ = 0.5", "λ = 1"])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.set_ylim(0, max(0.01, 1.14 * peak))
    axes[0].set_ylabel("Potential PPL reduction", color=MUTE, size=10, labelpad=8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        frameon=False,
        ncol=3,
        labelcolor=INK,
    )
    _save(
        fig,
        dst / "potential.png",
        "At λ = 1 a query contributes only when correction helps under both histories.",
    )


def plot(dst: Path, data: Data) -> None:
    """Render from scored arrays only, using one fixed order for the model panels."""
    if not data or not set(data).issubset(NAMES):
        raise ValueError("Expected Qwen3 counterfactual results")
    ordered = {mid: data[mid] for mid in NAMES if mid in data}
    _scatter(dst, ordered)
    _effects(dst, ordered, positions=False)
    _effects(dst, ordered, positions=True)
    _potential(dst, ordered)
