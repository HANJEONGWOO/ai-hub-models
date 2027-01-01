# SPDX-License-Identifier: BSD-3-Clause
"""Render the PGME-KV replay from post-selection CPU summaries."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from boks_design import PAIRS
from boks_figures import GRID, INK, MODELS, MUTED, _page, _save
from dckv_figures import BLUE, GOLD, GREEN, _style
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from pgme_search import SIZES

METHODS = {
    "dp": "DP + CTF",
    "mean": "Mean NLL",
    "single": "Single Effect",
    "greedy": "Greedy",
    "direct": "Direct Top-4",
    "depth": "Depth",
    "marginal": "Marginal Effect",
    "random": "PGME-Random",
    "late": "PGME-Late",
    "harmful": "PGME-Harmful",
    "early": "PGME-Early",
}
LINES = {
    "dp": (MUTED, "s"),
    "mean": (GOLD, "^"),
    "single": ("#7842a2", "v"),
    "direct": ("#a53563", "P"),
    "marginal": (BLUE, "o"),
    "early": (GREEN, "D"),
}
POSITIONS = ("early", "mixed", "late")
PREDICTORS = {
    ("single", 0): "Single",
    ("marginal", 5): "Marginal · 5",
    ("random", 2): "Random · 2",
    ("late", 2): "Late · 2",
    ("harmful", 2): "Harmful · 2",
    **{("early", k): f"Early · {k}" for k in range(6)},
}
HEAT = LinearSegmentedColormap.from_list("scores", ["#f5f8fc", "#9cd7cf"])


def _index(rows: list[dict], fields: tuple[str, ...], expected: set) -> dict:
    """Reject incomplete or repeated cells before plotting any aggregates."""
    data = {tuple(row[key] for key in fields): row for row in rows}
    if len(data) != len(rows) or data.keys() != expected:
        raise ValueError(f"Missing, unexpected or duplicate keys for {fields}")
    return data


def _table(
    ax: Axes,
    values: np.ndarray,
    shading: np.ndarray,
    labels: list[str],
    ticks: tuple[int, ...],
    fmt: str,
) -> None:
    ax.imshow(shading, aspect="auto", cmap=HEAT, vmin=0, vmax=1)
    ax.spines[:].set_visible(False)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(range(len(ticks)), list(map(str, ticks)))
    ax.xaxis.tick_top()
    ax.tick_params(length=0, colors=MUTED, pad=7, labelsize=10)
    for i in range(len(labels) - 1):
        ax.axhline(i + 0.5, color="white", lw=1)
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, format(value, fmt), color=INK, size=10, va="center", ha="center")


def _quality(path: Path, rows: list[dict], metric: str) -> None:
    data = _index(
        rows,
        ("model", "method", "n"),
        {(m, method, n) for m in MODELS for method in METHODS for n in SIZES},
    )
    nll = metric == "test_nll"
    name = "NLL (nats per token)" if nll else "perplexity"
    fig = _page(
        (14.8, 9.6),
        f"Test {name} by calibration size",
        "Lower is better. Curves show six methods. The grids show all eleven, with darker cells for lower values within each model.",
    )
    axes = fig.subplots(2, 2, height_ratios=[1, 1.15])
    fig.subplots_adjust(
        left=0.128, right=0.966, top=0.822, bottom=0.075, wspace=0.37, hspace=0.34
    )
    for col, (mid, model) in enumerate(MODELS.items()):
        ax, table = axes[:, col]
        _style(ax, "y")
        ax.set_title(model, weight="bold", color=INK, pad=14)
        ax.set_xlabel("Calibration documents", color=MUTED, labelpad=7)
        ax.set_xticks(range(len(SIZES)), list(map(str, SIZES)))
        ax.set_xlim(-0.5, len(SIZES) - 0.5)
        ax.axvspan(3.5, 4.5, color="#f1f5fa", zorder=-1)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter("{x:.4f}" if nll else "{x:.3f}")
        values = np.array(
            [[data[mid, method, n][metric] for n in SIZES] for method in METHODS]
        )
        _table(
            table,
            values,
            (values.max() - values) / (np.ptp(values) or 1),
            list(METHODS.values()),
            SIZES,
            ".5f" if nll else ".4f",
        )
        offsets = np.linspace(-0.22, 0.22, len(LINES))
        for (method, (color, marker)), offset in zip(
            LINES.items(), offsets, strict=True
        ):
            i = list(METHODS).index(method)
            table.get_yticklabels()[i].set(color=color, weight="bold")
            ax.plot(
                np.arange(len(SIZES)) + offset,
                values[i],
                color=color,
                marker=marker,
                markeredgewidth=0.6,
                markeredgecolor="white",
                markersize=7,
                lw=2.4 if method == "early" else 1.6,
                ls="--" if method in ("dp", "marginal") else "-",
                label=METHODS[method],
            )
        ax.margins(y=0.09)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.908),
        ncol=len(LINES),
        frameon=False,
        labelcolor=INK,
    )
    _save(
        fig,
        path,
        "Each size uses 100 document orders except the full 64, evaluated once. Horizontal offsets separate overlapping scores.",
    )


def _probe_count(path: Path, rows: list[dict]) -> None:
    probes = tuple(range(6))
    data = _index(
        rows,
        ("model", "n", "probes"),
        {(m, n, p) for m in MODELS for n in SIZES for p in probes},
    )
    fig = _page(
        (14.8, 12.1),
        "Test performance and search cost by number of early probes",
        "Each line connects 0 to 5 probes in order. Diamonds mark 2 probes. Identical costs and scores share one point.",
    )
    axes = fig.subplots(4, 2, height_ratios=[1.8, 1, 1, 1])
    fig.subplots_adjust(
        left=0.09, right=0.965, top=0.86, bottom=0.063, wspace=0.235, hspace=0.73
    )
    colors = (GOLD, "#a53563", "#7842a2", BLUE, GREEN)
    fields = (
        ("test_ppl", "Test PPL", ".4f"),
        ("test_nll", "Test NLL (nats per token)", ".5f"),
        ("evaluations", "Placement \u00d7 document evaluations", ",.2f"),
    )
    for col, (mid, model) in enumerate(MODELS.items()):
        ax = axes[0, col]
        _style(ax, "both")
        ax.set_title(model, weight="bold", color=INK, pad=12)
        ax.set_xlabel("Placement \u00d7 document evaluations", color=MUTED, labelpad=5)
        ax.set_ylabel("Test PPL", color=INK)
        ax.yaxis.set_major_formatter("{x:.2f}")
        panels = {}
        for i, (field, label, fmt) in enumerate(fields, start=1):
            values = np.array([[data[mid, n, p][field] for p in probes] for n in SIZES])
            panels[field] = values
            # Use a single scale for the changes within each panel so tiny
            # changes do not receive the same weight as large improvements.
            delta = values - values[:, :1]
            change = delta if field == "evaluations" else -delta
            table = axes[i, col]
            _table(
                table,
                values,
                change / (change.max() or 1),
                [str(n) for n in SIZES],
                probes,
                fmt,
            )
            table.set_title(
                f"{label}    /    Probes", color=INK, size=10.5, weight="bold", pad=10
            )
            table.get_xticklabels()[2].set(color=GREEN, weight="bold")
            for tick, color in zip(table.get_yticklabels(), colors, strict=True):
                tick.set(color=color, weight="bold")
        for n, x, y, color in zip(
            SIZES, panels["evaluations"], panels["test_ppl"], colors, strict=True
        ):
            ax.plot(
                x, y, color=color, marker="o", markersize=5, lw=1.5, label=f"{n} docs"
            )
            ax.scatter(
                x[2], y[2], color=color, marker="D", s=60, edgecolor="white", zorder=4
            )
        ax.margins(x=0.06, y=0.12)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.927),
        ncol=len(SIZES),
        frameon=False,
        labelcolor=INK,
    )
    _save(
        fig,
        path,
        "Rows show calibration size. Relative to 0 probes, darker cells mark larger drops in PPL or NLL and larger increases in mean evaluation count.",
    )


def _redundancy(path: Path, out: dict) -> None:
    splits = ("calibration", "test")
    triples = {
        (i + 1, j + 1, p + 1) for i, j in PAIRS for p in range(8) if p not in (i, j)
    }
    data = _index(
        out["redundancy"],
        ("model", "split", "i", "j", "probe"),
        {(m, s, *t) for m in MODELS for s in splits for t in triples},
    )
    summary = _index(
        out["redundancy_summary"],
        ("model", "split", "position"),
        {(m, s, p) for m in MODELS for s in splits for p in POSITIONS},
    )
    fig = _page(
        (14.8, 8.9),
        "Correlation of candidate NLL differences by probe position",
        "Pearson correlation across documents before and after perturbation. Positions use all changed layers in the probe and both candidates.",
    )
    axes = fig.subplots(2, 2, height_ratios=[1, 1.1])
    fig.subplots_adjust(
        left=0.115, right=0.962, top=0.78, bottom=0.14, wspace=0.295, hspace=0.49
    )
    labels = ["Strictly early", "Mixed", "Strictly late"]
    colors = (BLUE, GOLD)
    palette = LinearSegmentedColormap.from_list(
        "pearson", ["#c45f21", "#f6f9fc", "#19497d"]
    ).with_extremes(bad="#ebeff3")
    for col, (mid, model) in enumerate(MODELS.items()):
        heat, ax = axes[:, col]
        _style(ax, "x")
        ax.set(ylim=(2.5, -0.5), xlim=(-1.06, 1.06))
        ax.set_xticks(np.linspace(-1, 1, 9))
        ax.set_xlabel("Pearson r", color=INK, labelpad=8)
        ax.axvline(0, color=MUTED, ls="--", lw=1)
        ax.set_title(
            "Individual comparisons", color=INK, weight="bold", pad=10, size=11
        )
        heat.set_title(model, color=INK, weight="bold", pad=14)
        heat.spines[:].set_visible(False)
        heat.set_xticks([0, 1], ["Calibration · 64", "Test · 32"])
        heat.xaxis.tick_top()
        heat.tick_params(length=0, colors=MUTED, pad=7)
        for axis in (ax, heat):
            axis.set_yticks(range(3), labels)
        values = np.full((3, 2), np.nan)
        for s, split in enumerate(splits):
            heat.get_xticklabels()[s].set(color=colors[s], weight="bold")
            rows = [data[(mid, split, *t)] for t in sorted(triples)]
            for i, position in enumerate(POSITIONS):
                stats = summary[mid, split, position]
                points = np.array(
                    [r["pearson"] for r in rows if r["position"] == position],
                    dtype=float,
                )
                valid = points[np.isfinite(points)]
                if stats["count"] != len(points) or stats["valid"] != len(valid):
                    raise ValueError(
                        "Correlation summary counts differ from plotted comparisons"
                    )
                if not len(valid):
                    heat.text(
                        s,
                        i,
                        "No comparisons" if not len(points) else "Undefined",
                        ha="center",
                        va="center",
                        color=MUTED,
                    )
                    continue
                values[i, s] = valid.mean()
                if not np.isclose(values[i, s], stats["mean"]):
                    raise ValueError(
                        "Correlation mean differs from plotted comparisons"
                    )
                color = "white" if abs(values[i, s]) > 0.62 else INK
                heat.text(
                    s,
                    i - 0.12,
                    f"{values[i, s]:.3f}",
                    weight="bold",
                    size=13,
                    ha="center",
                    va="center",
                    color=color,
                )
                se = "—" if stats["se"] is None else f"{stats['se']:.3f}"
                heat.text(
                    s,
                    i + 0.19,
                    f"SE {se}    ·    n = {len(valid)}",
                    size=9.5,
                    ha="center",
                    va="center",
                    color=color,
                )
                y = i + (s - 0.5) * 0.38
                ax.scatter(
                    valid,
                    y + np.linspace(-0.11, 0.11, len(valid)),
                    s=12,
                    color=colors[s],
                    alpha=0.48,
                )
                ax.scatter(
                    values[i, s],
                    y,
                    marker="D",
                    s=65,
                    color=colors[s],
                    edgecolor="white",
                    zorder=3,
                )
        heat.imshow(values, cmap=palette, aspect="auto", vmin=-1, vmax=1)
        heat.axvline(0.5, color="white")
        for y in (0.5, 1.5):
            heat.axhline(y, color="white")
            ax.axhline(y, color=GRID, lw=0.8)
    _save(
        fig,
        path,
        "Diamonds show means. SE uses paired document bootstrap draws. Each dot represents one candidate pair and one probe. Vertical offsets separate dots.",
    )


def _transfer(path: Path, rows: list[dict]) -> None:
    splits = ("cv", "test")
    data = _index(
        rows,
        ("model", "split", "method", "probes"),
        {(m, s, *key) for m in MODELS for s in splits for key in PREDICTORS},
    )
    fields = (
        ("accuracy", "Accuracy (%) ↑", 100, ".1f"),
        ("rmse", "RMSE ↓", 1e3, ".2f"),
        ("regret", "Regret ↓", 1e3, ".3f"),
    )
    fig = _page(
        (14.8, 10.0),
        "Predicting the better candidate on an unseen background",
        "Each split scores 168 comparisons. Labels give the number of probes. RMSE and regret use 10⁻³ nats per token.",
    )
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(
        left=0.125, right=0.9, top=0.813, bottom=0.095, wspace=0.55, hspace=0.39
    )
    colors = (BLUE, GOLD)
    y = np.arange(len(PREDICTORS))
    focus = list(PREDICTORS).index(("early", 2))
    for i, (mid, model) in enumerate(MODELS.items()):
        for j, (field, label, scale, fmt) in enumerate(fields):
            ax = axes[i, j]
            _style(ax, "x")
            ax.set_title(
                f"{model}    /    {label}" if not j else label,
                weight="bold",
                color=INK,
                pad=12,
                size=11,
            )
            ax.set_yticks(y, list(PREDICTORS.values()) if not j else [])
            ax.set_ylim(len(y) - 0.5, -0.5)
            if not j:
                ax.get_yticklabels()[focus].set(color=GREEN, weight="bold")
            ax.axhspan(focus - 0.5, focus + 0.5, color="#e4f5f1", zorder=-1)
            ax.axhline(4.5, color=GRID, lw=0.9)
            for s, (split, color) in enumerate(zip(splits, colors, strict=True)):
                x = (
                    np.array([data[(mid, split, *key)][field] for key in PREDICTORS])
                    * scale
                )
                ax.scatter(
                    x,
                    y + (s - 0.5) * 0.27,
                    marker=("o", "D")[s],
                    color=color,
                    s=33,
                    edgecolor="white",
                    linewidth=0.5,
                )
                tx = 1.12 + 0.18 * s
                ax.text(
                    tx,
                    1.045,
                    ("CV", "Test")[s],
                    color=color,
                    weight="bold",
                    ha="center",
                    size=9.5,
                    transform=ax.transAxes,
                )
                for k, v in enumerate(x):
                    ax.text(
                        tx,
                        k,
                        format(v, fmt),
                        ha="center",
                        va="center",
                        color=color,
                        size=9.5,
                        weight="bold" if k == focus else "normal",
                        transform=ax.get_yaxis_transform(),
                    )
            ax.margins(x=0.09)
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=marker, ls="none", label=label)
            for c, marker, label in (
                (BLUE, "o", "CV · 32 → 32 calibration documents"),
                (GOLD, "D", "Test · 64 calibration → 32 test documents"),
            )
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.906),
        ncol=2,
        frameon=False,
        labelcolor=INK,
    )
    _save(
        fig,
        path,
        "The held-out background is excluded from every predictor. Marginal averages the original background and all five eligible probes.",
    )


def plot(dst: Path, out: dict[str, list[dict]]) -> list[str]:
    """Publish deterministic PNGs using the same rows as the CSV reports."""
    _quality(dst / "nll.png", out["summary"], "test_nll")
    _quality(dst / "ppl.png", out["summary"], "test_ppl")
    _probe_count(dst / "probe_count.png", out["probe_count"])
    _redundancy(dst / "redundancy.png", out)
    _transfer(dst / "transfer.png", out["transfer"])
    return ["nll.png", "ppl.png", "probe_count.png", "redundancy.png", "transfer.png"]
