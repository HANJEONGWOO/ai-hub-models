# SPDX-License-Identifier: BSD-3-Clause
"""Plot KVEF calibration and local test errors using only the archived CSVs."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
from dp_placement_figure import INK, MUTE
from kv_plot_utils import rows
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
from projection_figures import GRID, _figure, _style
from refinement_data import publish

MODELS = {"qwen3_1_7b": ("Qwen3-1.7B", 28), "qwen3_4b": ("Qwen3-4B", 36)}
METHODS = {
    "baseline": "Independent",
    "unit": "Unit",
    "global": "Global",
    "v2": "KVEF-V2",
    "v4": "KVEF-V4",
    "all": "KVEF-All",
    "shuffled": "Shuffled \u03b3",
    "negative": "Negative",
    "guarded": "Guarded",
}
BLUE, TEAL, ORANGE = "#326aa5", "#007769", "#bc5019"
BINS = ("low", "medium", "high")


def _save(fig: Figure, path: Path) -> None:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    publish(path, buffer.getvalue())


def _histogram(folder: Path, models: list[str]) -> None:
    data = rows(folder / "histogram.csv")
    fig = _figure(
        13,
        6.4,
        "Cosine similarity of adjacent quantized keys",
        "Pairs use consecutive, non-overlapping positions within each KV head. Labels show test shares.",
    )
    axes = fig.subplots(1, len(models), squeeze=False, sharey=True)[0]
    fig.subplots_adjust(top=0.72, bottom=0.22, left=0.087, right=0.96, wspace=0.13)
    edges = np.linspace(-1, 1, 41)
    for ax, mid in zip(axes, models, strict=True):
        _style(ax)
        ax.set_title(MODELS[mid][0], weight="bold", color=INK, pad=12)
        ax.grid(axis="y", color=GRID)
        ax.set_xlim(-1, 1)
        ax.set_xticks([-1, -0.5, 0, 0.25, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for split in ("calibration", "test"):
            group = sorted(
                (r for r in data if r["model"] == mid and r["split"] == split),
                key=lambda r: float(r["left"]),
            )
            counts = np.array([int(r["count"]) for r in group])
            if (
                len(group) != 40
                or np.any(counts < 0)
                or counts.sum() == 0
                or not np.allclose([float(r["left"]) for r in group], edges[:-1])
                or not np.allclose([float(r["right"]) for r in group], edges[1:])
            ):
                raise ValueError(f"Invalid key histogram for {mid}/{split}")
            share = counts / counts.sum()
            if split == "calibration":
                ax.bar(
                    edges[:-1],
                    share,
                    width=0.05,
                    align="edge",
                    color="#93badd",
                    edgecolor="white",
                    linewidth=0.45,
                    label="Calibration",
                )
            else:
                ax.stairs(share, edges, color=ORANGE, lw=2, label="Test")
                for name, left, right in zip(
                    BINS, (0, 25, 35), (25, 35, 40), strict=True
                ):
                    ax.text(
                        (edges[left] + edges[right]) / 2,
                        0.98,
                        f"{name.title()}\n{share[left:right].sum():.1%}",
                        ha="center",
                        va="top",
                        transform=ax.get_xaxis_transform(),
                        color=INK,
                        size=9.5,
                    )
        for x in (0.25, 0.75):
            ax.axvline(x, color=MUTE, lw=1, ls="--")
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.23)
    axes[0].set_ylabel("Share of pairs per bin", color=MUTE)
    fig.supxlabel("Key cosine similarity", size=11, color=MUTE, y=0.115)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=2,
        loc="lower center",
        frameon=False,
        labelcolor=INK,
        bbox_to_anchor=(0.5, 0.014),
    )
    _save(fig, folder / "histogram.png")


def _gamma(folder: Path, models: list[str]) -> None:
    data = rows(folder / "gamma.csv")
    fig = _figure(
        13.8,
        8,
        "Calibrated feedback coefficients by layer and KV head",
        "A dot marks a bin that uses the head's global coefficient because of insufficient calibration data.",
    )
    axes = fig.subplots(
        3, len(models), squeeze=False, width_ratios=[MODELS[m][1] for m in models]
    )
    fig.subplots_adjust(
        top=0.77, bottom=0.115, left=0.107, right=0.9, hspace=0.3, wspace=0.12
    )
    for col, mid in enumerate(models):
        name, depth = MODELS[mid]
        axes[0, col].set_title(name, fontsize=13, weight="bold", color=INK, pad=12)
        for row, bucket in enumerate(BINS):
            ax = axes[row, col]
            _style(ax)
            entries = [
                r for r in data if r["model"] == mid and r["bin"].lower() == bucket
            ]
            table = np.full((8, depth), np.nan)
            fallback = np.zeros_like(table, dtype=bool)
            for r in entries:
                h, layer = int(r["head"]), int(r["layer"])
                if not (0 <= h < 8 and 0 <= layer < depth):
                    raise ValueError(f"Invalid head or layer for {mid}")
                table[h, layer] = float(r["gamma"])
                fallback[h, layer] = bool(int(r["fallback"]))
            if len(entries) != table.size or not np.all((table >= 0) & (table <= 1)):
                raise ValueError(f"Incomplete feedback table for {mid}/{bucket}")
            image = ax.imshow(
                table,
                interpolation="nearest",
                aspect="auto",
                cmap="viridis",
                vmin=0,
                vmax=1,
            )
            h, l = np.where(fallback)
            ax.scatter(l, h, s=10, color="white", ec=INK, lw=0.45)
            ax.set_yticks(range(8))
            ax.set_xticks([*range(0, depth, 4), depth - 1])
            if row < 2:
                ax.tick_params(labelbottom=False)
            if col == 0:
                ax.set_ylabel(bucket.title(), color=INK, weight="bold", labelpad=12)
    bar = fig.colorbar(image, cax=fig.add_axes([0.92, 0.115, 0.012, 0.655]))
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=10, length=0, colors=MUTE)
    bar.set_label("Feedback coefficient \u03b3", color=MUTE)
    fig.supxlabel("Layer", x=0.5, y=0.037, size=11, color=MUTE)
    fig.supylabel("KV head", y=0.44, x=0.027, size=11, color=MUTE)
    _save(fig, folder / "gamma.png")


def _terms(data: list[dict], mid: str, interaction: bool) -> np.ndarray:
    """Use a common denominator for all terms so the decomposition still adds up."""
    group = [r for r in data if r["model"] == mid]
    records = {r["method"]: r for r in group}
    if len(group) != len(METHODS) or records.keys() != METHODS.keys():
        raise ValueError(f"Incomplete method set for {mid}")
    keys = (
        ("individual", "interaction", "value_only_mse")
        if interaction
        else ("value_mse", "output_mse")
    )
    values = np.array([[float(records[m][k]) for k in keys] for m in METHODS])
    if not np.isfinite(values).all() or values[0, -1] <= 0:
        raise ValueError(f"Invalid error statistics for {mid}")
    if interaction:
        np.testing.assert_allclose(
            values[:, 0] + values[:, 1], values[:, 2], rtol=1e-5, atol=1e-12
        )
        return 100 * values / values[0, -1]
    if values[0, 0] <= 0:
        raise ValueError(f"Missing baseline value error for {mid}")
    return 100 * (values[1:] / values[0] - 1)


def _comparison(folder: Path, models: list[str], interaction: bool) -> None:
    data = rows(folder / "attention.csv")
    if interaction:
        title = "Individual and interaction terms in value-only output error"
        subtitle = "Blue and orange bars sum to the green diamond at fixed attention weights. Baseline total MSE equals 100%."
        fields = ("Individual", "Interaction", "Total")
        colors = (BLUE, ORANGE, TEAL)
        xlabel = "Error as a share of baseline total (%)"
        labels = list(METHODS.values())
    else:
        title = "Value reconstruction and attention output error"
        subtitle = "Test MSE change relative to independent value quantization. Negative values indicate lower error."
        fields = ("Value", "Output")
        colors = (BLUE, TEAL)
        xlabel = "Change from baseline (%)"
        labels = list(METHODS.values())[1:]
    values = [_terms(data, mid, interaction) for mid in models]
    lo, hi = min(0.0, float(np.min(values))), max(0.0, float(np.max(values)))
    gap = max(hi - lo, 0.1) * 0.04
    fig = _figure(15.2, 7.2, title, subtitle)
    grid = fig.add_gridspec(
        1, len(models), left=0.089, right=0.977, top=0.755, bottom=0.156, wspace=0.12
    )
    y = np.arange(len(labels))
    for column, mid in enumerate(models):
        split = grid[column].subgridspec(
            1, 2, width_ratios=[1, 0.3 * len(fields)], wspace=0.035
        )
        chart, table = fig.add_subplot(split[0]), fig.add_subplot(split[1])
        _style(chart)
        table.axis("off")
        table.set_xlim(0, len(fields))
        chart.set_title(MODELS[mid][0], loc="left", color=INK, weight="bold", pad=12)
        for ax in (chart, table):
            ax.set_ylim(len(labels) - 0.5, -0.5)
            ax.axhspan(
                labels.index("KVEF-All") - 0.5,
                labels.index("KVEF-All") + 0.5,
                fc="#e7f3ef",
                zorder=0,
            )
        chart.set_xlim(lo - gap, hi + gap)
        chart.set_yticks(y, labels if not column else [])
        chart.tick_params(axis="y", labelsize=10)
        chart.xaxis.set_major_locator(MaxNLocator(5))
        chart.grid(axis="x", color=GRID, linewidth=0.7)
        chart.axvline(0, color=MUTE, linewidth=0.9)
        for i, (field, color) in enumerate(zip(fields, colors, strict=True)):
            vals = values[column][:, i]
            if interaction and i == 2:
                chart.scatter(
                    vals,
                    y,
                    s=36,
                    marker="D",
                    color=color,
                    ec="white",
                    lw=0.65,
                    zorder=4,
                )
            else:
                chart.barh(y + (i - 0.5) * 0.27, vals, height=0.26, color=color)
            table.text(
                i + 0.94, -0.8, field, ha="right", color=color, size=9.0, weight="bold"
            )
            for pos, num in enumerate(vals):
                table.text(
                    i + 0.94,
                    pos,
                    f"{num:+.2f}" if not interaction else f"{num:.2f}",
                    ha="right",
                    va="center",
                    color=color,
                    size=10,
                    weight="bold" if labels[pos] == "KVEF-All" else "normal",
                )
    fig.supxlabel(xlabel, y=0.061, color=MUTE, size=11)
    _save(fig, folder / ("interaction.png" if interaction else "errors.png"))


def plot(folder: Path) -> None:
    ids = {r["model"] for r in rows(folder / "attention.csv")}
    models = [m for m in MODELS if m in ids]
    if not models or len(models) != len(ids):
        raise ValueError("Unknown model or missing KVEF results")
    _histogram(folder, models)
    _gamma(folder, models)
    _comparison(folder, models, False)
    _comparison(folder, models, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
