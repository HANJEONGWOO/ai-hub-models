# SPDX-License-Identifier: BSD-3-Clause
"""Plot test perplexity and paired K4 head errors from the JKQ report CSVs."""

from __future__ import annotations

import argparse
import csv
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
from refinement_data import publish
from scipy.stats import spearmanr

NAMES = {
    "qwen3_1_7b": "Qwen3-1.7B",
    "qwen3_4b": "Qwen3-4B",
    "qwen3_8b": "Qwen3-8B",
    "llama_v3_2_3b_instruct": "Llama 3.2 3B Instruct",
    "llama_v3_1_8b_instruct": "Llama 3.1 8B Instruct",
}
INK, MUTE, GRID = "#162d47", "#53647b", "#dce4eb"
TEAL, ORANGE, BLUE = "#007769", "#c36020", "#326aa5"
PREFIXES = (2, 4, 8)


@dataclass
class Model:
    name: str
    m: int
    ppl: dict[str, float]
    key_change: np.ndarray
    kl_reduction: np.ndarray
    mass: np.ndarray
    output_reduction: np.ndarray


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _load(folder: Path) -> list[Model]:
    summary = _rows(folder / "summary.csv")
    heads = _rows(folder / "heads.csv")
    ids = {row["model"] for row in summary}
    if not ids or not ids.issubset(NAMES):
        raise ValueError(f"Missing or unknown JKQ model IDs in {ids}")
    models = []
    for mid, name in NAMES.items():
        if mid not in ids:
            continue
        rows = [r for r in summary if r["model"] == mid]
        ppl = {r["method"]: float(r["test_ppl"]) for r in rows}
        if len(ppl) != len(rows) or not all(
            np.isfinite(x) and x > 0 for x in ppl.values()
        ):
            raise ValueError(f"Duplicate methods or invalid test perplexity for {mid}")
        chosen = [r["method"] for r in rows if int(r["selected"])]
        if len(chosen) != 1 or chosen[0] not in {f"jkq{m}" for m in PREFIXES}:
            raise ValueError(f"Expected one validation-selected JKQ row for {mid}")
        method = chosen[0]
        m = int(method.removeprefix("jkq"))
        by_method = {"baseline": {}, method: {}}
        for row in heads:
            if row["model"] != mid or row["method"] not in by_method:
                continue
            key = int(row["layer"]), int(row["head"])
            group = by_method[row["method"]]
            if key in group:
                raise ValueError(f"Duplicate head for {mid} / {row['method']} / {key}")
            group[key] = row
        base, jkq = by_method["baseline"], by_method[method]
        if not base or base.keys() != jkq.keys():
            raise ValueError(f"Unpaired baseline and {method} heads for {mid}")

        key_change, kl_change = (
            np.array([float(jkq[k][metric]) - float(base[k][metric]) for k in base])
            for metric in ("key_mse", "attention_kl")
        )
        mass = np.array([float(r[f"prefix_mass_{m}"]) for r in base.values()])
        output_change = np.array(
            [float(jkq[k]["output_relative_mse_reduction_pct"]) for k in base]
        )
        if not np.isfinite([key_change, kl_change, output_change, mass]).all():
            raise ValueError(f"Non-finite head measurements for {mid}")
        models.append(
            Model(
                name,
                m,
                ppl,
                key_change,
                -kl_change,
                mass,
                output_change,
            )
        )
    return models


def _panels(
    models: list[Model], title: str, subtitle: str
) -> tuple[Figure, list[Axes]]:
    n = len(models)
    columns = 2 if n == 4 else min(n, 3)
    rows = (n + columns - 1) // columns
    height = 1.98 + 3.57 * rows
    fig = Figure(figsize=(max(11.8, 5.5 * columns), height), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.04, 1 - 0.47 / height, title, color=INK, weight="bold", size=18)
    fig.text(0.04, 1 - 0.82 / height, subtitle, color=MUTE, size=11)
    grid = fig.add_gridspec(
        rows,
        2 * columns,
        top=1 - 1.73 / height,
        bottom=1 / height,
        left=1.12 / fig.get_figwidth(),
        right=0.965,
        hspace=0.43,
        wspace=0.70,
    )
    panels = []
    for i, model in enumerate(models):
        row, col = divmod(i, columns)
        # Center an incomplete last row.
        start = 2 * col + (columns * rows - n if row else 0)
        ax = fig.add_subplot(grid[row, start : start + 2])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=MUTE, labelsize=9, pad=5)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_title(model.name, loc="left", weight="bold", size=12, color=INK, pad=25)
        ax.set_title(
            f"JKQ-{model.m}", loc="right", weight="bold", size=11, color=TEAL, pad=25
        )
        panels.append(ax)
    return fig, panels


def _note(ax: Axes, text: str) -> None:
    ax.text(0, 1.04, text, transform=ax.transAxes, color=MUTE, size=10)


def _save(fig: Figure, path: Path) -> None:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    publish(path, buffer.getvalue())


def _ppl(folder: Path, models: list[Model]) -> None:
    fig, panels = _panels(
        models,
        "Test perplexity by prefix length",
        "Lower is better. The ring marks the attention-weighted JKQ variant selected by validation NLL.",
    )
    for ax, model in zip(panels, models, strict=True):
        ppl = model.ppl
        base, selected = ppl["baseline"], ppl[f"jkq{model.m}"]
        reduction = 100 * (base - selected) / base
        change = "unchanged"
        if reduction:
            change = f"{abs(reduction):.3f}% {'lower' if reduction > 0 else 'higher'}"
        _note(ax, f"Baseline {base:.4f}  →  {selected:.4f}   ·   {change}")
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.set_xscale("log", base=2)
        ax.set_xticks((1, *PREFIXES), ("1", "2", "4", "8"))
        ax.set_xlim(2**-0.17, 2**3.17)
        ax.axhline(base, color=MUTE, ls="--", lw=1.5, label="Baseline")
        for mode, xs, label, tint, style in (
            ("oracle", (1, *PREFIXES), "Oracle FP16", BLUE, "s:"),
            ("uniform", PREFIXES, "Uniform JKQ", ORANGE, "^--"),
            ("jkq", PREFIXES, "Attention-weighted JKQ", TEAL, "o-"),
        ):
            ax.plot(
                xs,
                [ppl[f"{mode}{m}"] for m in xs],
                style,
                ms=6,
                lw=2,
                color=tint,
                label=label,
            )
        ax.scatter(
            model.m, selected, s=185, facecolor="none", edgecolor=INK, lw=1.6, zorder=4
        )
        ax.margins(y=0.12)
    fig.supylabel("Test perplexity", x=0.015, size=11, color=MUTE)
    fig.supxlabel(
        "Prefix length m (tokens)", y=0.46 / fig.get_figheight(), size=11, color=MUTE
    )
    fig.legend(
        handles=panels[0].get_lines(),
        loc="lower center",
        ncol=4,
        frameon=False,
        labelcolor=INK,
    )
    _save(fig, folder / "ppl.png")


def _threshold(values: np.ndarray) -> float:
    """Keep typical changes visible alongside a few exceptionally large changes."""
    nonzero = np.abs(values[values != 0])
    return 10.0 ** round(np.log10(np.median(nonzero))) if nonzero.size else 1.0


def _scatter(folder: Path, models: list[Model], *, mass: bool) -> None:
    if mass:
        title = "Prefix attention mass and attention output error"
        xlabel = "Reference attention mass on the first m keys"
        ylabel = "Output relative MSE reduction (%)"
    else:
        title = "Key reconstruction error and attention divergence"
        xlabel = "Key MSE change (JKQ \u2212 baseline)"
        ylabel = "Attention KL reduction"
    fig, panels = _panels(
        models,
        title,
        "One dot per KV head in each K4 layer. Error changes use symmetric log scales, linear near zero.",
    )
    for ax, model in zip(panels, models, strict=True):
        x = model.mass if mass else model.key_change
        y = model.output_reduction if mass else model.kl_reduction
        rho = f"{spearmanr(x, y).statistic:+.3f}" if np.ptp(x) and np.ptp(y) else "n/a"
        if mass:
            ax.set_xlim(-0.025, 1.025)
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            counts = f"{(y > 0).sum()}/{len(y)} lower error"
        else:
            ax.axvline(0, color=MUTE, lw=0.9)
            ax.set_xscale("symlog", linthresh=_threshold(x))
            ax.xaxis.get_major_locator().set_params(numticks=6)
            counts = f"{((x > 0) & (y > 0)).sum()}/{len(y)} MSE ↑, KL ↓"
        _note(ax, f"Spearman \u03c1 = {rho}   ·   {counts}")
        ax.set_yscale("symlog", linthresh=_threshold(y))
        ax.minorticks_off()
        ax.axhline(0, color=MUTE, lw=0.9)
        ax.scatter(
            x,
            y,
            c=np.where(y > 0, TEAL, np.where(y < 0, ORANGE, MUTE)),
            alpha=0.67,
            s=24,
            edgecolors="none",
            zorder=3,
        )
    fig.supylabel(
        ylabel if mass else ylabel + " (baseline \u2212 JKQ)",
        x=0.012,
        size=11,
        color=MUTE,
    )
    fig.supxlabel(xlabel, y=0.38 / fig.get_figheight(), size=11, color=MUTE)
    _save(fig, folder / ("mass.png" if mass else "errors.png"))


def plot(folder: Path) -> None:
    models = _load(folder)
    _ppl(folder, models)
    _scatter(folder, models, mass=False)
    _scatter(folder, models, mass=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
