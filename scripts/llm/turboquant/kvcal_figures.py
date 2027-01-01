# SPDX-License-Identifier: BSD-3-Clause
"""Render the nested calibration study from post-selection CPU statistics."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
from boks_figures import GRID, INK, MODELS, MUTED, _page, _save
from dckv_figures import BLUE, GOLD, GREEN, _style
from kvcal_adaptive import CODES, SIZES
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.stats import spearmanr

METHODS = {
    "mean": ("Mean NLL", BLUE, "o"),
    "paired_se": ("Paired-SE", GOLD, "s"),
    "depth": ("Depth", "#7048a4", "P"),
    "residual_025": ("Depth + 0.25r", "#b03965", "v"),
    "residual_100": ("Depth + 1.00r", "#576d84", "^"),
    "dacs": ("DACS-KV", GREEN, "D"),
}
ADAPTIVE = {
    "uniform": ("Uniform", BLUE, "o"),
    "depth": METHODS["depth"],
    "variance": ("Variance", GOLD, "s"),
    "hybrid": ("Depth + var.", GREEN, "D"),
}
HEAT = LinearSegmentedColormap.from_list("magnitude", ["#f4f8fc", "#87c3dc", "#123f73"])


class Curve(NamedTuple):
    field: str
    title: str
    subtitle: str
    ylabel: str
    digits: int
    scale: float = 1.0
    table: str = "summary"


CURVES = {
    "ppl": Curve(
        "test_ppl",
        "Test perplexity of the selected KV placement",
        "Lower is better. Dashed lines show DP + CTF and dotted lines show the best test PPL among the 37 fixed placements.",
        "Test PPL",
        4,
    ),
    "spearman": Curve(
        "spearman",
        "Agreement between calibration and test rankings",
        "Spearman correlation over all 37 placements. Larger values indicate closer agreement with the independent test ranking.",
        "Spearman \u03c1",
        3,
        table="ranking",
    ),
    "regret": Curve(
        "regret",
        "Test NLL above the best fixed placement",
        "Regret is the gap between the chosen placement and the lowest test NLL among the 37 candidates. Lower is better.",
        "Regret  (10⁻³ nats / token)",
        2,
        1000,
    ),
    "optimal": Curve(
        "optimal_rate",
        "How often calibration selects the test winner",
        "The target is the best of 37 placements on 32 test documents. At 64 calibration documents, each method has one hit or miss.",
        "Test winner selected (%)",
        0,
        100,
    ),
    "adaptive": Curve(
        "ppl_improvement_pct",
        "Document allocation at equal evaluation cost",
        "Each budget includes DP + CTF and the two initial documents per placement. Positive values indicate lower test PPL than DP + CTF.",
        "Test PPL reduction (%)",
        3,
        table="adaptive_calibration",
    ),
}


def _nested(out: dict, table: str, mid: str) -> list[dict]:
    return [
        r
        for r in out[table]
        if r["model"] == mid
        and r["cohort"] == "nested"
        and (table != "ranking" or r.get("family", "predict") == "predict")
    ]


def _series(
    out: dict, spec: Curve, mid: str, methods: dict
) -> tuple[dict[str, np.ndarray], list[dict]]:
    rows = _nested(out, spec.table, mid)
    lookup = {(r["method"], r["n"]): r for r in rows}
    if len(lookup) != len(rows) or set(lookup) != {
        (m, n) for m in methods for n in SIZES
    }:
        raise ValueError(
            f"Incomplete or duplicate nested series for {spec.table}/{mid}"
        )
    data = {
        m: np.array([lookup[m, n][spec.field] for n in SIZES], dtype=float) * spec.scale
        for m in methods
    }
    return data, rows


def _table(ax: Axes, data: dict, methods: dict, ticks: list[str], spec: Curve) -> None:
    """Show values below each panel, including coincident curves."""
    ax.set_axis_off()
    ax.set(xlim=(-2.5, 5.5), ylim=(len(methods) - 0.5, -1.5))
    for i, (m, (label, color, marker)) in enumerate(methods.items()):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f5f8fb", zorder=-2)
        ax.plot([-2.42, -2.13], [i, i], lw=1.7, color=color)
        ax.scatter(-2.275, i, marker=marker, color=color, s=25, zorder=3)
        ax.text(-2.01, i, label, color=color, size=9.5, va="center", weight="bold")
        for j, value in enumerate(data[m]):
            text = f"{value:.{spec.digits}f}" if np.isfinite(value) else "—"
            if spec.field == "optimal_rate" and j == 5:
                if value not in (0, 100):
                    raise ValueError("The full pool yields one hit or miss")
                text = "Hit" if value else "Miss"
            ax.text(
                j,
                i,
                text,
                color=INK,
                size=9.5,
                va="center",
                ha="center",
            )
    for j, tick in enumerate(ticks):
        ax.text(
            j, -1, tick, color=MUTED, ha="center", va="center", weight="bold", size=9
        )
    ax.axhline(-0.5, color=GRID, lw=0.9)
    ax.axvline(4.5, color=GRID, lw=1.1)


def _curve(path: Path, out: dict, spec: Curve) -> None:
    adaptive = spec.table == "adaptive_calibration"
    methods = ADAPTIVE if adaptive else METHODS
    ticks = [f"{n * 37:,}" if adaptive else str(n) for n in SIZES]
    fig = _page((14.8, 8.5), spec.title, spec.subtitle)
    axes = fig.subplots(2, 2, height_ratios=[3.2, 1.5 if adaptive else 2.0])
    fig.subplots_adjust(
        left=0.077, right=0.972, top=0.798, bottom=0.088, wspace=0.207, hspace=0.35
    )
    for col, (mid, model) in enumerate(MODELS.items()):
        ax = axes[0, col]
        _style(ax, "y")
        data, rows = _series(out, spec, mid, methods)
        ax.set_title(model, color=INK, weight="bold", pad=14)
        ax.set_ylabel(spec.ylabel, color=INK, labelpad=8)
        ax.set_xticks(range(6), ticks)
        ax.set_xlim(-0.37, 5.37)
        ax.axvspan(4.63, 5.37, color="#edf3f9", zorder=-1)
        ax.set_xlabel(
            "Placement \u00d7 document evaluations"
            if adaptive
            else "Documents per placement under uniform allocation",
            color=MUTED,
            labelpad=6,
        )
        if spec.field == "test_ppl":
            for key, style in (("dp_ppl", "--"), ("oracle_ppl", ":")):
                (reference,) = {r[key] for r in rows}
                ax.axhline(reference, ls=style, color=MUTED, lw=1.5)
        elif spec.field in ("regret", "ppl_improvement_pct"):
            ax.axhline(0, ls="--", color=MUTED, lw=1.0)
        ax.margins(y=0.08)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        offsets = np.linspace(-0.21, 0.21, len(methods))
        # At full coverage the winner is binary, unlike the rates at N < 64.
        # Do not imply a trend between the last rate and that single outcome.
        last = 5 if spec.field == "optimal_rate" else 6
        for (m, (_, color, marker)), offset in zip(
            methods.items(), offsets, strict=True
        ):
            x = np.arange(6) + offset
            ax.plot(x[:last], data[m][:last], color=color, linewidth=1.5, alpha=0.92)
            ax.plot(
                x,
                data[m],
                color=color,
                linewidth=0,
                marker=marker,
                markersize=5.8,
                markeredgecolor="white",
                markeredgewidth=0.5,
                zorder=3,
            )
        if spec.field == "optimal_rate":
            upper = max(max(v) for v in data.values()) or 100
            ax.set_ylim(-0.07 * upper, upper * 1.075)
            ax.yaxis.set_major_locator(MaxNLocator(6, integer=True))
        _table(axes[1, col], data, methods, ticks, spec)
    _save(
        fig,
        path,
        "The first five budgets summarize 100 nested document orders. The shaded column uses the full pool once. Horizontal offsets separate methods.",
    )


def _sd(path: Path, out: dict) -> None:
    fig = _page(
        (14.5, 9.0),
        "First changed layer and variation across documents",
        "Each point represents one of the 36 changes from DP + CTF. The vertical axis shows the sample SD of the paired change in NLL.",
    )
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(
        left=0.085, right=0.962, top=0.80, bottom=0.185, wspace=0.19, hspace=0.42
    )
    for col, (mid, model) in enumerate(MODELS.items()):
        rows = sorted(
            (r for r in out["depth_candidates"] if r["model"] == mid and r["n"] == 64),
            key=lambda r: r["code"],
        )
        if tuple(r["code"] for r in rows) != CODES[1:]:
            raise ValueError("Missing or duplicate change in the depth panel")
        depth = np.array([r["depth"] for r in rows])
        size = np.array([r["group_count"] for r in rows])
        x = depth.astype(float)
        for h in np.unique(depth):
            if (depth == h).sum() > 1:
                x[depth == h] += np.linspace(-0.25, 0.25, (depth == h).sum())
        limit = max(max(r["cal_sd"], r["test_sd"]) for r in rows) * 1110 or 1
        for i, (key, split) in enumerate(
            (("cal_sd", "Calibration · 64"), ("test_sd", "Test · 32"))
        ):
            ax = axes[i, col]
            _style(ax, "both")
            ax.set_title(
                f"{model}    /    {split}",
                loc="left",
                weight="bold",
                color=INK,
                size=11,
                pad=11,
            )
            y = np.array([r[key] for r in rows]) * 1000
            ax.set(xlim=(-0.5, depth.max() + 1), ylim=(0, limit))
            ax.set_xticks(range(0, depth.max() + 1, 4))
            if np.ptp(y) > 0:
                ax.text(
                    0.99,
                    1.06,
                    f"Spearman \u03c1 = {spearmanr(depth, y).statistic:.3f}",
                    transform=ax.transAxes,
                    ha="right",
                    size=10,
                    color=MUTED,
                )
            if not col:
                ax.set_ylabel("SD  (10⁻³ nats / token)", color=INK, labelpad=7)
            if i == 1:
                ax.set_xlabel("First changed layer (0-based)", color=INK, labelpad=7)
            for k, marker, color in ((2, "o", BLUE), (1, "D", GOLD)):
                mask = size == k
                ax.scatter(
                    x[mask],
                    y[mask],
                    c=color,
                    marker=marker,
                    s=44,
                    edgecolors="white",
                    linewidths=0.6,
                    alpha=0.82,
                )
    fig.legend(
        handles=[
            Line2D([], [], marker=m, color=c, lw=0, label=n)
            for m, c, n in (("D", GOLD, "Single group"), ("o", BLUE, "Group pair"))
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.052),
        frameon=False,
        ncol=2,
    )
    _save(
        fig,
        path,
        "Horizontal offsets separate placements with the same depth. Correlations use the original layer indices.",
    )


def _heat(
    ax: Axes,
    values: np.ndarray,
    labels: list[str],
    limit: float,
    *,
    frequency: bool = False,
) -> None:
    ax.imshow(values, cmap=HEAT, aspect="auto", vmin=0, vmax=limit)
    ax.spines[:].set_visible(False)
    ax.set_yticks(range(len(values)), labels)
    ax.set_xticks(range(6), list(map(str, SIZES)))
    ax.tick_params(length=0, colors=MUTED, pad=6, labelsize=9.5)
    ax.xaxis.tick_top()
    ax.axvline(4.5, color=MUTED, lw=1.1)
    for (i, j), v in np.ndenumerate(values):
        if frequency and not v:
            continue
        label = ("●" if j == 5 else f"{v:.0f}%") if frequency else f"{v:.1f}"
        ax.text(
            j,
            i,
            label,
            va="center",
            ha="center",
            fontsize=9.5,
            color="white" if v > limit * 0.67 else INK,
        )


def _errors(path: Path, out: dict) -> None:
    fig = _page(
        (15.2, 9.4),
        "Error in estimating the mean change in NLL by layer depth",
        "Columns show calibration document counts. Rows show first changed layer and placement count. Units are 10⁻³ nats per token.",
    )
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(
        left=0.096, right=0.965, top=0.78, bottom=0.092, wspace=0.075, hspace=0.49
    )
    fields = (
        ("se", "Theoretical SE"),
        ("cal_rmse", "RMSE vs. calibration 64"),
        ("test_rmse", "RMSE vs. test 32"),
    )
    for i, (mid, model) in enumerate(MODELS.items()):
        rows = [r for r in out["depth_analysis"] if r["model"] == mid]
        depths = sorted({r["depth"] for r in rows})
        lookup = {(r["depth"], r["n"]): r for r in rows}
        if len(lookup) != len(rows) or set(lookup) != {
            (d, n) for d in depths for n in SIZES
        }:
            raise ValueError("Incomplete or duplicate depth series")
        labels = [f"{h}   ({lookup[h, 64]['placements']})" for h in depths]
        limit = max(r[key] for r in rows for key, _ in fields) * 1000 or 1
        for j, (key, title) in enumerate(fields):
            values = (
                np.array([[lookup[h, n][key] for n in SIZES] for h in depths]) * 1000
            )
            ax = axes[i, j]
            ax.set_title(
                f"{model}    /    {title}" if not j else title,
                size=11,
                color=INK,
                weight="bold",
                pad=12,
            )
            _heat(ax, values, labels if not j else [], limit)
    _save(
        fig,
        path,
        "Theoretical SE uses \u03c3/√N. Shading uses one scale per model. N = 64 uses all calibration documents once.",
    )


def _selection(path: Path, out: dict) -> None:
    shares = {}
    for mid in MODELS:
        rows = [r for r in _nested(out, "seed_results", mid) if r["method"] == "mean"]
        counts = np.zeros((len(CODES), len(SIZES)))
        for j, n in enumerate(SIZES):
            subset = [r for r in rows if r["n"] == n]
            runs = 100 if n < 64 else 1
            if len(subset) != runs or len({r["seed"] for r in subset}) != runs:
                raise ValueError("Expected one mean selection per nested seed")
            for r in subset:
                counts[CODES.index(r["selected"]), j] += 100 / runs
        shares[mid] = counts
    keep = np.flatnonzero(sum(shares.values()).sum(axis=1))
    height = max(5.5, 2.55 + len(keep) * 0.32)
    fig = _page(
        (14.6, height),
        "Placement choices under mean calibration NLL",
        "For 2 to 32 documents, cells show selection frequency across 100 orders. The dot at 64 marks the single full-pool choice.",
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(
        left=0.145,
        right=0.966,
        top=1 - 1.87 / height,
        bottom=0.60 / height,
        wspace=0.30,
    )
    labels = []
    for i in keep:
        code = CODES[i]
        groups = "+".join(f"G{k + 1}" for k in range(8) if code & (1 << k))
        labels.append(f"{code}   ·   {groups or 'DP'}")
    for ax, (mid, model) in zip(axes, MODELS.items(), strict=True):
        ax.set_title(model, color=INK, weight="bold", pad=12)
        _heat(ax, shares[mid][keep], labels, 100, frequency=True)
    _save(
        fig,
        path,
        "Blank cells indicate zero selections. Rows unused by both models are omitted. Group definitions differ between models.",
    )


def plot(dst: Path, out: dict[str, list[dict]]) -> list[str]:
    """Publish eight deterministic PNGs for the nested calibration protocol."""
    files = []
    for name, spec in CURVES.items():
        files.append(name + ".png")
        _curve(dst / files[-1], out, spec)
    for name, draw in (
        ("depth_std.png", _sd),
        ("depth_error.png", _errors),
        ("selection.png", _selection),
    ):
        draw(dst / name, out)
        files.append(name)
    return files
