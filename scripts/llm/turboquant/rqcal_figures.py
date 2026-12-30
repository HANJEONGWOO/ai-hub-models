# SPDX-License-Identifier: BSD-3-Clause
"""Plot the frozen four-split gain study using only rqcal_stats.analyze tables."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from refinement_data import publish
from rqcal_stats import BASE, GRID, LEVELS, SPLITS

MODELS = {"qwen3_1_7b": "Qwen3-1.7B", "qwen3_4b": "Qwen3-4B"}
TITLES = dict(
    calibration="Calibration",
    validation="Validation",
    test="Original test",
    heldout="New held-out test",
)
INK, MUTED, RULE = "#152944", "#506578", "#d8e1e9"
BLUE, ORANGE, GREEN = "#1758a6", "#b64712", "#057864"
HEAT = LinearSegmentedColormap.from_list("gain", ["#78b5f2", "#f5f7fa", "#ffae71"])


def _rows(rows: list[dict], mid: str, split: str) -> list[dict]:
    return [r for r in rows if r["model"] == mid and r["split"] == split]


def _panels(
    models: list[str], columns: int, title: str, note: str
) -> tuple[Figure, np.ndarray]:
    """One row per model. Align all comparison panels within that row."""
    heat = columns == 2
    width = 12 if heat else (14 if columns == 4 else 12.5)
    height = 1.56 + (4.15 if heat else 3.76) * len(models)
    fig = Figure(figsize=(width, height), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.04, 1 - 0.43 / height, title, color=INK, weight="bold", size=18)
    fig.text(0.04, 1 - 0.77 / height, note, color=MUTED, size=10.5)
    axes = fig.subplots(len(models), columns, squeeze=False)
    fig.subplots_adjust(
        left=0.10,
        right=0.97,
        top=1 - 1.48 / height,
        bottom=1.07 / height,
        wspace=0.21,
        hspace=0.31 if heat else 0.38,
    )
    for mid, row in zip(models, axes, strict=True):
        box = row[0].get_position()
        fig.text(
            0.03,
            (box.y0 + box.y1) / 2,
            MODELS[mid],
            rotation=90,
            ha="center",
            va="center",
            color=INK,
            size=13,
            weight="bold",
        )
        for ax in row:
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, colors=MUTED, labelsize=9, pad=5)
            if not heat:
                ax.set_axisbelow(True)
                ax.grid(color=RULE, lw=0.7)
                for axis in (ax.xaxis, ax.yaxis):
                    axis.set_major_locator(MaxNLocator(4))
                    axis.set_major_formatter("{x:g}")
    return fig, axes


def _save(fig: Figure, path: Path, footer: str) -> None:
    fig.text(0.5, 0.21 / fig.get_figheight(), footer, ha="center", size=10, color=MUTED)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    publish(path, buf.getvalue())


def _heatmaps(dst: Path, models: list[str], out: dict) -> None:
    matrices = {}
    selected = {}
    for mid in models:
        selected[mid] = next(
            (r["alpha"], r["beta"])
            for r in _rows(out["summary"], mid, "calibration")
            if r["method"] == "F"
        )
        for split in SPLITS:
            rows = _rows(out["candidates"], mid, split)
            by_pair = {(r["alpha"], r["beta"]): r for r in rows}
            if len(rows) != len(GRID) or set(by_pair) != set(GRID):
                raise ValueError(f"Incomplete gain grid for {mid} {split}")
            for key in ("ppl", "d1q"):
                matrices[mid, split, key] = np.array(
                    [[by_pair[a, b][key] for b in LEVELS] for a in LEVELS]
                )
    labels = [f"{v:+d}" if v else "0" for v in LEVELS]
    zero = LEVELS.index(0)
    for split in SPLITS:
        fig, axes = _panels(
            models,
            2,
            f"{TITLES[split]}   ·   Value centroid gains",
            "Blue cells improve on (0, 0). Orange cells worsen. The green outline marks F, selected on calibration only.",
        )
        for mid, row in zip(models, axes, strict=True):
            for ax, (key, name, digits) in zip(
                row,
                (
                    ("ppl", "Perplexity", 4),
                    ("d1q", "Forward KL   ·   nats per token", 6),
                ),
                strict=True,
            ):
                values = matrices[mid, split, key]
                changes = np.stack([matrices[mid, s, key] for s in SPLITS])
                bound = (
                    np.max(np.abs(changes - changes[:, zero, zero, None, None])) or 1.0
                )
                ax.set_title(name, color=INK, weight="bold", size=11.5, pad=10)
                ax.imshow(
                    values - values[zero, zero],
                    cmap=HEAT,
                    vmin=-bound,
                    vmax=bound,
                    aspect="auto",
                    interpolation="nearest",
                )
                ax.set_xticks(range(len(LEVELS)), labels)
                ax.set_yticks(range(len(LEVELS)), labels)
                ax.set_ylabel("Penultimate \u03b1 (%)", color=MUTED)
                for (i, j), value in np.ndenumerate(values):
                    pair = LEVELS[i], LEVELS[j]
                    ax.text(
                        j,
                        i,
                        f"{value:.{digits}f}",
                        size=10,
                        color=INK,
                        va="center",
                        ha="center",
                        weight="bold" if pair == BASE else "normal",
                    )
                    ax.add_patch(
                        Rectangle(
                            (j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="white"
                        )
                    )
                a, b = selected[mid]
                ax.add_patch(
                    Rectangle(
                        (LEVELS.index(b) - 0.47, LEVELS.index(a) - 0.46),
                        0.94,
                        0.92,
                        fill=False,
                        lw=2,
                        edgecolor=GREEN,
                    )
                )
        _save(
            fig,
            dst / f"heatmap_{split}.png",
            "Final layer β (%)   ·   Bold denotes the baseline. Each model and metric uses the same color scale across splits.",
        )


def _history(dst: Path, models: list[str], out: dict) -> None:
    fig, axes = _panels(
        models,
        4,
        "History effects with FP16 and quantized past KV",
        "Each point is one document and gain pair with \u03b1 ≠ 0. Orange marks opposite signs. The dashed line marks equal KL gains.",
    )
    for mid, row in zip(models, axes, strict=True):
        arrays = [
            1000
            * np.array(
                [
                    (r["hf"], r["hq"])
                    for r in _rows(out["effects"], mid, s)
                    if r["alpha"] != 0
                ]
            ).T
            for s in SPLITS
        ]
        limit = 1.08 * max(np.abs(arr).max() for arr in arrays) or 1.0
        for ax, split, (hf, hq) in zip(row, SPLITS, arrays, strict=True):
            reversal = hf * hq < 0
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
            ax.axhline(0, color=MUTED, lw=0.9)
            ax.axvline(0, color=MUTED, lw=0.9)
            ax.axline((0, 0), slope=1, ls="--", color=MUTED, lw=0.9)
            for mask, color in ((~reversal, BLUE), (reversal, ORANGE)):
                ax.scatter(hf[mask], hq[mask], color=color, s=13, lw=0, alpha=0.58)
            ax.set_title(TITLES[split], color=INK, size=11.5, weight="bold", pad=24)
            ax.text(
                0.5,
                1.02,
                f"Reversals   {reversal.sum()}/{reversal.size}   ({reversal.mean():.1%})",
                color=ORANGE,
                size=9.5,
                ha="center",
                transform=ax.transAxes,
                va="bottom",
            )
        row[0].set_ylabel(r"Low-bit history   $H_Q$", color=MUTED)
    _save(
        fig,
        dst / "history.png",
        "FP16 history   $H_F$   ·   Both axes in 10⁻³ nats per token. Positive values indicate lower KL.",
    )


def _gap(dst: Path, models: list[str], out: dict, key: str) -> None:
    metric, name = (
        ("KL", "generalization")
        if key == "abs_g_gap"
        else ("NLL", "generalization_nll")
    )
    fig, axes = _panels(
        models,
        3,
        f"Requantization variability and the {metric} gain gap",
        f"Each point is one gain pair. The gap is the absolute difference in {metric} improvement vs. baseline between calibration and each split.",
    )
    for mid, row in zip(models, axes, strict=True):
        data = [r for r in out["generalization"] if r["model"] == mid]
        xmax = 1000 * max(r["cal_i_rq_std"] for r in data) or 1.0
        ymax = 1000 * max(r[key] for r in data) or 1.0
        for ax, split in zip(row, SPLITS[1:], strict=True):
            ax.set(xlim=(-0.05 * xmax, 1.06 * xmax), ylim=(-0.05 * ymax, 1.06 * ymax))
            points = _rows(data, mid, split)
            for mag, color, marker in (
                (0, MUTED, "s"),
                (2, BLUE, "o"),
                (4, ORANGE, "^"),
            ):
                subset = [r for r in points if abs(r["alpha"]) == mag]
                ax.scatter(
                    [1000 * r["cal_i_rq_std"] for r in subset],
                    [1000 * r[key] for r in subset],
                    color=color,
                    marker=marker,
                    s=46,
                    lw=0.6,
                    edgecolors="white",
                    alpha=0.84,
                    label=f"|\u03b1| = {mag}%",
                )
            corr = {
                r["scope"]: "n/a" if r["spearman"] is None else f"{r['spearman']:+.2f}"
                for r in _rows(out["correlations"], mid, split)
                if r["calibration"] == "i_rq_std" and r["comparison"] == key
            }
            ax.set_title(TITLES[split], color=INK, size=11.5, weight="bold", pad=24)
            ax.text(
                0.5,
                1.02,
                f"Spearman \u03c1   {corr['grid']} all   ·   {corr['grid_nonzero_alpha']} for \u03b1 ≠ 0",
                ha="center",
                transform=ax.transAxes,
                va="bottom",
                color=MUTED,
                size=9.5,
            )
        row[0].set_ylabel(f"Absolute {metric} gain gap", color=MUTED)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        frameon=False,
        ncols=3,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.39 / fig.get_figheight()),
        labelcolor=INK,
    )
    _save(
        fig,
        dst / f"{name}.png",
        r"Calibration document SD of $I_{RQ}$   ·   Both axes in 10⁻³ nats per token",
    )


def plot(dst: Path, out: dict) -> None:
    """Render in fixed model and split order without writing over older results."""
    found = {r["model"] for r in out["candidates"]}
    if not found or not found.issubset(MODELS):
        raise ValueError("Expected Qwen3 gain study results")
    models = [mid for mid in MODELS if mid in found]
    _heatmaps(dst, models, out)
    _history(dst, models, out)
    for key in ("abs_g_gap", "abs_nll_gain_gap"):
        _gap(dst, models, out, key)
