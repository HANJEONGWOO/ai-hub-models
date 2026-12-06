# SPDX-License-Identifier: BSD-3-Clause
"""Visualize fixed-quota GPU layer assignments and matched next-token losses."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from ranked_kv_figures import COLORS, LABELS, rows

REPORT = Path(__file__).parent / "experiments/gain_kv_gpu"
MODELS = {"qwen3_1_7b": "Qwen3-1.7B", "qwen3_4b": "Qwen3-4B", "qwen3_8b": "Qwen3-8B"}
ALLOCATION_NAME = "Relative Attention Output Error Minimization"
METHODS = ("early", "dp")
SPLITS = ("validation", "test")
ACCENT = "#16665b"


def selected_gain_labels(data: list[dict[str, str]]) -> dict[str, str]:
    """Mark the selected promotion with its rank across this model's layers."""
    labels = {r["layer"]: r["dp_tier"].title() for r in data}
    for tier, gain in (
        ("medium", "gain_low_to_medium_pp"),
        ("high", "gain_medium_to_high_pp"),
    ):
        ordered = sorted(data, key=lambda r: (-float(r[gain]), int(r["layer"])))
        for rank, r in enumerate(ordered, start=1):
            if r["dp_tier"] == tier:
                labels[r["layer"]] = f"{tier.title()} #{rank}"
    return labels


def layer_error_table(model: str, folder: Path, data: list[dict[str, str]]) -> None:
    selected = selected_gain_labels(data)
    half = len(data) // 2
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 1.45 + 0.32 * (half + 1)))
    fig.subplots_adjust(
        left=0.025,
        right=0.975,
        top=1 - 1.20 / fig.get_figheight(),
        bottom=0.035,
        wspace=0.055,
    )
    fig.suptitle(
        f"{MODELS[model]}   ·   Attention output error reduction by layer",
        x=0.025,
        y=0.975,
        ha="left",
        va="top",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.025,
        1 - 0.57 / fig.get_figheight(),
        "Reduction in percentage points   ·   Low → Medium raises V2 to V4   ·   Medium → High raises K4 to K8",
        va="top",
        fontsize=10.5,
        color="#344956",
    )
    fig.text(
        0.025,
        1 - 0.81 / fig.get_figheight(),
        f"Selected rank (#)   ·   Position among all {len(data)} layers for the highlighted gain, largest first",
        va="top",
        fontsize=10.5,
        color="#344956",
    )
    for ax, block in zip(axes, (data[:half], data[half:]), strict=True):
        ax.set_axis_off()
        table = ax.table(
            cellText=[
                [
                    r["layer"],
                    f"{float(r['gain_low_to_medium_pp']):.2f}",
                    f"{float(r['gain_medium_to_high_pp']):.2f}",
                    selected[r["layer"]],
                ]
                for r in block
            ],
            colLabels=["Layer", "Low → Medium", "Medium → High", "Selected"],
            colWidths=[0.13, 0.315, 0.315, 0.24],
            cellLoc="center",
            bbox=(0, 0, 1, 1),
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10.5)
        for (i, j), cell in table.get_celld().items():
            cell.set_edgecolor("#d3dbe0")
            cell.set_linewidth(0.55)
            if i == 0:
                cell.set_facecolor("#edf1f4")
                cell.set_text_props(weight="bold", color="#203440")
            elif (j, block[i - 1]["dp_tier"]) in ((1, "medium"), (2, "high")):
                tier = block[i - 1]["dp_tier"]
                cell.set_facecolor(COLORS[tier])
                cell.set_text_props(
                    weight="bold", color="white" if tier == "high" else "#152631"
                )
    fig.savefig(folder / "layer_error_table.png", dpi=180)
    plt.close(fig)


def layer_plot(model: str, folder: Path) -> None:
    data = sorted(rows(folder / "layers.csv"), key=lambda row: int(row["layer"]))
    n = len(data)
    depth = range(n)
    if n != (28 if model == "qwen3_1_7b" else 36) or [
        int(row["layer"]) for row in data
    ] != list(depth):
        raise ValueError(f"Unexpected layers for {model}")
    fig, (error, gain, bands) = plt.subplots(
        3,
        1,
        sharex=True,
        figsize=(13.6, 8.8),
        gridspec_kw={"height_ratios": [2.7, 1.9, 1.0]},
    )
    fig.subplots_adjust(top=0.84, bottom=0.075, left=0.15, right=0.985, hspace=0.46)
    fig.suptitle(
        f"{MODELS[model]}   ·   Attention output error and precision allocation",
        x=0.15,
        y=0.985,
        ha="left",
        fontweight="bold",
        fontsize=17,
    )
    for tier, marker in (("high", "s"), ("medium", "o"), ("low", "^")):
        error.plot(
            depth,
            [float(r[f"{tier}_error_pct"]) for r in data],
            color="#687480" if tier == "low" else COLORS[tier],
            marker=marker,
            ms=4,
            lw=1.8,
            label=LABELS[tier],
        )
    error.set_title(
        "Attention output error vs. FP16-KV   ·   linear to 1%, logarithmic above 1%",
        loc="left",
        fontweight="bold",
        fontsize=12,
    )
    error.set_ylabel("Relative squared error (%)")
    error.set_yscale("symlog", linthresh=1, linscale=0.55)
    ticks = [0, 0.5, 1, 2, 5, 10, 20, 50]
    error.set_yticks(ticks, [f"{t:g}" for t in ticks])
    peak = max(max(line.get_ydata()) for line in error.lines)
    error.set_ylim(0, max(55, 1.1 * peak))
    error.grid(axis="y", alpha=0.18)
    error.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *error.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.144, 0.95),
        ncol=3,
        frameon=False,
    )
    gain.plot(
        depth,
        [float(r["gain_low_to_medium_pp"]) for r in data],
        color=COLORS["medium"],
        marker="o",
        ms=3.2,
        lw=1.5,
        label="Low → medium  (V2 → V4)",
    )
    gain.plot(
        depth,
        [float(r["gain_medium_to_high_pp"]) for r in data],
        color=COLORS["high"],
        marker="s",
        ms=3.2,
        lw=1.5,
        label="Medium → high  (K4 → K8)",
    )
    gain.set_title(
        "Local attention error reduction", loc="left", fontweight="bold", fontsize=12
    )
    gain.set_ylabel("Reduction in relative\nsquared error (pp)")
    gain.axhline(0, color="#788085", lw=0.6)
    gain.legend(loc="upper right", frameon=False)
    gain.grid(axis="y", alpha=0.18)
    gain.spines[["top", "right"]].set_visible(False)
    bands.set_title(
        "Assigned precision in layer order", loc="left", fontweight="bold", fontsize=12
    )
    for j, code in enumerate(METHODS):
        states = [r[f"{code}_tier"] for r in data]
        if [states.count(k) for k in ("high", "medium", "low")] != [
            n // 4,
            n // 4,
            n // 2,
        ]:
            raise ValueError(f"Wrong quotas in {model}/{code}")
        bands.bar(
            depth,
            1,
            bottom=j - 0.5,
            width=0.97,
            color=[COLORS[t] for t in states],
            edgecolor="white",
            lw=0.6,
        )
        for layer, tier in enumerate(states):
            bands.text(
                layer,
                j,
                tier[0].upper(),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if tier == "high" else "#152631",
                fontweight="bold",
            )
    bands.set(xlim=(-0.5, n - 0.5), ylim=(1.55, -0.55), xlabel="Layer ID (0-based)")
    bands.set_xticks(list(depth), list(depth), fontsize=8)
    bands.set_yticks(
        range(len(METHODS)), ["Early", ALLOCATION_NAME.replace(" Output", "\nOutput")]
    )
    bands.tick_params(length=0)
    bands.spines[:].set_visible(False)
    fig.savefig(folder / "layer_allocation.png", dpi=168)
    plt.close(fig)
    layer_error_table(model, folder, data)


def scores(folder: Path) -> dict:
    raw = [r for r in rows(folder / "comparison.csv") if r["plan"] in METHODS]
    by_key = {(r["split"], r["plan"]): r for r in raw}
    if len(raw) != len(by_key) or set(by_key) != {
        (s, k) for s in SPLITS for k in METHODS
    }:
        raise ValueError(f"Incomplete model results in {folder}")
    for row in by_key.values():
        if int(row["scored_tokens"]) != 8184 or not math.isclose(
            math.exp(float(row["mean_nll"])), float(row["ppl"]), rel_tol=1e-10
        ):
            raise ValueError(f"Invalid perplexity for {folder}")
    return by_key


def quality_plot(model: str, folder: Path) -> None:
    means = scores(folder)
    docs = [r for r in rows(folder / "document_nll.csv") if r["plan"] in METHODS]
    fig, axes = plt.subplots(1, 2, sharex=True, figsize=(12.5, 5.85))
    fig.subplots_adjust(top=0.73, bottom=0.13, left=0.11, right=0.98, wspace=0.3)
    fig.suptitle(
        f"{MODELS[model]}   ·   Change in token NLL from Early",
        x=0.11,
        ha="left",
        y=0.97,
        fontweight="bold",
        fontsize=17,
    )
    upper = max(0.001, *(abs(float(r["delta_nll_vs_early"])) for r in docs))
    for split, ax in zip(SPLITS, axes, strict=True):
        early = sorted(
            (r for r in docs if r["split"] == split and r["plan"] == "early"),
            key=lambda r: r["file"],
        )
        if len(early) != 8 or len({r["file"] for r in early}) != 8:
            raise ValueError(f"Incomplete Early cohort in {split}")
        ax.axvline(0, lw=0.9, color="#43494e")
        matched = sorted(
            (r for r in docs if r["split"] == split and r["plan"] == "dp"),
            key=lambda r: r["file"],
        )
        delta = []
        for left, right in zip(early, matched, strict=True):
            if (
                left["tokens_sha256"] != right["tokens_sha256"]
                or left["file"] != right["file"]
                or int(right["scored_tokens"]) != 1023
                or int(left["scored_tokens"]) != 1023
            ):
                raise ValueError("Unmatched document or target count")
            delta.append(float(right["mean_nll"]) - float(left["mean_nll"]))
        pooled = float(means[split, "dp"]["delta_nll_vs_early"])
        if not math.isclose(math.fsum(delta) / 8, pooled, abs_tol=1e-9):
            raise ValueError(f"Document deltas disagree with {split} aggregate")
        values = [*delta, pooled]
        ax.hlines(range(9), 0, values, color=ACCENT, alpha=0.45, lw=1.25)
        ax.scatter(
            values,
            range(9),
            color=ACCENT,
            marker="D",
            s=32,
            label=ALLOCATION_NAME + " minus Early",
            zorder=3,
        )
        ax.set_title(
            split.title()
            + f"\nPPL    Early {float(means[split, 'early']['ppl']):.3f}"
            + f"    Proposed {float(means[split, 'dp']['ppl']):.3f}",
            loc="left",
            fontsize=10,
            pad=9,
            linespacing=1.7,
            fontweight="bold",
        )
        ax.axhline(7.5, color="#9fabb2", lw=0.75)
        ax.set_yticks(range(9), [f"Doc {i:02d}" for i in range(8)] + ["Pooled"])
        ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.set(
            xlim=(-upper * 1.12, upper * 1.12),
            ylim=(8.6, -0.65),
            xlabel="NLL difference (nats/token)   ·   Lower is better",
        )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
        ax.grid(axis="x", alpha=0.17)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.103, 0.905),
        frameon=False,
    )
    fig.savefig(folder / "quality_comparison.png", dpi=168)
    plt.close(fig)


def comparison_plot(report: Path) -> None:
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(12.8, 4.0))
    fig.subplots_adjust(top=0.70, bottom=0.18, left=0.13, right=0.98, wspace=0.15)
    fig.suptitle(
        ALLOCATION_NAME + "   ·   Change from Early",
        x=0.075,
        y=0.97,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.075,
        0.855,
        "GPU calibration and teacher-forced evaluation   ·   Lower is better in every column",
        fontsize=10,
    )
    cols = [[], [], []]
    for model in MODELS:
        folder = report / model
        means = scores(folder)
        data = rows(folder / "layers.csv")
        error = {
            code: math.fsum(float(r[f"{code}_error_pct"]) for r in data) / len(data)
            for code in METHODS
        }
        cols[0].append(error["dp"] - error["early"])
        for i, split in enumerate(SPLITS, 1):
            cols[i].append(float(means[split, "dp"]["delta_nll_vs_early"]))
    y = range(len(MODELS))
    for col, (ax, values, title, unit) in enumerate(
        zip(
            axes,
            cols,
            ["Local attention error", "Validation NLL", "Test NLL"],
            ["Percentage point change", "Change in nats/token", "Change in nats/token"],
            strict=True,
        )
    ):
        ax.axvline(0, color="#596269", lw=0.9)
        # Leave room on both sides of every point for its signed numeric label.
        axis_values = cols[1] + cols[2] if col else values
        left, right = min([*axis_values, 0]), max([*axis_values, 0])
        span = max(right - left, 1e-4)
        ax.set(
            xlim=(left - 0.32 * span, right + 0.32 * span),
            ylim=(len(MODELS) - 0.5, -0.5),
            xlabel=unit,
        )
        for yp, v in enumerate(values):
            ax.hlines(yp, 0, v, color=ACCENT, alpha=0.6, lw=1.2)
            ax.scatter(v, yp, s=35, marker="D", color=ACCENT, zorder=3)
            ax.annotate(
                f"{v:+.{3 if col == 0 else 4}f}",
                (v, yp),
                xytext=(5 if v >= 0 else -5, 0),
                textcoords="offset points",
                ha="left" if v >= 0 else "right",
                va="center",
                fontsize=8.7,
            )
        ax.set_title(title, loc="center", fontsize=12, fontweight="bold")
        ax.set_yticks(y, MODELS.values(), fontsize=9.4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="x", alpha=0.16)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.savefig(report / "gpu_comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--allocation-only", action="store_true")
    args = parser.parse_args()
    for name in [args.model] if args.model else MODELS:
        layer_plot(name, args.report_dir / name)
        if not args.allocation_only:
            quality_plot(name, args.report_dir / name)
    if not args.model and not args.allocation_only:
        comparison_plot(args.report_dir)
