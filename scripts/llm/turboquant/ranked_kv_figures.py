# SPDX-License-Identifier: BSD-3-Clause
"""Plot the GPU calibration ranking and paired document NLL for the frozen plans."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

REPORT = Path(__file__).parent / "experiments/ranked_kv_gpu"
COLORS = {"high": "#315a91", "medium": "#dc9853", "low": "#c1c8d0"}
LABELS = {"high": "High · K8/V4", "medium": "Medium · K4/V4", "low": "Low · K4/V2"}


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def allocation(report: Path) -> None:
    ranked = sorted(rows(report / "layers.csv"), key=lambda r: int(r["rank"]))
    if [int(r["rank"]) for r in ranked] != list(range(1, 29)):
        raise ValueError("Expected calibration ranks 1 through 28.")
    depth = sorted(ranked, key=lambda r: int(r["layer"]))
    x = range(len(depth))
    fig, (bars, grid) = plt.subplots(
        2,
        1,
        figsize=(11.8, 6.5),
        gridspec_kw={"height_ratios": [3.3, 1]},
    )
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.1, right=0.98, hspace=0.80)
    fig.suptitle(
        "Qwen3-1.7B · Layer allocation from K4/V2 attention error",
        x=0.1,
        y=0.98,
        ha="left",
        fontweight="bold",
        fontsize=17,
    )
    fig.legend(
        handles=[Patch(facecolor=COLORS[t], label=LABELS[t]) for t in COLORS],
        loc="upper left",
        bbox_to_anchor=(0.09, 0.934),
        ncol=3,
        frameon=False,
    )
    bars.bar(
        x,
        [float(r["low_error_pct"]) for r in ranked],
        color=[COLORS[r["ranked_tier"]] for r in ranked],
        width=0.82,
    )
    for boundary in (6.5, 13.5):
        bars.axvline(boundary, color="#596678", linewidth=0.9, linestyle="--")
    bars.set_title(
        "Baseline error by layer, highest first", loc="left", fontweight="bold"
    )
    bars.set(
        xlabel="Layer ID, ordered by calibration error",
        ylabel="FP16-KV-relative\nsquared output error (%)",
        xlim=(-0.65, 27.65),
    )
    bars.set_xticks(list(x), [r["layer"] for r in ranked], fontsize=9)
    bars.set_axisbelow(True)
    bars.grid(axis="y", alpha=0.2)
    bars.spines[["top", "right"]].set_visible(False)
    grid.set_title(
        "Precision assignment in model depth order", loc="left", fontweight="bold"
    )
    for j, key in enumerate(("ranked_tier", "early_tier")):
        for i, row in enumerate(depth):
            t = row[key]
            grid.add_patch(
                Rectangle(
                    (i - 0.5, j - 0.5),
                    1,
                    1,
                    facecolor=COLORS[t],
                    edgecolor="white",
                    linewidth=1,
                )
            )
            grid.text(
                i,
                j,
                t[0].upper(),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if t == "high" else "#172430",
                fontweight="bold",
            )
    grid.set(xlim=(-0.5, 27.5), ylim=(-0.5, 1.5), xlabel="Layer ID (0-based)")
    grid.set_xticks(list(x), [r["layer"] for r in depth], fontsize=9)
    grid.set_yticks([0, 1], ["Error-ranked", "Early"])
    grid.tick_params(length=0)
    grid.spines[:].set_visible(False)
    fig.savefig(report / "layer_allocation.png", dpi=180)
    plt.close(fig)


def quality(report: Path) -> None:
    docs = rows(report / "document_nll.csv")
    comparison = {(r["split"], r["plan"]): r for r in rows(report / "comparison.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.7), layout="constrained")
    fig.suptitle(
        "Qwen3-1.7B · Change in token NLL with error-ranked allocation",
        fontweight="bold",
        fontsize=16,
    )
    bound = max(
        abs(float(r["delta_nll_vs_early"])) for r in docs if r["plan"] == "ranked"
    )
    for ax, split in zip(axes, ("validation", "test"), strict=True):
        matched = sorted(
            (r for r in docs if r["split"] == split and r["plan"] == "ranked"),
            key=lambda r: r["file"],
        )
        if len(matched) != 8 or any(int(r["scored_tokens"]) != 1023 for r in matched):
            raise ValueError(f"Incomplete matched document cohort for {split}.")
        early, ranked = comparison[split, "early"], comparison[split, "ranked"]
        diffs = [float(r["delta_nll_vs_early"]) for r in matched]
        delta = float(ranked["delta_nll_vs_early"])
        if not math.isclose(math.fsum(diffs) / len(diffs), delta, abs_tol=1e-8):
            raise ValueError(f"Document deltas disagree with pooled NLL for {split}.")
        ax.set_title(
            f"{split.capitalize()}\nPPL    Early {float(early['ppl']):.3f}    ·    Ranked {float(ranked['ppl']):.3f}",
            loc="left",
            fontsize=11,
            fontweight="bold",
            pad=12,
        )
        ax.axvline(0, color="#515b65", linewidth=0.9)
        ax.barh(
            range(len(matched)),
            diffs,
            height=0.65,
            color=["#19816d" if v < 0 else "#ba7240" for v in diffs],
        )
        ax.axhline(7.6, color="#a1aab0", linewidth=0.7)
        ax.plot(delta, 8.45, marker="D", color="#203954", markersize=6)
        labels = []
        for row in matched:
            title = row["title"].strip(" =")
            for old, new in (
                (" @-@ ", "-"),
                ("( ", "("),
                (" )", ")"),
                (" '", "'"),
                (" ,", ","),
                (" :", ":"),
            ):
                title = title.replace(old, new)
            labels.append(fill(title, width=24))
        ax.set_yticks([*range(8), 8.45], [*labels, f"Pooled  {delta:+.4f}"], fontsize=9)
        ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.set_ylim(8.95, -0.6)
        width = max(bound * 1.1, 0.003)
        ax.set_xlim(-width, width)
        ax.set_xlabel("Ranked minus Early NLL (nats/token)\nLower favors error-ranked")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.14)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(report / "quality_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    args = parser.parse_args()
    allocation(args.report_dir)
    quality(args.report_dir)
