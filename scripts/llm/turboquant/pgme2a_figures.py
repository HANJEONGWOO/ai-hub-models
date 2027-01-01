# SPDX-License-Identifier: BSD-3-Clause
"""Display the predeclared A+B versus B+C control and the full PPL grid."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from boks_figures import INK, MUTED, _page, _save
from dckv_figures import BLUE, GOLD, GREEN, _style
from matplotlib.ticker import MaxNLocator
from pgme2a_design import PAIRS, SIZES
from pgme_figures import _index, _table

LABELS = {
    "dp": "DP + CTF",
    "single": "Single",
    "direct": "Direct Top-3",
    "marginal": "Marginal",
    "original": "Original · G8 + G7",
    "G8": "G8",
    "A": "A",
    "G7": "G7",
    "B": "B",
    "C": "C",
    "early": "Early · A + G7",
    "A+B": "A + B",
    "late": "Late · B + C",
    **{
        name: " + ".join(pair)
        for name, pair in PAIRS.items()
        if "+" in name and name != "A+B"
    },
    "harmful": "Harmful",
    "random": "Random",
}
CURVES = {
    "dp": (MUTED, "s"),
    "single": ("#774397", "^"),
    "direct": ("#a83461", "P"),
    "original": (GREEN, "v"),
    "A+B": (BLUE, "o"),
    "late": (GOLD, "D"),
}
SPLITS = {
    "old": "Previous test   /   retrospective",
    "new": "New test   /   32 unused documents",
}


def plot(dst: Path, out: dict) -> list[str]:
    rows = _index(
        out["summary"],
        ("split", "method", "n"),
        {(s, k, n) for s in SPLITS for k in LABELS for n in SIZES},
    )
    fig = _page(
        (15.8, 13.7),
        "Qwen3-4B    /    Test perplexity by calibration size",
        "A + B and B + C share probe B. Lower perplexity is better. Shading is relative to each test set.",
    )
    axes = fig.subplots(2, 2, height_ratios=[1, 2.25])
    fig.subplots_adjust(
        left=0.139, right=0.97, bottom=0.052, top=0.863, wspace=0.46, hspace=0.23
    )
    for j, (split, title) in enumerate(SPLITS.items()):
        ax, table = axes[:, j]
        _style(ax, "y")
        ax.set_title(title, weight="bold", color=INK, pad=10)
        ax.set_xlabel("Calibration documents", labelpad=5, color=MUTED)
        ax.set_xticks(range(len(SIZES)), SIZES)
        ax.yaxis.set_major_formatter("{x:.3f}")
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.axvspan(3.5, 4.5, color="#f1f5fa", zorder=-1)
        ax.set_xlim(-0.45, 4.45)
        values = np.array(
            [[rows[split, k, n]["test_ppl"] for n in SIZES] for k in LABELS]
        )
        _table(
            table,
            values,
            (values.max() - values) / (np.ptp(values) or 1),
            list(LABELS.values()),
            SIZES,
            ".4f",
        )
        for k, offset in zip(
            CURVES, np.linspace(-0.20, 0.20, len(CURVES)), strict=True
        ):
            i = list(LABELS).index(k)
            color, marker = CURVES[k]
            table.get_yticklabels()[i].set(color=color, weight="bold")
            ax.plot(
                np.arange(len(SIZES)) + offset,
                values[i],
                label=LABELS[k],
                color=color,
                marker=marker,
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=0.5,
                ls="--" if k in ("dp", "single", "direct", "original") else "-",
                lw=2.4 if k in ("A+B", "late") else 1.4,
            )
        ax.margins(y=0.09)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=len(CURVES),
        frameon=False,
        labelcolor=INK,
    )
    _save(
        fig,
        dst / "ppl.png",
        "100 nested document orders per size, except 64 evaluated once. Markers are offset horizontally to show coincident values.",
    )
    return ["ppl.png"]
