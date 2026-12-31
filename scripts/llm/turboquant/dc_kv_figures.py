# SPDX-License-Identifier: BSD-3-Clause
"""DC-KV Phase 1. Draw the fixed exchanges separately from the calibration grid."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from boks_figures import INK, MODELS, MUTED, _page, _save
from dc_kv_gpu import CODES
from dckv_figures import BLUE, GOLD, GREEN, _style
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.stats import spearmanr

SPLITS = {
    "calibration": ("Calibration", 8),
    "validation": ("Validation", 8),
    "test": ("Test", 8),
    "heldout": ("Held-out", 32),
    "new": ("New", 32),
    "combined": ("Pooled", 64),
}
LABELS = [f"{name}  ·  {n}" for name, n in SPLITS.values()]
ROLES = ("DP + CTF", "Exchange", "Background", "Combined")
POOL = "Pooled combines Held-out and New. These previously examined documents support exploratory comparisons."
HISTORICAL = "Eight calibration documents per model. Rings mark G1 in 1.7B and G4 + G5 in 4B. Each point represents one change."


def _grid(out: dict, table: str, mid: str) -> list[dict]:
    items = sorted(
        (x for x in out[table] if x["model"] == mid),
        key=lambda x: (x["size"], x["groups"]),
    )
    if {x["exchange"] for x in items} != {
        c for c in range(256) if 1 <= c.bit_count() <= 2
    } or len(items) != 36:
        raise ValueError("Expected eight single groups and 28 group pairs")
    return items


def _ppl(path: Path, out: dict) -> None:
    fig = _page(
        (14, 7.7),
        "Perplexity across four KV placements",
        "Each cell shows PPL and its reduction relative to DP + CTF. Green indicates lower PPL and orange indicates higher PPL.",
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.14, right=0.973, top=0.74, bottom=0.1, wspace=0.08)
    colors = LinearSegmentedColormap.from_list("ppl", ["#fac18e", "#f5f8fb", "#82d7c1"])
    high = max(abs(x["ppl_improvement_pct"]) for x in out["summary"]) or 1
    for i, (mid, model) in enumerate(MODELS.items()):
        ax = axes[i]
        rows = {(x["split"], x["code"]): x for x in out["summary"] if x["model"] == mid}
        if len(rows) != 24:
            raise ValueError("Incomplete PPL panel")
        values = [
            [rows[s, c]["ppl_improvement_pct"] for c in CODES[mid]] for s in SPLITS
        ]
        ax.imshow(values, cmap=colors, aspect="auto", vmin=-high, vmax=high)
        ax.set_title(model, weight="bold", color=INK, pad=16)
        ax.set_xticks(
            range(4),
            [f"{role}\ncode {c}" for role, c in zip(ROLES, CODES[mid], strict=True)],
        )
        ax.set_yticks(range(6), LABELS if not i else [])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=8, colors=MUTED, labelsize=9.5)
        ax.spines[:].set_visible(False)
        for col, c in enumerate(CODES[mid]):
            for row, split in enumerate(SPLITS):
                x = rows[split, c]
                ax.text(
                    col,
                    row - 0.14,
                    f"{x['ppl']:.4f}",
                    ha="center",
                    va="center",
                    color=INK,
                    weight="bold",
                    size=11,
                )
                pct = values[row][col]
                ax.text(
                    col,
                    row + 0.19,
                    f"{pct:+.3f}%" if c else "Baseline",
                    ha="center",
                    va="center",
                    color=("#813306" if pct < 0 else "#005140") if c else MUTED,
                    size=9,
                )
            ax.axvline(col - 0.5, color="white", lw=2)
        for y in range(1, 6):
            ax.axhline(y - 0.5, color=MUTED if y == 5 else "white", lw=1.5)
    _save(fig, path, POOL)


def _deltas(path: Path, out: dict) -> None:
    fig = _page(
        (14, 7.7),
        "How the same exchange affects individual documents",
        "Dots show documents. Diamonds and whiskers show mean changes and paired bootstrap 95% intervals. Lower NLL is better.",
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.14, right=0.964, top=0.765, bottom=0.19, wspace=0.13)
    data = out["interaction_documents"]
    intervals = {(r["model"], r["split"]): r for r in out["interaction_effects"]}
    limit = (
        max(abs(r[k]) for r in data for k in ("delta_base", "delta_other")) * 1080 or 1
    )
    for i, (mid, model) in enumerate(MODELS.items()):
        ax = axes[i]
        _style(ax, "x")
        _, exchange, background, both = CODES[mid]
        ax.set_title(
            f"{model}    /    0 → {exchange}   and   {background} → {both}",
            color=INK,
            pad=14,
            weight="bold",
        )
        ax.set(xlim=(-limit, limit), ylim=(4.5, -0.5))
        ax.xaxis.set_major_locator(MaxNLocator(7))
        ax.set_yticks(range(5), LABELS[:-1] if not i else [])
        ax.axvline(0, ls="--", color=INK, lw=1)
        for j, (s, (_, n)) in enumerate(list(SPLITS.items())[:-1]):
            rows = [r for r in data if r["split"] == s and r["model"] == mid]
            if len(rows) != n:
                raise ValueError("Wrong document count")
            if j % 2 == 0:
                ax.axhspan(j - 0.5, j + 0.5, color="#f4f7fa", zorder=-1)
            jitter = (np.arange(n) * 0.61803399 % 1 - 0.5) * 0.21
            for field, offset, color in (
                ("delta_base", -0.18, BLUE),
                ("delta_other", 0.18, GOLD),
            ):
                x = np.array([r[field] for r in rows]) * 1000
                interval = intervals[mid, s]
                if not np.isclose(
                    x.mean(), 1000 * interval[field], rtol=1e-10, atol=1e-10
                ):
                    raise ValueError("Exchange interval and document mean disagree")
                ax.scatter(
                    x, j + offset + jitter, c=color, s=26, alpha=0.52, linewidths=0
                )
                bounds = [interval[field + suffix] * 1000 for suffix in ("_lo", "_hi")]
                ax.hlines(j + offset, *bounds, colors=INK, lw=1.2, zorder=3)
                ax.vlines(
                    bounds,
                    j + offset - 0.034,
                    j + offset + 0.034,
                    colors=INK,
                    lw=1.2,
                    zorder=3,
                )
                ax.scatter(
                    x.mean(),
                    j + offset,
                    c=INK,
                    s=46,
                    marker="D",
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=4,
                )
        ax.set_xlabel("ΔNLL    ·    10⁻³ nats per token", color=MUTED, labelpad=8)
    _save(
        fig,
        path,
        "Blue starts at DP + CTF. Orange starts at the changed background. Vertical offsets separate documents.",
    )


def _dependence(path: Path, out: dict) -> None:
    fig = _page(
        (12.6, 13.4),
        "Sources of variation in exchange effects",
        "Each row divides the total sum of squares across observed backgrounds and eight calibration documents.",
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.113, right=0.972, top=0.844, bottom=0.064, wspace=0.23)
    colors = LinearSegmentedColormap.from_list(
        "shares", ["#f2f7fc", "#77b7d5", "#113f70"]
    )
    fields = ("background_share", "document_share", "interaction_share")
    for i, (mid, model) in enumerate(MODELS.items()):
        ax = axes[i]
        rows = _grid(out, "variance_decomposition", mid)
        values = np.array([[x[k] for k in fields] for x in rows]) * 100
        ax.imshow(values, cmap=colors, aspect="auto", vmin=0, vmax=100)
        ax.set_title(model, color=INK, weight="bold", pad=12)
        ax.set_xticks(range(3), ["Background", "Document", "Interaction"])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(rows)), [r["groups"] for r in rows])
        ax.tick_params(length=0, colors=MUTED, labelsize=9, pad=6)
        ax.spines[:].set_visible(False)
        for j, row in enumerate(values):
            if rows[j]["exchange"] == CODES[mid][1]:
                ax.get_yticklabels()[j].set(color=GREEN, weight="bold")
            for col, v in enumerate(row):
                ax.text(
                    col,
                    j,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    size=9,
                    color="white" if v > 65 else INK,
                )
        ax.axhline(7.5, color=INK, lw=1.5)
        for x in (0.5, 1.5):
            ax.axvline(x, color="white", lw=2)
    _save(
        fig,
        path,
        "Darker cells indicate larger shares. Interaction includes residual variation. Green labels mark the two fixed exchanges.",
    )


def _correlations(path: Path, out: dict) -> None:
    fig = _page(
        (14.2, 8.5),
        "Configuration and exchange correlations",
        "Each coefficient compares paired changes across documents. The two configuration changes share the same baseline.",
    )
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(
        left=0.143, right=0.86, top=0.80, bottom=0.125, wspace=0.52, hspace=0.50
    )
    for i, (mid, model) in enumerate(MODELS.items()):
        rows = {r["split"]: r for r in out["covariance_analysis"] if r["model"] == mid}
        for j, m in enumerate(("pearson", "spearman")):
            ax = axes[i, j]
            _style(ax, "x")
            ax.set_title(
                f"{model}    /    {m.title()}",
                loc="left",
                color=INK,
                weight="bold",
                pad=11,
            )
            ax.set(xlim=(-1.04, 1.04), ylim=(5.5, -0.5))
            ax.set_xticks([-1, -0.5, 0, 0.5, 1])
            ax.set_yticks(range(6), LABELS if j == 0 else [])
            ax.axvline(0, color=MUTED, lw=1, ls="--")
            ax.axhspan(4.5, 5.5, color="#eaf2fa", zorder=-1)
            for key, marker, color, xpos in (
                ("config", "o", BLUE, 1.095),
                ("exchange", "D", GOLD, 1.285),
            ):
                ax.text(
                    xpos,
                    1.073,
                    key.title(),
                    transform=ax.transAxes,
                    color=color,
                    ha="center",
                    size=9.5,
                    weight="bold",
                )
                values = np.array([rows[s][key + "_" + m] for s in SPLITS], dtype=float)
                for y, v in enumerate(values):
                    ax.text(
                        xpos,
                        y,
                        f"{v:+.3f}" if np.isfinite(v) else "—",
                        transform=ax.get_yaxis_transform(),
                        color=color,
                        va="center",
                        ha="center",
                        size=9.5,
                        weight="bold" if y == 5 else "normal",
                    )
                if key == "config":
                    ax.hlines(
                        range(6),
                        values,
                        [rows[s]["exchange_" + m] for s in SPLITS],
                        color="#a3b5c6",
                        lw=2,
                    )
                ax.scatter(
                    values,
                    range(6),
                    s=45,
                    marker=marker,
                    c=color,
                    edgecolor="white",
                    zorder=4,
                )
    _save(fig, path, POOL)


def _effects(path: Path, out: dict, *, stability: bool) -> None:
    if stability:
        title = "Mean benefit and sign stability across calibration folds"
        subtitle = "Positive values indicate lower PPL. Each fold holds out one background or one document, then predicts the sign of the change."
        fields = ("lobo_sign_accuracy", "lodo_sign_accuracy")
        names = ("Held-out background", "Held-out document")
    else:
        title = "First changed layer and variability of exchange effects"
        subtitle = "For each change, average over documents or backgrounds, then measure the standard deviation across the remaining axis."
        fields = ("background_sd", "document_sd")
        names = ("Across backgrounds", "Across documents")
    fig = _page((14.2, 9.4), title, subtitle)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(
        left=0.096, right=0.964, top=0.798, bottom=0.178, wspace=0.185, hspace=0.40
    )
    for j, field in enumerate(fields):
        limit = (
            103
            if stability
            else max(r[field] for r in out["exchange_effects"]) * 1140 or 1
        )
        for i, (mid, model) in enumerate(MODELS.items()):
            ax = axes[i, j]
            _style(ax, "both")
            rows = _grid(out, "exchange_effects", mid)
            x = np.asarray(
                [r["ppl_improvement_pct" if stability else "depth"] for r in rows]
            )
            y = np.asarray([r[field] for r in rows]) * (100 if stability else 1000)
            ax.set_ylim(0, limit)
            ax.margins(x=0.08)
            if stability:
                ax.xaxis.set_major_locator(MaxNLocator(7))
                ax.axvline(0, color=MUTED, lw=1, ls="--")
                ax.set_yticks(range(0, 101, 25))
            else:
                ax.set_xlim(-0.5, max(x) + 1)
                ax.set_xticks(range(0, max(x) + 1, 4))
            if j == 0:
                ax.set_ylabel(
                    "Sign accuracy (%)" if stability else "SD  (10⁻³ nats / token)",
                    color=INK,
                    labelpad=7,
                )
            if i == 1:
                ax.set_xlabel(
                    "PPL reduction from mean ΔNLL (%)"
                    if stability
                    else "First changed layer (0-based)",
                    color=INK,
                    labelpad=7,
                )
            for size, marker, color in ((2, "o", BLUE), (1, "D", GOLD)):
                keep = [r["size"] == size for r in rows]
                ax.scatter(
                    x[keep],
                    y[keep],
                    s=46,
                    marker=marker,
                    c=color,
                    alpha=0.8,
                    edgecolor="white",
                    linewidth=0.6,
                )
            k = next(k for k, r in enumerate(rows) if r["exchange"] == CODES[mid][1])
            ax.scatter(
                x[k], y[k], s=145, facecolor="none", edgecolor=INK, linewidth=1.3
            )
            ax.set_title(
                f"{model}    /    {names[j]}",
                color=INK,
                loc="left",
                size=11,
                weight="bold",
                pad=10,
            )
            if not stability and np.ptp(y) > 0:
                rho = spearmanr(x, y).statistic
                ax.text(
                    0.99,
                    1.06,
                    f"Spearman \u03c1 = {rho:.3f}",
                    color=MUTED,
                    size=10,
                    transform=ax.transAxes,
                    ha="right",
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
    _save(fig, path, HISTORICAL)


def plot(dst: Path, out: dict[str, list[dict]]) -> list[str]:
    """Publish deterministic figures without overwriting prior results."""
    files = [
        "ppl.png",
        "deltas.png",
        "dependence.png",
        "correlations.png",
        "depth.png",
        "stability.png",
    ]
    for name, draw in zip(
        files[:4], (_ppl, _deltas, _dependence, _correlations), strict=True
    ):
        draw(dst / name, out)
    for name in files[4:]:
        _effects(dst / name, out, stability=name == "stability.png")
    return files
