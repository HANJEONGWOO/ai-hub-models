# SPDX-License-Identifier: BSD-3-Clause
"""Draw the tree, matched-budget comparisons and costs from published GPU tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from dp_placement_figure import INK, MUTE, NAMES
from dp_placement_report import MODELS
from kv_plot_utils import COLORS, rows
from matplotlib.colors import ListedColormap, PowerNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from matplotlib.ticker import MaxNLocator
from projection_figures import GRID, _figure, _style

LABELS = {
    "A": "Attention error",
    "B": "Single-layer NLL",
    "C": "Adjacent",
    "D": "Token-guided tree",
}
TINT = {"A": "#74489c", "B": "#326aa5", "C": "#c36020", "D": "#007769"}
SYMBOL = {"A": "o-", "B": "s--", "C": "^:", "D": "D-"}
MODEL_NAMES = dict(zip(MODELS, NAMES, strict=True))


def _legend(fig: Figure, handles: list) -> None:
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, 0.015),
        frameon=False,
        labelcolor=INK,
    )


def _tree(dest: Path, title: str, edges: list[dict], n: int) -> None:
    """Use clockwise depth order with edge colors based on actual layer distance."""
    scores = np.full((n, n), np.nan)
    tree = []
    for edge in edges:
        i, j = int(edge["i"]), int(edge["j"])
        scores[i, j] = scores[j, i] = float(edge["score"])
        if int(edge["tree"]):
            tree.append((i, j))
    if (
        len(tree) != n - 1
        or np.isfinite(scores).sum() != n * (n - 1)
        or np.nanmin(scores) < 0
    ):
        raise ValueError(f"Invalid sensitivity matrix or tree size for {title}")
    fig = _figure(
        13.3,
        7.8,
        title + "   /   Token-guided layer pairs",
        "Dots mark tree edges in the upper triangle. Node labels are layer indices, ordered clockwise from 0.",
    )
    heat, graph = fig.subplots(1, 2)
    fig.subplots_adjust(top=0.76, bottom=0.13, left=0.069, right=0.97, wspace=0.17)
    _style(heat)
    heat.set_title(
        "Joint token sensitivity", color=INK, fontsize=13, weight="bold", pad=14
    )
    heat.set_facecolor("#e3e9ef")
    im = heat.imshow(
        scores,
        cmap="viridis",
        interpolation="nearest",
        norm=PowerNorm(0.5, vmin=0, vmax=np.nanmax(scores) or 1),
    )
    tick = [*range(0, n, 4), n - 1]
    heat.set(xticks=tick, yticks=tick)
    heat.set_xlabel("Layer j", color=MUTE)
    heat.set_ylabel("Layer i", color=MUTE)
    i, j = np.array(tree).T
    heat.scatter(j, i, s=16, fc="white", ec=INK, lw=0.65)
    colorbar = fig.colorbar(im, ax=heat, fraction=0.044, pad=0.037, format="%.2g")
    colorbar.set_ticks(np.array([0, 0.0625, 0.25, 0.5625, 1]) * im.norm.vmax)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(colors=MUTE, length=0, labelsize=9)
    colorbar.set_label("Sᵢⱼ   ·   square-root color scale", color=MUTE)
    graph.set_title(
        "Maximum spanning tree", color=INK, fontsize=13, weight="bold", pad=14
    )
    graph.axis("off")
    graph.set(xlim=(-1.095, 1.095), ylim=(-1.095, 1.095), aspect="equal")
    angle = 2 * np.pi * np.arange(n) / n
    xy = np.stack([np.sin(angle), np.cos(angle)], axis=1)
    t = np.linspace(0, 1, 32)[:, None]
    for i, j in tree:
        adjacent = j == i + 1
        # Scale the bend with chord length to clear intervening nodes and
        # keep edges leaving a common hub in angular order.
        path = (1 - t) * xy[i] + t * xy[j]
        if not adjacent:
            path *= 1 - 0.8 * np.linalg.norm(xy[i] - xy[j]) * t * (1 - t)
        graph.plot(
            *path.T,
            color=TINT["C" if adjacent else "D"],
            lw=3 if adjacent else 1.4,
            alpha=0.93,
            zorder=1,
        )
    for i, pos in enumerate(xy):
        graph.add_patch(Circle(pos, 0.056, ec=INK, lw=1, fc="white", zorder=2))
        graph.text(
            *pos,
            str(i),
            ha="center",
            va="center",
            fontsize=8.5,
            color=INK,
            weight="bold",
        )
    common = sum(j == i + 1 for i, j in tree)
    fig.legend(
        handles=[
            Line2D([], [], color=TINT["C"], lw=3, label=f"Adjacent  ·  {common}"),
            Line2D(
                [],
                [],
                color=TINT["D"],
                lw=1.5,
                label=f"Nonadjacent  ·  {len(tree) - common}",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.763, 0.033),
        ncol=2,
        labelcolor=INK,
        frameon=False,
    )
    fig.savefig(dest / "tree.png", dpi=150)


def _placement(dest: Path, title: str, data: dict, winners: dict) -> None:
    fig = _figure(
        14.3,
        9.2,
        title + "   /   KV precision by layer",
        "H is the number of High layers. Triangles mark validation CTF selections. White dots show changes from A at the same H.",
    )
    panels = fig.subplots(2, 2)
    fig.subplots_adjust(
        left=0.078, right=0.964, bottom=0.13, top=0.802, wspace=0.17, hspace=0.41
    )
    cmap = ListedColormap([COLORS[level] for level in ("low", "medium", "high")])
    for ax, m in zip(panels.flat, LABELS, strict=True):
        _style(ax)
        mat = np.array([["LMH".index(t) for t in row["mask"]] for row in data[m]])
        k, n = mat.shape
        ax.imshow(
            mat, cmap=cmap, vmin=0, vmax=2, aspect="auto", interpolation="nearest"
        )
        ax.set_yticks(range(k))
        ax.set_xticks([*range(0, n, 4), n - 1])
        ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(k + 1) - 0.5, minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", lw=0.95, color="white")
        ax.set_xlabel("Layer index", color=MUTE)
        h = winners[m]
        ax.set_title(
            f"{m}   {LABELS[m]}", loc="left", color=TINT[m], weight="bold", pad=11
        )
        ax.set_title(
            f"H = {h}     /     Test PPL {float(data[m][h]['test_ppl']):.4f}",
            loc="right",
            color=MUTE,
            size=10,
            pad=11,
        )
        ax.scatter(
            [-0.061],
            [h],
            transform=ax.get_yaxis_transform(),
            marker=">",
            color=TINT[m],
            clip_on=False,
        )
        ax.set_ylabel("High layers (H)", color=MUTE, labelpad=23)
        if m == "A":
            base = mat
        else:
            yl, xl = np.nonzero(mat != base)
            ax.scatter(xl, yl, s=15, ec=INK, fc="white", lw=0.5)
    _legend(
        fig,
        [
            Patch(fc=COLORS[k], label=label)
            for k, label in (
                ("low", "Low · K4/V2"),
                ("medium", "Medium · K4/V4"),
                ("high", "High · PU-K8/V4"),
            )
        ],
    )
    fig.savefig(dest / "placement.png", dpi=150)


def _ppl(folder: Path, curves: dict, selected: dict) -> None:
    fig = _figure(
        13.5,
        1.95 + 2.44 * len(curves),
        "Test perplexity across KV budgets",
        "Lower is better. The table reports each method at its validation-selected H. Positive reductions favor that method over A.",
    )
    panels = fig.subplots(
        len(curves), 2, squeeze=False, gridspec_kw={"width_ratios": [1.8, 1]}
    )
    fig.subplots_adjust(
        left=0.077,
        right=0.966,
        top=1 - 1.53 / fig.get_figheight(),
        bottom=0.99 / fig.get_figheight(),
        wspace=0.10,
        hspace=0.52,
    )
    for (ax, table), (mid, data) in zip(panels, curves.items(), strict=True):
        _style(ax)
        ax.set_title(
            MODEL_NAMES[mid], loc="left", size=12, weight="bold", color=INK, pad=9
        )
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(axis="y", color=GRID)
        hs = np.arange(len(data["A"]))
        ax.set_xticks(hs)
        ax.set_xlim(-0.25, len(hs) - 0.75)
        table.axis("off")
        pos = [0.02, 0.39, 0.66, 0.99]
        for x, col in zip(pos, ("Method", "H", "Test PPL", "Reduction"), strict=True):
            table.text(
                x,
                0.98,
                col,
                transform=table.transAxes,
                ha="left" if x == pos[0] else "right",
                weight="bold",
                size=10,
                color=MUTE,
            )
        a = float(data["A"][selected[mid]["A"]]["test_ppl"])
        for i, m in enumerate(LABELS):
            ppl = [float(r["test_ppl"]) for r in data[m]]
            h = selected[mid][m]
            ax.plot(
                hs,
                ppl,
                SYMBOL[m],
                ms=4.3,
                color=TINT[m],
                lw=2 if m == "D" else 1.65,
                label=f"{m}   {LABELS[m]}",
            )
            y = 0.79 - 0.216 * i
            table.axhline(y + 0.11, color=GRID, lw=0.8)
            cells = (
                m,
                str(h),
                f"{ppl[h]:.4f}",
                "—" if m == "A" else f"{100 * (a - ppl[h]) / a:+.2f}%",
            )
            for x, text in zip(pos, cells, strict=True):
                table.text(
                    x,
                    y,
                    text,
                    transform=table.transAxes,
                    ha="left" if x == pos[0] else "right",
                    va="center",
                    weight="bold" if x == pos[0] else "normal",
                    color=TINT[m] if x == pos[0] else INK,
                    size=11,
                )
    panels[-1, 0].set_xlabel("High layer count (H)", color=MUTE)
    _legend(fig, panels[0, 0].get_lines())
    fig.savefig(folder / "test_ppl.png", dpi=150)


def _spearman(folder: Path, models: list[str], records: list[dict]) -> None:
    coeff = {
        (r["cohort"], r["split"], r["model"], r["method"]): float(r["rho"] or "nan")
        for r in records
    }
    fig = _figure(
        12.6,
        4.2 + 0.84 * len(models),
        "Rank agreement between allocation cost and NLL",
        "Spearman \u03c1 closer to +1 means stronger agreement. Common masks count each distinct placement once per model.",
    )
    panels = fig.subplots(2, 2)
    fig.subplots_adjust(
        left=0.181,
        right=0.963,
        top=1 - 1.60 / fig.get_figheight(),
        bottom=0.72 / fig.get_figheight(),
        wspace=0.086,
        hspace=0.67 if len(models) > 2 else 1.1,
    )
    for i, cohort in enumerate(("union", "own")):
        for j, split in enumerate(("validation", "test")):
            ax = panels[i, j]
            _style(ax)
            values = np.array(
                [[coeff[cohort, split, mid, m] for m in LABELS] for mid in models]
            )
            ax.imshow(
                values,
                cmap="BrBG",
                vmin=-1,
                vmax=1,
                aspect="auto",
                interpolation="nearest",
            )
            ax.set_title(
                split.title()
                + "   /   "
                + ("Common masks" if not i else "Each method's own masks"),
                color=INK,
                weight="bold",
                pad=11,
            )
            ax.set_xticks(
                range(4), ["A  Attention", "B  Single", "C  Adjacent", "D  Tree"]
            )
            ax.set_yticks(
                range(len(models)),
                [MODEL_NAMES[m] for m in models] if not j else [""] * len(models),
            )
            for (row, col), rho in np.ndenumerate(values):
                ax.text(
                    col,
                    row,
                    f"{rho:+.3f}" if np.isfinite(rho) else "n/a",
                    ha="center",
                    va="center",
                    weight="bold",
                    color="white" if abs(rho) > 0.56 else INK,
                    size=10,
                )
    fig.savefig(folder / "spearman.png", dpi=150)


def _calibration(folder: Path, groups: dict, overlap: dict) -> None:
    """Show total seconds separately from planned probes shared by multiple methods."""
    fig = _figure(
        13.8,
        2.65 + 1.82 * len(groups),
        "Calibration time and shared model evaluations",
        "Each plan covers eight documents. C and D include B and the shared pairs. A uses the archived calibration time.",
    )
    panels = fig.subplots(len(groups), 2, squeeze=False)
    fig.subplots_adjust(
        left=0.084,
        right=0.962,
        top=1 - 1.68 / fig.get_figheight(),
        bottom=1.07 / fig.get_figheight(),
        wspace=0.18,
        hspace=0.69,
    )
    longest = max(float(r["seconds"]) for data in groups.values() for r in data)
    max_plans = max(int(r["plans"]) for data in groups.values() for r in data)
    colors = ["#8b79aa", "#5993bc", "#9dccbf", "#df945d", "#007769"]
    for (left, right), (mid, data) in zip(panels, groups.items(), strict=True):
        methods = {r["method"]: r for r in data}
        for ax, limit in ((left, longest), (right, max_plans)):
            _style(ax)
            ax.set_yticks(range(4), list(LABELS))
            ax.set_ylim(3.5, -0.5)
            ax.set_xlim(0, 1.17 * limit)
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.grid(axis="x", color=GRID)
        left.set_title(
            MODEL_NAMES[mid], loc="left", color=INK, size=11, weight="bold", pad=9
        )
        left.set_title("Seconds", loc="right", color=MUTE, size=10, pad=9)
        right.set_title(
            "Calibration plans", loc="left", color=INK, size=11, weight="bold", pad=9
        )
        right.set_title(
            f"Shared edges   ·   {overlap[mid]}",
            loc="right",
            color=MUTE,
            size=10,
            pad=9,
        )
        for i, m in enumerate(LABELS):
            secs = float(methods[m]["seconds"])
            count = int(methods[m]["plans"])
            left.barh(i, secs, 0.66, color=TINT[m])
            # B is included in both pairwise methods. Four probes per edge.
            single = int(methods["B"]["plans"]) if m != "A" else 0
            common = 4 * overlap[mid] if m in "CD" else 0
            extra = count - single - common
            right.barh(i, single, 0.66, color=colors[1])
            right.barh(i, common, 0.66, left=single, color=colors[2])
            right.barh(
                i,
                extra,
                0.66,
                left=single + common,
                color=colors[0 if m == "A" else 3 if m == "C" else 4],
            )
            for ax, x, text in (
                (left, secs, f"{secs:,.1f}"),
                (right, count, str(count)),
            ):
                ax.annotate(
                    text,
                    (x, i),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    size=9,
                    color=INK,
                )
    _legend(
        fig,
        [
            Patch(fc=c, label=t)
            for c, t in zip(
                colors,
                (
                    "A local errors",
                    "B reference + singles",
                    "C/D shared pairs",
                    "C-only pairs",
                    "D-only pairs",
                ),
                strict=True,
            )
        ],
    )
    fig.savefig(folder / "calibration.png", dpi=150)


def _interactions(folder: Path, data: dict) -> None:
    fig = _figure(
        13.7,
        2.25 + 1.87 * len(data),
        "Measured interactions between quantized layers",
        "Each dot is one joint perturbation (HH, HL, LH or LL). Adjacent edges shared with the tree count once. Scales vary by model.",
    )
    panels = fig.subplots(
        len(data), 2, squeeze=False, gridspec_kw={"width_ratios": [1.6, 1]}
    )
    fig.subplots_adjust(
        left=0.152,
        right=0.968,
        top=1 - 1.52 / fig.get_figheight(),
        bottom=0.72 / fig.get_figheight(),
        wspace=0.12,
        hspace=0.65,
    )
    for (ax, table), (mid, items) in zip(panels, data.items(), strict=True):
        _style(ax)
        table.axis("off")
        ax.set_title(
            MODEL_NAMES[mid], loc="left", color=INK, size=11, weight="bold", pad=9
        )
        ax.set_yticks([0, 1], ["All adjacent", "Tree · nonadjacent"])
        ax.set_ylim(1.5, -0.5)
        ax.grid(axis="x", color=GRID)
        ax.axvline(0, color=MUTE, lw=0.92)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        scale = max(abs(float(r["interaction"])) for r in items) or 1
        ax.set_xlim(-scale * 1.035, scale * 1.035)
        pos = (0.15, 0.32, 0.49, 0.73, 1.0)
        for x, title in zip(
            pos, ("Neg.", "Zero", "Pos.", "Mean |I|", "P95 |I|"), strict=True
        ):
            table.text(x, 1.06, title, ha="right", size=10, color=MUTE, weight="bold")
        for i in (0, 1):
            vals = np.sort(
                [float(r["interaction"]) for r in items if int(r["adjacent"]) == 1 - i]
            )
            # Deterministic vertical offsets keep coincident observations visible.
            y = i + 0.55 * ((np.arange(len(vals)) * 0.618034) % 1 - 0.5)
            ax.scatter(
                vals,
                y,
                s=15,
                c=np.where(vals < 0, TINT["B"], np.where(vals > 0, TINT["C"], MUTE)),
                alpha=0.75,
                edgecolors="none",
            )
            absolute = np.abs(vals)
            summary = [
                (vals < 0).sum(),
                (vals == 0).sum(),
                (vals > 0).sum(),
                f"{absolute.mean():.3g}" if vals.size else "—",
                f"{np.percentile(absolute, 95):.3g}" if vals.size else "—",
            ]
            for x, value in zip(pos, summary, strict=True):
                table.text(
                    x,
                    0.75 - i * 0.5,
                    str(value),
                    ha="right",
                    va="center",
                    size=10,
                    color=INK,
                )
    panels[-1, 0].set_xlabel("Interaction cost I (nats per token)", color=MUTE)
    fig.savefig(folder / "interactions.png", dpi=150)


def plot(folder: Path) -> None:
    records = rows(folder / "budgets.csv")
    models = [mid for mid in MODELS if any(r["model"] == mid for r in records)]
    if not models:
        raise ValueError("Missing model data")

    def grouped(table: list[dict]) -> dict:
        return {mid: [r for r in table if r["model"] == mid] for mid in models}

    winners = grouped(rows(folder / "search.csv"))
    edges = grouped(rows(folder / "edges.csv"))
    selected = {}
    curves = {}
    overlap = {}
    for mid, items in grouped(records).items():
        dest = folder / mid
        dest.mkdir(exist_ok=True)
        selected[mid] = {r["method"]: int(r["ctf_h"]) for r in winners[mid]}
        n = len(items[0]["mask"])
        data = {
            m: sorted((r for r in items if r["method"] == m), key=lambda r: int(r["h"]))
            for m in LABELS
        }
        if any(
            [int(r["h"]) for r in data[m]] != list(range(n // 3 + 1)) for m in LABELS
        ):
            raise ValueError(f"Incomplete budget grid for {mid}")
        curves[mid] = data
        overlap[mid] = sum(int(r["tree"]) * int(r["adjacent"]) for r in edges[mid])
        _tree(dest, MODEL_NAMES[mid], edges[mid], n)
        _placement(dest, MODEL_NAMES[mid], data, selected[mid])
    _ppl(folder, curves, selected)
    _calibration(folder, grouped(rows(folder / "calibration.csv")), overlap)
    _interactions(folder, grouped(rows(folder / "interactions.csv")))
    _spearman(folder, models, rows(folder / "spearman.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
