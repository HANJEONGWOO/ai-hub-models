# SPDX-License-Identifier: BSD-3-Clause
"""Qwen3-4B probe diagnostics on the full calibration split after decisions freeze."""

from __future__ import annotations

from itertools import combinations, combinations_with_replacement
from pathlib import Path

import numpy as np
from boks_figures import GRID, INK, MUTED, _page, _save
from dckv_figures import BLUE, GOLD, GREEN, _style
from matplotlib.colors import LinearSegmentedColormap
from pgme2a_design import CANDIDATES, EDITS, LAYERS, PAIRS, PROBES
from pgme2a_search import ALTERNATIVES, decide
from pgme_redundancy import _paired_correlations, _summary
from scipy.stats import rankdata

ORDER = tuple(sorted(PROBES, key=lambda p: min(LAYERS[p])))
BACKGROUNDS = ("DP", *ORDER)
CONTRASTS = tuple(combinations(CANDIDATES, 2))


def _stats(name: str, x: np.ndarray) -> dict:
    """One observation per document, preserving paired covariance in x."""
    sd = x.std(ddof=1)
    return {name: x.mean(), name + "_sd": sd, name + "_se": sd / np.sqrt(len(x))}


def _effects(
    cal: dict[str, np.ndarray], out: dict
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Compute all scores using only singles and candidate-by-background cells."""
    effects = {}
    means = {}
    for p in BACKGROUNDS:
        prefix = "" if p == "DP" else p + "+"
        keys = (p, *(prefix + i for i in CANDIDATES))
        panel = np.asarray([cal[key] for key in keys], float)
        if panel.shape != (4, 64) or not np.isfinite(panel).all():
            raise ValueError(f"Invalid 64-document calibration panel for {p}")
        means.update(zip(keys, panel.mean(axis=1, keepdims=True), strict=True))
        effects[p] = panel[1:] - panel[0]
    choices = {}
    methods = {"single": (), **{p: (p,) for p in ORDER}, **PAIRS}
    for name, probes in methods.items():
        scores = np.mean([effects[p] for p in ("DP", *probes)], axis=0)
        # Preserve the search policy's floating-point order, including ties.
        decision = decide(means, name)
        if not np.allclose(scores.mean(axis=1), decision.scores[0], rtol=0, atol=1e-12):
            raise AssertionError("Inconsistent document pairing")
        choices[name] = ALTERNATIVES[decision.choice[0]]
        for k, candidate in enumerate(CANDIDATES):
            base = effects["DP"][k]
            conditional = (
                np.mean([effects[p][k] for p in probes], axis=0) if probes else base
            )
            out["probe_effects"].append(
                dict(
                    method=name,
                    probes="+".join(probes),
                    candidate=candidate,
                    **_stats("base", base),
                    **_stats("conditional", conditional),
                    **_stats("score", scores[k]),
                    **_stats("score_minus_base", scores[k] - base),
                    chosen=candidate in choices[name].split("+"),
                    final=choices[name],
                )
            )
    return effects, choices


def _redundancy(effects: dict, out: dict) -> dict:
    """Average correlations over three fixed contrasts, pairing bootstrap indices."""
    d = {
        p: np.stack([x[i] - x[j] for i, j in combinations(range(3), 2)])
        for p, x in effects.items()
    }
    pairs = list(combinations_with_replacement(BACKGROUNDS, 2))
    rho = _paired_correlations(
        np.vstack([d[p] for p, _ in pairs]), np.vstack([d[q] for _, q in pairs])
    ).reshape(-1, len(pairs), len(CONTRASTS))
    base_rho = {}
    for col, (p, q) in enumerate(pairs):
        for k, (a, b) in enumerate(CONTRASTS):
            limits = LAYERS[a] + LAYERS[b]
            if q == "DP":
                position = "base"
            elif max(LAYERS[q]) < min(limits):
                position = "before"
            elif min(LAYERS[q]) > max(limits):
                position = "after"
            else:
                position = "mixed"
            out["probe_correlations"].append(
                dict(
                    left=p,
                    right=q,
                    contrast=a + "-" + b,
                    right_position=position,
                    **_summary(rho[:, col, k : k + 1]),
                )
            )
        overall = _summary(rho[:, col])
        if p == "DP":
            base_rho[q] = overall
        out["probe_correlations"].append(
            dict(left=p, right=q, contrast="mean", right_position="", **overall)
        )
    return base_rho


def _relationships(split: str, records: list[dict], out: dict) -> None:
    """Descriptive only. The five fixed probes cannot support causal inference."""
    for scope, rows in [
        ("all", records),
        ("HLL_to_MMM", [r for r in records if r["probe"] != "G8"]),
    ]:
        for x in ("first", "last", "span", "delta", "delta_sd", "rho"):
            for y in ("delta", "rho", "gain_vs_single"):
                if x == y or (x == "rho" and y == "delta"):
                    continue
                xy = np.array([[r[x], r[y]] for r in rows], dtype=float).T
                xy = xy[:, np.isfinite(xy).all(axis=0)]
                pearson = spearman = None
                if xy.shape[1] > 1 and (np.ptp(xy, axis=1) > 0).all():
                    pearson = np.corrcoef(xy)[0, 1]
                    spearman = np.corrcoef(rankdata(xy, axis=1))[0, 1]
                out["probe_relationships"].append(
                    dict(
                        split=split,
                        scope=scope,
                        x=x,
                        y=y,
                        count=xy.shape[1],
                        pearson=pearson,
                        spearman=spearman,
                    )
                )


def analyze(
    cal: dict[str, np.ndarray], tests: dict[str, dict[str, np.ndarray]], out: dict
) -> None:
    """Use calibration to decide. Test supplies only post-selection diagnostics."""
    effects, choices = _effects(cal, out)
    rho = _redundancy(effects, out)
    for split, losses in tests.items():
        test = {i: np.asarray(losses[i], float) for i in {"DP", *choices.values()}}
        if any(x.shape != (32,) or not np.isfinite(x).all() for x in test.values()):
            raise ValueError(f"Invalid test panel for {split}")
        records = []
        for p in ORDER:
            layers = LAYERS[p]
            loss = test[choices[p]]
            records.append(
                dict(
                    split=split,
                    probe=p,
                    layers=" ".join(map(str, layers)),
                    change="_to_".join(EDITS[p][1:]),
                    first=min(layers),
                    last=max(layers),
                    span=max(layers) - min(layers) + 1,
                    **_stats("delta", cal[p] - cal["DP"]),
                    rho=rho[p]["mean"],
                    rho_se=rho[p]["se"],
                    final=choices[p],
                    test_nll=loss.mean(),
                    test_ppl=np.exp(loss.mean()),
                    gain_vs_dp=(test["DP"] - loss).mean(),
                    gain_vs_single=(test[choices["single"]] - loss).mean(),
                )
            )
        out["probe_strength"].extend(records)
        _relationships(split, records, out)
        # B and the base cancel in the within-document paired score contrast.
        ab, bc = choices["A+B"], choices["late"]
        for k, candidate in enumerate(CANDIDATES):
            out["probe_control"].append(
                dict(
                    split=split,
                    candidate=candidate,
                    **_stats("ab_minus_bc", (effects["A"][k] - effects["C"][k]) / 3),
                    ab_final=ab,
                    bc_final=bc,
                    **_stats("test_ab_minus_bc", test[ab] - test[bc]),
                )
            )


def _heatmap(path: Path, rows: list[dict]) -> None:
    fig = _page(
        (12.0, 10.2),
        "How much information do probe backgrounds share?",
        "Qwen3-4B  /  Pearson correlation of document-level candidate NLL differences across 64 calibration documents.",
    )
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(
        left=0.06, right=0.98, top=0.834, bottom=0.075, hspace=0.40, wspace=0.10
    )
    cmap = LinearSegmentedColormap.from_list("paired", [GOLD, "#f6f8fc", BLUE])
    labels = ["Base", *ORDER]
    for ax, key in zip(
        axes.flat, ["mean", *(a + "-" + b for a, b in CONTRASTS)], strict=True
    ):
        matrix = np.full((len(labels), len(labels)), np.nan)
        for r in rows:
            if r["contrast"] == key:
                i = BACKGROUNDS.index(r["left"])
                j = BACKGROUNDS.index(r["right"])
                matrix[i, j] = matrix[j, i] = r["mean"]
        ax.imshow(matrix, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.xaxis.tick_top()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=MUTED, pad=6)
        name = (
            "Mean of three correlations" if key == "mean" else key.replace("-", " - ")
        )
        ax.set_title(name, loc="left", color=INK, weight="bold", pad=12)
        for (i, j), x in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{x:.2f}" if np.isfinite(x) else "-",
                ha="center",
                va="center",
                color="white" if abs(x) > 0.62 else INK,
            )
    _save(
        fig,
        path,
        "Probe order follows the first changed layer. Orange is negative, white is zero and blue is positive. Dashes mark undefined values.",
    )


def _strength(path: Path, rows: list[dict]) -> None:
    fig = _page(
        (14.6, 6.1),
        "Probe strength and test performance at 64 calibration documents",
        "Qwen3-4B  /  Each row uses one probe. The final candidate pair excludes the probe. Positive test gain means lower NLL than DP.",
    )
    splits = [s for s in ("old", "new") if any(r["split"] == s for r in rows)]
    axes = fig.subplots(1, 3 + len(splits), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.968, top=0.735, bottom=0.202, wspace=0.26)
    for ax in axes:
        _style(ax, "x")
        ax.axhspan(-0.5, 0.5, color="#fff4e8", zorder=-2)
        ax.set_ylim(len(ORDER) - 0.5, -0.5)
        ax.axvline(0, color=GRID, lw=1.2, zorder=0)
    axes[0].set_yticks(range(len(ORDER)), ORDER, weight="bold", color=INK, fontsize=11)
    axes[0].set_xlim(-2, 37)
    axes[0].set_xticks([0, 10, 20, 30, 35])
    axes[2].set_xlim(-1.07, 1.07)
    axes[2].set_xticks([-1, -0.5, 0, 0.5, 1])
    for i, p in enumerate(ORDER):
        layers = LAYERS[p]
        axes[0].plot(layers, [i] * 3, color=MUTED, marker="o", markersize=5, lw=1)
        axes[0].plot(min(layers), i, color=INK, marker="D", markersize=6)
    for r in rows:
        i = ORDER.index(r["probe"])
        if r["split"] == splits[0]:
            axes[1].errorbar(
                1000 * r["delta"],
                i,
                xerr=1000 * r["delta_se"],
                color=GOLD,
                fmt="o",
                capsize=4,
            )
            if r["rho"] is not None:
                axes[2].errorbar(
                    r["rho"], i, xerr=r["rho_se"], color=BLUE, fmt="o", capsize=4
                )
        ax = axes[3 + splits.index(r["split"])]
        x = 1000 * r["gain_vs_dp"]
        ax.plot([0, x], [i, i], color=GREEN, lw=1.7, marker="o", markevery=[1])
        ax.annotate(
            r["final"],
            (x, i),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=INK,
            fontsize=9,
        )
    low, high = (
        min(ax.get_xlim()[0] for ax in axes[3:]),
        max(ax.get_xlim()[1] for ax in axes[3:]),
    )
    margin = (high - low) * 0.20
    for ax in axes[3:]:
        ax.set_xlim(low - margin, high + margin)
    axes[1].margins(x=0.12)
    titles = [
        "Changed layers",
        "Probe alone",
        "Base correlation",
        *(f"{s.title()} test gain" for s in splits),
    ]
    units = ["Layer index", "ΔNLL (millinats)", "Mean Pearson r"] + [
        "NLL saved (millinats)"
    ] * len(splits)
    for ax, title, label in zip(axes, titles, units, strict=True):
        ax.set_title(title, weight="bold", color=INK, pad=16)
        ax.set_xlabel(label, color=MUTED, labelpad=8)
    _save(
        fig,
        path,
        "Diamonds mark the first change. G8 changes MMM to HLL. All other probes change HLL to MMM. Error bars show ±1 document-based SE.",
    )


def plot(dst: Path, out: dict) -> list[str]:
    names = ["probe_heatmap.png", "probe_strength.png"]
    _heatmap(dst / names[0], out["probe_correlations"])
    _strength(dst / names[1], out["probe_strength"])
    return names
