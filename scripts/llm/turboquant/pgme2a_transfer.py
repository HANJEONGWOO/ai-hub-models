# SPDX-License-Identifier: BSD-3-Clause
"""Evaluate PGME's ranking of two candidates on a third, hidden background."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
from kvcal_metrics import interval
from kvcal_policy import BOOT_SEED, RESAMPLES
from pgme2a_design import CANDIDATES, PAIRS, PROBES, TARGETS

CASES = tuple(
    (i, j, k)
    for i, j in combinations(CANDIDATES, 2)
    for k in CANDIDATES
    if k not in (i, j)
)


def _predict(train: dict[str, np.ndarray], i: str, j: str) -> dict[str, np.ndarray]:
    """Build differences for this contest using only i, j and the five probes.

    Entries are fold means. Negative D favors i. The shared background in a
    difference of marginal effects cancels, including for singleton probes.
    """
    base = (train[i] - train[j])[:, None]
    effects = np.column_stack([train[p] - train["DP"] for p in PROBES])
    conditional = {p: (train[f"{p}+{i}"] - train[f"{p}+{j}"])[:, None] for p in PROBES}
    harmful = np.argsort(-effects, axis=1, kind="stable")[:, :2]
    worst = np.take_along_axis(
        np.column_stack(list(conditional.values())), harmful, axis=1
    )
    pairs = {
        name: (base + conditional[p] + conditional[q]) / 3
        for name, (p, q) in PAIRS.items()
    }
    return {
        "single": base,
        **{p: (base + d) / 2 for p, d in conditional.items()},
        **pairs,
        "harmful": (base + worst.sum(axis=1, keepdims=True)) / 3,
        # Keep the options separate until after scoring the prediction error.
        "random": np.column_stack(list(pairs.values())),
    }


def _truth(panel: dict[str, np.ndarray]) -> np.ndarray:
    """Document contrasts for all three choices of hidden partner k."""

    def loss(x: str, k: str) -> np.ndarray:
        return panel["+".join(sorted((x, k)))]

    return np.column_stack([loss(i, k) - loss(j, k) for i, j, k in CASES])


def _metrics(
    pred: np.ndarray, truth: np.ndarray, axis: tuple[int, ...] | None = None
) -> dict[str, np.ndarray]:
    """Pool by fold, contest and/or option after resolving ties by group ID."""
    # The lower-numbered i wins a prediction tie. A true tie has zero loss.
    wrong = ((pred <= 0) != (truth <= 0)) & (truth != 0)
    return dict(
        accuracy=(~wrong).mean(axis=axis),
        rmse=np.sqrt(np.mean((pred - truth) ** 2, axis=axis)),
        regret=np.mean(np.abs(truth) * wrong, axis=axis),
    )


def _report(
    out: dict, split: str, estimates: dict[str, np.ndarray], actual: np.ndarray
) -> None:
    """Use the same documents for every method and all three dependent cases."""
    held = split != "cv"
    target = actual[:, :, None]
    if held:
        draws = np.random.default_rng(BOOT_SEED).integers(
            len(actual), size=(RESAMPLES, len(actual))
        )
        bootstrap = actual[draws].mean(axis=1)[..., None]
        target = target.mean(axis=0, keepdims=True)
    scores = {}
    samples = {}
    for name, values in estimates.items():
        pred = values[-1:] if held else values[:-1]
        meta = dict(split=split, method=name, folds=len(pred), options=pred.shape[2])
        scores[name] = _metrics(pred, target)
        if held:
            samples[name] = _metrics(pred, bootstrap, axis=(1, 2))
        summary = dict(**meta, cases=len(CASES))
        for key, value in scores[name].items():
            summary[key] = value
            if held:
                summary.update(interval(key, samples[name][key]))
            else:
                summary[key + "_lo"] = summary[key + "_hi"] = None
        out["transfer"].append(summary)
        stats = _metrics(pred, target, axis=(0, 2))
        for n, (i, j, k) in enumerate(CASES):
            out["transfer_cases"].append(
                dict(
                    **meta,
                    i=i,
                    j=j,
                    hidden=k,
                    predicted_d_mean=pred[:, n].mean(),
                    actual_d_mean=target[:, n].mean(),
                    choose_i_rate=(pred[:, n] <= 0).mean(),
                    **{key: x[n] for key, x in stats.items()},
                )
            )

    if held:
        for name in ("A+B", "early"):
            for ref in ("late", "original", "single", "harmful", "random"):
                row = dict(split=split, method=name, reference=ref)
                for key, value in scores[name].items():
                    field = key + "_delta"
                    row[field] = value - scores[ref][key]
                    row.update(interval(field, samples[name][key] - samples[ref][key]))
                out["transfer_paired"].append(row)


def analyze(
    cal: dict[str, np.ndarray],
    tests: dict[str, dict[str, np.ndarray]],
    orders: np.ndarray,
    out: dict,
) -> None:
    """Evaluate 100 fixed 32→32 splits and 64→32 old/new Test separately."""
    if (
        orders.shape != (100, 64)
        or not np.issubdtype(orders.dtype, np.integer)
        or np.any(np.sort(orders, axis=1) != np.arange(64))
    ):
        raise ValueError("Expected 100 permutations of 64 calibration documents")
    if not tests or tests.keys() - {"old", "new"}:
        raise ValueError("Invalid transfer test split")
    visible = (
        "DP",
        *CANDIDATES,
        *PROBES,
        *(f"{p}+{c}" for p in PROBES for c in CANDIDATES),
    )
    for panel, n, keys in [
        (cal, 64, (*visible, *TARGETS)),
        *((test, 32, TARGETS) for test in tests.values()),
    ]:
        if any(
            panel[key].shape != (n,) or not np.isfinite(panel[key]).all()
            for key in keys
        ):
            raise ValueError("Missing or non-finite document losses")

    train = {
        key: np.r_[cal[key][orders[:, :32]].mean(axis=1), cal[key].mean()]
        for key in visible
    }
    by_case = [_predict(train, i, j) for i, j, _ in CASES]
    estimates = {
        key: np.stack([case[key] for case in by_case], axis=1) for key in by_case[0]
    }
    cv = _truth(cal)[orders[:, 32:]].mean(axis=1)
    _report(out, "cv", estimates, cv)
    for split in ("old", "new"):
        if split in tests:
            _report(out, split, estimates, _truth(tests[split]))


def plot(dst: Path, out: dict) -> list[str]:
    """Show the three metrics for all predictors without merging test sets."""
    from boks_figures import INK, _page, _save
    from dckv_figures import BLUE, GOLD
    from pgme_figures import _index, _table

    controls = {"A+B": BLUE, "late": GOLD}
    names = {
        "single": "Single",
        **{p: p for p in ("G8", "A", "G7", "B", "C")},
        "original": "Original · G8 + G7",
        "early": "Early · A + G7",
        "A+B": "A + B",
        "late": "Late · B + C",
        **{
            k: " + ".join(pair)
            for k, pair in PAIRS.items()
            if k not in ("original", "early", "A+B", "late")
        },
        "harmful": "Harmful",
        "random": "Random",
    }
    rows = out["transfer"]
    present = {r["split"] for r in rows}
    splits = {
        k: title
        for k, title in (("cv", "CV"), ("old", "Old"), ("new", "New"))
        if k in present
    }
    data = _index(rows, ("split", "method"), {(s, m) for s in splits for m in names})
    fig = _page(
        (13.2, 9.6),
        "Qwen3-4B   /   Ranking candidates on a hidden background",
        "Darker cells indicate better scores within each column. The highlighted rows keep B fixed and exchange A with C.",
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.18, right=0.963, bottom=0.081, top=0.806, wspace=0.15)
    fields = (
        ("accuracy", "Accuracy (%) ↑", 100, ".1f"),
        ("rmse", "RMSE ↓", 1000, ".3f"),
        ("regret", "Regret ↓", 1000, ".3f"),
    )
    for col, (ax, (key, label, scale, fmt)) in enumerate(
        zip(axes, fields, strict=True)
    ):
        values = scale * np.array([[data[s, m][key] for s in splits] for m in names])
        oriented = values if col == 0 else -values
        width = np.ptp(oriented, axis=0)
        shading = (oriented - oriented.min(axis=0)) / np.where(width > 0, width, 1)
        _table(
            ax,
            values,
            shading,
            list(names.values()) if not col else [""] * len(names),
            tuple(range(len(splits))),
            fmt,
        )
        ax.set_xticklabels(list(splits.values()))
        ax.set_title(label, weight="bold", color=INK, pad=12)
        for method, color in controls.items():
            row = list(names).index(method)
            ax.get_yticklabels()[row].set(color=color, weight="bold")
            for j in range(len(splits)):
                ax.texts[row * len(splits) + j].set(color=color, weight="bold")
        for y in (0.5, 5.5, 9.5, 15.5):
            ax.axhline(y, color="white", lw=4)
    _save(
        fig,
        dst / "transfer.png",
        "CV uses 100 document splits. Each Test scores three comparisons. RMSE and regret use 10⁻³ nats per token.",
    )
    return ["transfer.png"]
