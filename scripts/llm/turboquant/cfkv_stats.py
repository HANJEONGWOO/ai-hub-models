# SPDX-License-Identifier: BSD-3-Clause
"""Paired document and token diagnostics for four fixed-history KV replays."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import rankdata

PATHS = ("L00", "L01", "L10", "L11")
HEAD_FEATURES = (
    "score_error",
    "abs_score_error",
    "attention_mass",
    "mass_delta",
    "sensitivity",
)
ROBUST = {"R0": 0.0, "R05": 0.5, "R1": 1.0}
DRAWS = 20_000
SEED = 42


def derive(loss: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Positive gains mean a smaller next-token NLL after protection."""
    a, b, c, d = (np.asarray(loss[k], dtype=np.float64) for k in PATHS)
    if (
        a.ndim != 2
        or not a.size
        or any(x.shape != a.shape or not np.isfinite(x).all() for x in (a, b, c, d))
    ):
        raise ValueError("Expected finite, aligned document by token losses")
    g0, g1 = a - b, c - d
    direct = (g0 + g1) / 2
    return dict(
        G0=g0,
        G1=g1,
        H0=a - c,
        H1=b - d,
        R0=direct,
        R05=direct - np.abs(g0 - g1) / 4,
        R1=np.minimum(g0, g1),
    )


def _corr(x: np.ndarray, y: np.ndarray) -> float | None:
    """Leave undefined correlations blank, including all-tied feature columns."""
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])


def _correlations(data: dict, score: np.ndarray) -> list[dict]:
    """Use only the named pre-target features. Tied ranks get the mean rank."""
    ranked = rankdata(score)
    rows = []

    def add(name: str, values: np.ndarray, head: int | None = None) -> None:
        x = np.asarray(values, dtype=np.float64)
        if x.shape != score.shape or not np.isfinite(x).all():
            raise ValueError(f"Invalid or misaligned feature {name}")
        rows.append(
            dict(
                feature=name,
                head=head,
                targets=x.size,
                pearson=_corr(x, score),
                spearman=_corr(rankdata(x), ranked),
            )
        )

    for name in ("position", "head_variance"):
        add(name, data[name])
    heads = data["score_error"].shape[-1]
    for key in HEAD_FEATURES:
        raw = data[key]
        if not heads or raw.shape != (*score.shape, heads):
            raise ValueError(f"Invalid head dimensions for {key}")
        for h in range(heads):
            add(key, raw[..., h], h)
        for stat in ("mean", "std", "max"):
            name = f"{key}_{stat}"
            add(name, data[name])
    return rows


def _ppl_gain(gain: float) -> float:
    return -100 * math.expm1(-gain)


def analyze(
    model: str,
    split: str,
    files: list[str],
    data: dict[str, np.ndarray],
    out: dict[str, list],
) -> None:
    """Report each split independently. A bootstrap unit contains all paths of a document."""
    gains = derive(data)
    x, y = gains["G0"], gains["G1"]
    if len(files) != len(x) or len(set(files)) != len(files):
        raise ValueError("Expected one unique window name per document")
    for k, v in gains.items():
        if k in data and not np.array_equal(data[k], v):
            raise ValueError(f"Stored {k} disagrees with path losses")

    def emit(table: str, **fields: object) -> None:
        out.setdefault(table, []).append(dict(model=model, split=split, **fields))

    # Symmetric decomposition avoids attributing the entire interaction to one
    # of the two effects. Either ordering sums to the same L00 - L11.
    effects = dict(
        G0=x,
        G1=y,
        H0=gains["H0"],
        H1=gains["H1"],
        direct=gains["R0"],
        history=(gains["H0"] + gains["H1"]) / 2,
        total=data["L00"].astype(np.float64) - data["L11"],
        interaction=y - x,
    )
    signs = dict(
        both_positive=(x > 0) & (y > 0),
        both_negative=(x < 0) & (y < 0),
        reversal=((x < 0) & (y > 0)) | ((x > 0) & (y < 0)),
        tied=(x == 0) | (y == 0),
    )
    for i, file in enumerate([*files, None]):
        section = slice(None) if file is None else slice(i, i + 1)
        n = x[section].size
        row = dict(targets=n)
        for path in PATHS:
            total = float(data[path][section].sum(dtype=np.float64))
            row[path + "_sum"] = total
            row[path + "_nll"] = total / n
            row[path + "_ppl"] = math.exp(total / n)
        row.update({k: float(v[section].mean()) for k, v in effects.items()})
        for k, match in signs.items():
            row[k] = int(match[section].sum())
            row[k + "_pct"] = 100 * row[k] / n
        u = float(np.maximum(0, gains["R1"][section]).mean())
        row.update(
            gain_pearson=_corr(x[section], y[section]),
            U=u,
            potential_pct=_ppl_gain(u),
            oracle1_reduction_pct=_ppl_gain(row["total"]),
        )
        if file is None:
            emit("summary", **row)
        else:
            emit("documents", file=file, **row)

    # Equal-length windows make averaging the sampled per-document means
    # equivalent to pooling all scored tokens in a paired sample.
    draws = np.random.default_rng(SEED).integers(len(files), size=(DRAWS, len(files)))

    def interval(name: str, values: np.ndarray, *, ppl: bool = False) -> None:
        means = values.mean(axis=1)
        lo, hi = np.percentile(means[draws].mean(1), [2.5, 97.5])
        estimate = float(means.mean())
        emit(
            "paired",
            metric=name,
            estimate=_ppl_gain(estimate) if ppl else estimate,
            lower95=_ppl_gain(lo) if ppl else lo,
            upper95=_ppl_gain(hi) if ppl else hi,
        )

    for name, effect in effects.items():
        interval(name, effect)
    interval("oracle1_reduction_pct", effects["total"], ppl=True)
    for name, mask in signs.items():
        interval(name + "_pct", 100.0 * mask)
    for key, weight in ROBUST.items():
        score = gains[key]
        positive = np.maximum(0, score)
        u = float(positive.mean())
        emit(
            "potential",
            **{"lambda": weight},
            mean_R=float(score.mean()),
            positive_pct=100 * (score > 0).mean(),
            U=u,
            potential_pct=_ppl_gain(u),
        )
        suffix = f"_lambda{weight:g}"
        interval("U" + suffix, positive)
        interval("potential_pct" + suffix, positive, ppl=True)
    for entry in _correlations(data, gains["R1"]):
        emit("correlations", **entry)
