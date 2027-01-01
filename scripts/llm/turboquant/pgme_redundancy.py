# SPDX-License-Identifier: BSD-3-Clause
"""Post-selection probe redundancy and fixed-target split-half diagnostics."""

from __future__ import annotations

import numpy as np
from boks_bootstrap import RESAMPLES, SEED
from boks_design import GROUPS, PAIRS
from scipy.stats import rankdata


def _distribution(values: np.ndarray) -> dict:
    valid = values[np.isfinite(values)]
    quantiles = np.percentile(valid, [0, 25, 50, 75, 100]) if valid.size else [None] * 5
    return dict(
        count=values.size,
        valid=valid.size,
        mean=valid.mean() if valid.size else None,
        sd=valid.std(ddof=1) if valid.size > 1 else None,
        min=quantiles[0],
        q25=quantiles[1],
        median=quantiles[2],
        q75=quantiles[3],
        max=quantiles[4],
    )


def _paired_correlations(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return one row of document correlations followed by paired bootstrap rows."""
    n = x.shape[1]
    draws = np.random.default_rng(SEED).integers(n, size=(RESAMPLES, n))
    draws += n * np.arange(RESAMPLES)[:, None]
    counts = np.bincount(draws.ravel(), minlength=RESAMPLES * n).reshape(-1, n)
    weights = np.vstack([np.ones(n), counts]) / n
    # Remove offsets and use five weighted moments per comparison to avoid a
    # draws x comparisons x documents cube. Keep constant rows exactly zero.
    x = x - x[:, :1]
    y = y - y[:, :1]
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    moments = np.vstack([x, y, x * x, y * y, x * y])
    result = np.full((len(weights), len(x)), np.nan)
    for start in range(0, len(weights), 512):
        batch = slice(start, start + 512)
        a, b, aa, bb, ab = np.split(weights[batch] @ moments.T, 5, axis=1)
        vx, vy = aa - a * a, bb - b * b
        # A resample can also be constant even if the source row varies.
        tol = n * np.finfo(float).eps
        defined = (vx > tol * aa) & (vy > tol * bb)
        denom = np.sqrt(np.maximum(vx * vy, 0.0))
        np.divide(ab - a * b, denom, where=defined, out=result[batch])
    return result.clip(-1, 1)


def _summary(rho: np.ndarray) -> dict:
    """Estimate uncertainty of the mean across fixed comparisons over documents."""
    stats = _distribution(rho[0])
    boot = np.array([])
    if stats["valid"]:
        # Require the same comparisons in every retained replicate.
        means = rho[1:, np.isfinite(rho[0])].mean(axis=1)
        boot = means[np.isfinite(means)]
    lo, hi = np.percentile(boot, [2.5, 97.5]) if boot.size else (None, None)
    return dict(
        **stats,
        valid_draws=boot.size,
        se=boot.std(ddof=1) if boot.size > 1 else None,
        lo=lo,
        hi=hi,
    )


def _redundancy(mid: str, split: str, loss: dict[int, np.ndarray], out: dict) -> None:
    layers = [group[0] for group in GROUPS[mid]]
    order = sorted(range(8), key=lambda p: min(layers[p]))
    meta = dict(model=mid, split=split)
    base, perturbed, rows = [], [], []
    for i, j in PAIRS:
        candidates = layers[i] + layers[j]
        others = [p for p in order if p not in (i, j)]
        for rank, p in enumerate(others, start=1):
            if max(layers[p]) < min(candidates):
                position = "early"
            elif min(layers[p]) > max(candidates):
                position = "late"
            else:
                position = "mixed"
            base.append(loss[1 << i] - loss[1 << j])
            perturbed.append(loss[(1 << i) | (1 << p)] - loss[(1 << j) | (1 << p)])
            rows.append(
                dict(
                    **meta,
                    i=i + 1,
                    j=j + 1,
                    probe=p + 1,
                    probe_depth=min(layers[p]),
                    probe_rank=rank,
                    position=position,
                )
            )
    rho = _paired_correlations(np.stack(base), np.stack(perturbed))
    for row, value in zip(rows, rho[0], strict=True):
        out["redundancy"].append(
            dict(**row, pearson=value if np.isfinite(value) else None)
        )
    for position in ("early", "mixed", "late"):
        mask = [row["position"] == position for row in rows]
        out["redundancy_summary"].append(
            dict(**meta, position=position, **_summary(rho[:, mask]))
        )

    # Each pair has six eligible probes in first-change order. This separate
    # comparison holds the candidate pair fixed even when strict bins are empty.
    by_pair = rho.reshape(len(rho), len(PAIRS), 6)
    first = by_pair[:, :, :2].mean(axis=2)
    last = by_pair[:, :, -2:].mean(axis=2)
    for group, values in (
        ("first_two", first),
        ("last_two", last),
        ("first_minus_last", first - last),
    ):
        out["redundancy_depth"].append(dict(**meta, group=group, **_summary(values)))


def _effects(mid: str, cal: dict[int, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute target-by-document effects once, with identical probes in both halves."""
    order = sorted(range(8), key=lambda p: min(GROUPS[mid][p][0]))
    single = np.stack([cal[1 << i] - cal[0] for i in range(8)])
    marginal, early = [], []
    for i in range(8):
        backgrounds = [single[i]]
        for p in order:
            if p != i:
                backgrounds.append(cal[(1 << i) | (1 << p)] - cal[1 << p])
        marginal.append(np.mean(backgrounds, axis=0))
        early.append(np.mean(backgrounds[:3], axis=0))
    interaction = np.stack(
        [cal[(1 << i) | (1 << j)] - cal[1 << j] - single[i] for i, j in PAIRS]
    )
    return dict(
        single=single,
        marginal=np.stack(marginal),
        interaction=interaction,
        early=np.stack(early),
    )


def _pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlate targets within each permutation, leaving constant vectors undefined."""
    a = a - a[:, :1]
    b = b - b[:, :1]
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide(
        (a * b).sum(axis=1), denom, out=np.full(len(a), np.nan), where=denom > 0
    ).clip(-1, 1)


def analyze(
    mid: str,
    cal: dict[int, np.ndarray],
    test: dict[int, np.ndarray],
    orders: np.ndarray,
    out: dict[str, list[dict]],
) -> None:
    """Append diagnostics only. Neither the scores nor the test panel guide selection."""
    if (
        orders.shape != (100, 64)
        or not np.issubdtype(orders.dtype, np.integer)
        or not (np.sort(orders, axis=1) == np.arange(64)).all()
    ):
        raise ValueError("Expected 100 permutations of the 64 calibration documents")
    for method, effects in _effects(mid, cal).items():
        a = effects[:, orders[:, :32]].mean(axis=2).T
        b = effects[:, orders[:, 32:]].mean(axis=2).T
        meta = dict(model=mid, method=method, targets=len(effects))
        metrics = dict(
            pearson=_pearson(a, b),
            spearman=_pearson(rankdata(a, axis=1), rankdata(b, axis=1)),
        )
        for seed in range(len(orders)):
            scores = {
                k: v[seed] if np.isfinite(v[seed]) else None for k, v in metrics.items()
            }
            out["reproducibility"].append(dict(**meta, seed=seed, **scores))
        for metric, values in metrics.items():
            out["reproducibility_summary"].append(
                dict(**meta, metric=metric, **_distribution(values))
            )
    _redundancy(mid, "calibration", cal, out)
    _redundancy(mid, "test", test, out)
