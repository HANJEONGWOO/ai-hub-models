# SPDX-License-Identifier: BSD-3-Clause
"""Calibration-only placement scores and depth-kernel knowledge-gradient replay."""

from __future__ import annotations

from functools import cache

import numpy as np
from boks_design import GROUPS
from dc_kv_covariance import _depth_neighbors
from scipy.special import ndtr

CODES = tuple(c for c in range(256) if c.bit_count() <= 2)
BUDGETS = (2, 4, 8, 16, 32, 64)
SINGLES = tuple(1 << i for i in range(8))


def _check(mid: str, codes: list[int], losses: np.ndarray) -> None:
    if (
        mid not in GROUPS
        or tuple(codes) != CODES
        or losses.ndim != 2
        or len(losses) != len(CODES)
        or losses.shape[1] not in BUDGETS
    ):
        raise ValueError(
            "Expected the 37 ordered BOKS codes and 2 to 64 calibration documents"
        )


def _order(mid: str) -> list[int]:
    return sorted(range(8), key=lambda i: min(GROUPS[mid][i][0]))


@cache
def _design(mid: str, pair: bool) -> tuple[np.ndarray, ...]:
    """For each oriented exchange S on B, predict the unobserved B|S.

    Every training example for that exchange uses a different singleton q.
    The only endpoints are q and q|S. In particular, B|S is never included.
    """
    order = _order(mid)
    records = []
    for s in SINGLES:
        backgrounds = [q for q in SINGLES if q != s]
        for b in backgrounds if pair else [0]:
            train = [q for q in backgrounds if q != b]
            p = _depth_neighbors([b, *train], order)
            # First row predicts the outer target. Within the training rows
            # we estimate residuals using only OTHER training backgrounds.
            np.fill_diagonal(p, -1)
            nearest = p[:, 1:] == p[:, 1:].max(axis=1, keepdims=True)
            weights = nearest / nearest.sum(axis=1, keepdims=True)
            records.append(
                (
                    CODES.index(s),
                    CODES.index(b),
                    CODES.index(s | b),
                    [CODES.index(q) for q in train],
                    [CODES.index(q | s) for q in train],
                    weights,
                )
            )
    return tuple(np.asarray(arr) for arr in zip(*records, strict=True))


def _crossfit(mid: str, delta: np.ndarray, pair: bool) -> tuple[np.ndarray, ...]:
    """Return target indices, depth predictions and residuals by document.

    Keep the held-out column entirely outside all training reductions.
    Only known controls from that column are used to query the fitted model.
    """
    s, b, target, q, endpoint, weights = _design(mid, pair)
    n = delta.shape[1]
    # Each row omits its own document. Shape after indexing is
    # (oriented target, held-out document, training background, training document).
    other = np.array([np.delete(np.arange(n), d) for d in range(n)])
    x = delta[q][:, :, other].swapaxes(1, 2)
    y = delta[endpoint][:, :, other].swapaxes(1, 2) - x
    averages = y.mean(axis=-1)
    depth = np.einsum("ik,idk->id", weights[:, 0], averages)
    fitted = np.einsum("ijk,idk->idj", weights[:, 1:], averages)
    residual = (y - fitted[..., None]).reshape(len(s), n, -1)
    features = [x.reshape(residual.shape)]
    queries = [delta[b]]
    if pair:
        # For a singleton target S, delta[S] itself is unobserved.
        z = np.broadcast_to(delta[s][:, other][:, :, None, :], x.shape)
        features.append(z.reshape(residual.shape))
        queries.append(delta[s])
    design = np.stack(features, axis=-1)
    query = np.stack(queries, axis=-1)
    center = design.mean(axis=2, keepdims=True)
    varying = np.ptp(design, axis=2, keepdims=True) > 0
    design = np.where(varying, design - center, 0.0)
    mean = residual.mean(axis=2)
    beta = np.linalg.pinv(design, rcond=1e-10) @ (residual - mean[..., None])[..., None]
    adjustment = mean + ((query - center[:, :, 0]) * beta[..., 0]).sum(axis=-1)
    return target, delta[b] + depth, adjustment


def predict(mid: str, codes: list[int], losses: np.ndarray) -> dict[str, np.ndarray]:
    """Compute lower-is-better scores relative to DP, given only N visible columns."""
    _check(mid, codes, losses)
    if not np.isfinite(losses).all():
        raise ValueError("Nonfinite calibration loss")
    delta = np.asarray(losses, dtype=np.float64) - losses[0]
    mean = delta.mean(axis=1)
    se = delta.std(axis=1, ddof=1) / np.sqrt(delta.shape[1])
    depth = np.zeros_like(mean)
    adjustment = np.zeros_like(mean)
    for pair in (False, True):
        index, value, residual = _crossfit(mid, delta, pair)
        # Each pair has two orientations. Average them before ranking.
        divisor = 2 if pair else 1
        np.add.at(depth, index, value.mean(axis=1) / divisor)
        np.add.at(adjustment, index, residual.mean(axis=1) / divisor)
    return dict(
        mean=mean,
        paired_se=mean + se,
        depth=depth,
        residual_025=depth + 0.25 * adjustment,
        residual_100=depth + adjustment,
    )


@cache
def _prior(mid: str) -> tuple[np.ndarray, np.ndarray]:
    """Prefix-kernel covariance of the 36 changes relative to the baseline."""
    codes = np.asarray(CODES)
    diff = codes[:, None] ^ codes
    equal = (diff[..., None] & (1 << np.asarray(_order(mid)))) == 0
    k = np.cumprod(equal, axis=-1).mean(axis=-1)
    cov = k[1:, 1:] - k[1:, :1] - k[:1, 1:] + k[0, 0]
    return np.linalg.inv(cov), np.diag(cov)


def _kg(mean: np.ndarray, slopes: np.ndarray) -> np.ndarray:
    """Exact one-step Gaussian KG for every possible observation.

    For |Z| >= 0 integrate the positive envelope of slope * |Z| - gap,
    relative to the current minimum. Solve the intervals of optimality by
    pairwise line crossings after discarding dominated slopes. Each active
    slope increment contributes its closed-form Gaussian hinge expectation.
    """
    order = np.argsort(mean, kind="stable")
    gap = mean[order] - mean[order[0]]
    slope = slopes[:, order] - slopes[:, order[:1]]
    # Both directions relative to the incumbent (a zero line).
    slope = np.concatenate((slope, -slope))
    rows, cols = np.nonzero(slope[:, 1:] > np.maximum.accumulate(slope, axis=1)[:, :-1])
    k = len(slopes)
    if not len(rows):
        return np.zeros(k)
    count = np.bincount(rows, minlength=2 * k)
    rank = np.arange(len(rows)) - (np.cumsum(count) - count)[rows]
    idx = np.zeros((2 * k, int(count.max())), dtype=int)
    idx[rows, rank] = cols + 1
    b = np.take_along_axis(slope, idx, axis=1)
    g = gap[idx]
    db = b[..., None] - b[:, None, :]
    dg = g[..., None] - g[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        crossing = dg / db
        lo = np.maximum(g / b, np.max(np.where(db > 0, crossing, 0.0), axis=2))
        hi = np.min(np.where(db < 0, crossing, np.inf), axis=2)
    active = lo < hi
    z = np.where(active, lo, 0.0)
    previous = np.maximum.accumulate(np.where(active, b, 0.0), axis=1)
    jumps = np.diff(previous, axis=1, prepend=0.0)
    with np.errstate(over="ignore"):
        hinge = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) - z * ndtr(-z)
    return np.maximum(0.0, (jumps * hinge).sum(axis=1).reshape(2, k).sum(axis=0))


def _posterior(mid: str, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    precision, noise = _prior(mid)
    cov = np.linalg.inv(precision + np.diag(data.shape[1] / noise))
    mean = cov @ (np.sort(data[1:] - data[0], axis=1).sum(axis=1) / noise)
    return mean, cov


def _scale(pilot: np.ndarray, noise: np.ndarray) -> float:
    """Moment match E[delta_i²] = 2 * scale² * K_ii on two paid columns."""
    relative = pilot[1:] - pilot[0]
    if not np.isfinite(relative).all():
        raise ValueError("Nonfinite paid pilot observation")
    return float(np.sqrt(np.mean(relative**2 / (2 * noise[:, None]))))


def dacs(
    mid: str,
    codes: list[int],
    losses: np.ndarray,
    budgets: tuple[int, ...] | None = None,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Simulate DACS-KV on a stream of calibration documents in the given order.

    Each candidate uses its own prefix. Only the two initial columns and
    purchased cells can be read. Baseline cells are charged once per column.
    """
    _check(mid, codes, losses)
    n = losses.shape[1]
    if budgets is None:
        budgets = tuple(b for b in BUDGETS if b <= n)
    if (
        not budgets
        or budgets != tuple(sorted(set(budgets)))
        or any(b not in BUDGETS or b > n for b in budgets)
    ):
        raise ValueError("Expected ascending checkpoints within calibration pool")
    _, noise = _prior(mid)
    scale = _scale(losses[:, :2], noise)
    mean, cov = _posterior(mid, losses[:, :2])
    counts = np.full(len(codes), 2, dtype=int)
    trace = {}
    for budget in budgets:
        if budget == n:
            # The final checkpoint necessarily buys all remaining cells.
            # Batch conditioning makes the result independent of order.
            mean, cov = _posterior(mid, losses)
            counts[:] = n
        remaining = budget * len(codes) - int(counts.sum())
        while remaining:
            price = 1 + (counts[1:] == counts[0]).astype(int)
            arms = np.flatnonzero((counts[1:] < n) & (price <= remaining))
            denom = np.diag(cov) + noise
            slopes = np.zeros((len(arms), len(codes)))
            # The common scale cancels in the posterior mean and gain.
            # KG requires the actual posterior fluctuation in NLL units.
            slopes[:, 1:] = scale * cov[arms] / np.sqrt(denom[arms, None])
            kg = _kg(np.r_[0.0, mean], slopes)
            a = arms[np.lexsort((arms, counts[arms + 1], -kg / price[arms]))[0]]
            col = counts[a + 1]
            observed = losses[a + 1, col] - losses[0, col]
            if not np.isfinite(observed):
                raise ValueError("Nonfinite paid calibration observation")
            gain = cov[:, a] / denom[a]
            mean += gain * (observed - mean[a])
            cov -= np.outer(gain, cov[a])
            remaining -= price[a]
            counts[0] += price[a] - 1
            counts[a + 1] += 1
        if not np.isfinite(mean).all() or counts[0] != counts[1:].max():
            raise ValueError("Invalid DACS-KV state")
        trace[budget] = (np.r_[0.0, mean], counts.copy())
    return trace
