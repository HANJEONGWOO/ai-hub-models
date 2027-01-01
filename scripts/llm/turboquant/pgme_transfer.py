# SPDX-License-Identifier: BSD-3-Clause
"""Predict candidate exchanges on unseen backgrounds and unseen documents."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
from boks_design import GROUPS, PAIRS
from kvcal_metrics import interval, resample

CASES = tuple((i, j, k) for i, j in PAIRS for k in range(8) if k not in (i, j))
PROBE_PAIRS = np.array(list(combinations(range(5), 2)))


def _predict_case(
    mid: str, train: dict[int, np.ndarray], i: int, j: int, k: int
) -> dict[tuple[str, int], np.ndarray]:
    """Return signed NLL differences by fold and probe option, negative favoring i.

    The queried candidate pair is fixed. No single or pair involving k, or
    the direct i+j combination, is needed to predict this exchange.
    """
    a, b = 1 << i, 1 << j
    available = [p for p in range(8) if p not in (i, j, k)]
    depths = np.array([min(GROUPS[mid][p][0]) for p in available])
    codes = [1 << p for p in available]
    base = (train[a] - train[b])[:, None]
    contrasts = np.column_stack([train[a | p] - train[b | p] for p in codes])
    effects = np.column_stack([train[p] - train[0] for p in codes])
    # Stable sorts resolve ties by ascending group number. Harmful can vary
    # with the calibration fold, while Early and Late depend only on depth.
    first = np.argsort(depths, kind="stable")
    last = np.argsort(-depths, kind="stable")[:2]
    worst = np.argsort(-effects, axis=1, kind="stable")[:, :2]
    prefix = np.column_stack([base, contrasts[:, first]]).cumsum(axis=1)
    early = prefix / np.arange(1, 7)
    result = {
        ("single", 0): base,
        ("marginal", 5): early[:, 5:],
        ("late", 2): (base + contrasts[:, last].sum(axis=1, keepdims=True)) / 3,
        ("harmful", 2): (
            base
            + np.take_along_axis(contrasts, worst, axis=1).sum(axis=1, keepdims=True)
        )
        / 3,
        ("random", 2): (base + contrasts[:, PROBE_PAIRS].sum(axis=2)) / 3,
    }
    for n in range(6):
        result["early", n] = early[:, n : n + 1]
    return result


def _metrics(
    prediction: np.ndarray, truth: np.ndarray, axis: tuple[int, ...] | None = None
) -> dict[str, np.ndarray]:
    """Pool over folds, cases and/or probe choices after scoring each option."""
    # On an exact prediction tie choose i (the smaller group). Either choice
    # is optimal if truth is tied. Regret uses the specified strict inequality.
    correct = ((prediction <= 0) == (truth <= 0)) | (truth == 0)
    return dict(
        accuracy=correct.mean(axis=axis),
        rmse=np.sqrt(np.mean((prediction - truth) ** 2, axis=axis)),
        regret=np.mean(np.abs(truth) * (prediction * truth < 0), axis=axis),
    )


def _bootstrap(prediction: np.ndarray, truth: np.ndarray) -> dict[str, np.ndarray]:
    """Hold predictions fixed and recompute the winner for every document draw."""
    # Bound memory even with ten possible random probe pairs per case.
    parts = defaultdict(list)
    for start in range(0, len(truth), 512):
        samples = _metrics(prediction, truth[start : start + 512], axis=(1, 2))
        for name, values in samples.items():
            parts[name].append(values)
    return {name: np.concatenate(values) for name, values in parts.items()}


def _truth(means: dict[int, np.ndarray]) -> np.ndarray:
    """Return contrasts indexed by fold or paired draw, case and singleton option."""
    contrasts = [
        means[(1 << i) | (1 << k)] - means[(1 << j) | (1 << k)] for i, j, k in CASES
    ]
    return np.column_stack(contrasts)[..., None]


def _paired(mid: str, scores: dict, draws: dict, out: dict[str, list[dict]]) -> None:
    """Compare Early with other probes using the same Test documents per draw."""
    key = ("early", 2)
    for other, reference in scores.items():
        method, n = other
        if method == "early":
            continue
        row = dict(
            model=mid,
            split="test",
            method="early",
            probes=2,
            reference=method,
            reference_probes=n,
        )
        for name, value in scores[key].items():
            delta = name + "_delta"
            row[delta] = value - reference[name]
            row.update(interval(delta, draws[key][name] - draws[other][name]))
        out["transfer_paired"].append(row)


def analyze(
    mid: str,
    cal: dict[int, np.ndarray],
    test: dict[int, np.ndarray],
    orders: np.ndarray,
    out: dict[str, list[dict]],
) -> None:
    """Compare 100 calibration 32→32 folds and one calibration 64→Test 32 run."""
    if (
        orders.shape != (100, 64)
        or not np.issubdtype(orders.dtype, np.integer)
        or np.any(np.sort(orders, axis=1) != np.arange(64))
    ):
        raise ValueError("Expected 100 permutations of 64 calibration documents")
    train = {
        code: np.r_[values[orders[:, :32]].mean(axis=1), values.mean()]
        for code, values in cal.items()
    }
    estimates = defaultdict(list)
    for case in CASES:
        for key, values in _predict_case(mid, train, *case).items():
            estimates[key].append(values)
    predictions = {key: np.stack(v, axis=1) for key, v in estimates.items()}

    # Only scoring needs the right half or Test. Reuse the original 20,000
    # paired Test document draws for all 168 cases and all methods.
    cv = _truth({c: values[orders[:, 32:]].mean(axis=1) for c, values in cal.items()})
    codes = sorted(test)
    draws = resample(np.stack([test[c] for c in codes]))
    held = _truth(dict(zip(codes, draws.T, strict=True)))
    single = ("single", 0)
    boot = {key: _bootstrap(pred[-1:], held[1:]) for key, pred in predictions.items()}
    for split, folds, truth in [
        ("cv", slice(None, -1), cv),
        ("test", slice(-1, None), held[:1]),
    ]:
        scores = {
            key: _metrics(pred[folds], truth) for key, pred in predictions.items()
        }
        if split == "test":
            _paired(mid, scores, boot, out)
        for key, values in predictions.items():
            method, n = key
            pred = values[folds]
            meta = dict(model=mid, split=split, method=method, probes=n)
            row = dict(**meta, folds=len(pred), cases=len(CASES), options=pred.shape[2])
            for name, value in scores[key].items():
                change = name + "_minus_single"
                row[name] = value
                row[change] = value - scores[single][name]
                if split == "test":
                    row.update(interval(name, boot[key][name]))
                    row.update(interval(change, boot[key][name] - boot[single][name]))
                else:
                    for field in (name, change):
                        row[field + "_lo"] = row[field + "_hi"] = None
            out["transfer"].append(row)
            per_case = _metrics(pred, truth, axis=(0, 2))
            for index, (i, j, k) in enumerate(CASES):
                out[f"transfer_{split}_cases"].append(
                    dict(
                        **meta,
                        i=i + 1,
                        j=j + 1,
                        k=k + 1,
                        predicted_d_mean=pred[:, index].mean(),
                        actual_d_mean=truth[:, index].mean(),
                        **{name: v[index] for name, v in per_case.items()},
                    )
                )
