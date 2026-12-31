# SPDX-License-Identifier: BSD-3-Clause
"""DC-KV diagnostics on the historical calibration panel only.

For a fixed exchange S and nonzero, disjoint background b, let x = L_b-L_0,
z = L_S-L_0, y = L_(b|S)-L_b. Observing x and z never requires the target
endpoint b|S. The configuration contrast is x+y. Predicting y via x uses
Cov(x,x+y)-Var(x), removing the algebraic identity term in the slope.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
from boks_design import GROUPS
from dckv_analysis import _corr
from scipy.stats import rankdata

FOLDS = ("background", "document", "both")
METHODS = (
    "mean",
    "marginal",
    "depth",
    "transfer",
    "config",
    "exchange",
    "contrast",
    "joint",
)


def _mean_corr(x: np.ndarray, y: np.ndarray | None = None) -> dict:
    """Correlate corresponding rows over documents, or all unordered row pairs."""
    stats = {}
    for name in ("pearson", "spearman"):

        def normalize(v: np.ndarray, method: str = name) -> np.ndarray:
            a = rankdata(v, axis=1) if method == "spearman" else v
            a = a - a.mean(axis=1, keepdims=True)
            length = np.linalg.norm(a, axis=1, keepdims=True)
            return a / np.where(np.ptp(v, axis=1, keepdims=True) > 0, length, np.nan)

        a = normalize(x)
        if y is None:
            values = (a @ a.T)[np.triu_indices(len(a), 1)]
        else:
            values = (a * normalize(y)).sum(axis=1)
        finite = np.isfinite(values)
        stats[name] = values[finite].mean() if finite.any() else None
        stats["valid"] = int(finite.sum())
    return stats


def _describe(x: np.ndarray, z: np.ndarray, y: np.ndarray) -> dict:
    """Report shared-reference and four-distinct-endpoint correlations."""
    result = {}
    for label, a, b in (
        ("config", x, x + y),
        ("exchange", z, y),
        ("parallel", x, x + y - z),
        ("pair", np.vstack((z[0], y)), None),
    ):
        result.update({f"{label}_{k}": v for k, v in _mean_corr(a, b).items()})
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    zc = z - z.mean(axis=1, keepdims=True)
    n = len(x) * (x.shape[1] - 1)
    return dict(
        **result,
        config_covariance=(xc * (xc + yc)).sum() / n,
        config_identity=(xc * xc).sum() / n,
        config_remainder=(xc * yc).sum() / n,
        exchange_covariance=(zc * yc).sum() / n,
    )


def _depth_neighbors(backgrounds: list[int], order: list[int]) -> np.ndarray:
    """Prefix length, allowing at most the five Early groups."""
    b = np.asarray(backgrounds)
    diff = b[:, None] ^ b
    same = (diff[..., None] & (1 << np.asarray(order[:5]))) == 0
    return np.cumprod(same, axis=2).sum(axis=2)


def _cov_predictions(training: np.ndarray, inputs: np.ndarray) -> dict:
    """Training-centered least squares with no fit or tuning on held out cells."""
    mean = training.mean(axis=0)
    centered = training - mean
    centered[:, np.ptp(training, axis=0) == 0] = 0.0
    x, y = centered[:, :2], centered[:, 2]
    v = inputs - mean[:2]
    result = {}
    for name, features, queries in (
        ("config", x[:, :1], v[:, :1]),
        ("exchange", x[:, 1:], v[:, 1:]),
        # x-z is L_b-L_S. Compare one slope without any shared L_0.
        ("contrast", x[:, :1] - x[:, 1:], v[:, :1] - v[:, 1:]),
        ("joint", x, v),
    ):
        # SVD avoids forming the normal equations and handles collinear signals.
        coef = np.linalg.lstsq(features, y, rcond=1e-10)[0]
        result[name] = mean[2] + queries @ coef
    return result


def _cv(panel: np.ndarray, prefix: np.ndarray, fold: str) -> dict:
    """Fit independently for one exchange. All observations are calibration only.

    With both axes held out, exclude their union from the fit. Inputs on
    withheld documents are always evaluated from the three known endpoints.
    """
    if fold not in FOLDS:
        raise ValueError("Unknown held-out axis")
    n, docs, _ = panel.shape
    rows, cols = np.arange(n), np.arange(docs)
    pred = {name: np.full((n, docs), np.nan) for name in METHODS}
    for b in [None] if fold == "document" else rows:
        train_b = rows if b is None else rows[rows != b]
        test_b = rows if b is None else [b]
        similar = prefix[np.ix_(test_b, train_b)]
        nearest = similar == similar.max(axis=1, keepdims=True)
        for d in [None] if fold == "background" else cols:
            train_d = cols if d is None else cols[cols != d]
            test_d = cols if d is None else [d]
            ix = np.ix_(test_b, test_d)
            train = panel[np.ix_(train_b, train_d)]
            y = train[:, :, 2]
            inputs = panel[ix][:, :, :2].reshape(-1, 2)
            pred["mean"][ix] = y.mean()
            if b is None:
                pred["marginal"][ix] = y.mean(axis=1, keepdims=True)
            elif d is None:
                pred["marginal"][ix] = y.mean(axis=0)
            else:
                pred["marginal"][ix] = y.mean()
            pred["depth"][ix] = ((nearest @ y.mean(axis=1)) / nearest.sum(axis=1))[
                :, None
            ]
            pred["transfer"][ix] = inputs[:, 1].reshape(len(test_b), -1)
            for name, values in _cov_predictions(train.reshape(-1, 3), inputs).items():
                pred[name][ix] = values.reshape(len(test_b), -1)
    if not all(np.isfinite(v).all() for v in pred.values()):
        raise ValueError("Incomplete covariance diagnostic folds")
    return pred


def _metrics(y: np.ndarray, pred: dict) -> list[dict]:
    """Score predictions, with mean-based and nested out-of-fold R-squared.

    Only the 8-doc aggregate has a single outcome per background. Treat
    cross-fold rank correlations as descriptive. The LOBO training mean is
    mechanically anticorrelated with the omitted background's outcome.
    """
    items = []
    mse = {m: np.mean((v - y) ** 2) for m, v in pred.items()}
    for name, values in pred.items():
        items.append(
            dict(
                method=name,
                mse=mse[name],
                rmse=np.sqrt(mse[name]),
                mae=np.mean(np.abs(values - y)),
                sign_accuracy=np.mean(np.sign(y) == np.sign(values)),
                **(
                    _corr(y, values)
                    if y.ndim == 1
                    else dict(pearson=None, spearman=None)
                ),
                **{
                    f"r2_vs_{m}": 1 - mse[name] / mse[m] if mse[m] > 0 else None
                    for m in ("mean", "config", "exchange", "contrast")
                },
            )
        )
    return items


def _pair_order(panel: np.ndarray, prefix: np.ndarray) -> list[dict]:
    """Compare two withheld background means under one common fitted model.

    Separate LOBO training means can reverse ranks by construction. Here each
    exchange is fixed and both targets are withheld for all eight documents.
    A prediction within rounding distance of a tie gets half credit.
    """
    n = len(panel)
    comparisons = defaultdict(list)
    means = panel.mean(axis=1)
    for i, j in combinations(range(n), 2):
        keep = (np.arange(n) != i) & (np.arange(n) != j)
        observed = means[i, 2] - means[j, 2]
        if abs(observed) < 1e-12:
            continue
        estimates = _cov_predictions(panel[keep].reshape(-1, 3), means[[i, j], :2])
        match = prefix[[i, j]][:, keep]
        closest = match == match.max(axis=1, keepdims=True)
        estimates["depth"] = (closest @ means[keep, 2]) / closest.sum(axis=1)
        estimates["mean"] = np.full(2, means[keep, 2].mean())
        for method, (first, second) in estimates.items():
            margin = first - second
            comparisons[method].append(
                0.5 if abs(margin) < 1e-12 else float(observed * margin > 0)
            )
    return [
        dict(
            method=method,
            compared_pairs=len(values),
            ties=values.count(0.5),
            concordance=np.mean(values),
        )
        for method, values in comparisons.items()
    ]


def analyze(mid: str, docs: dict[int, np.ndarray], out: dict) -> None:
    """Only the original DCKV calibration observations may enter this diagnostic."""
    groups = GROUPS[mid]
    order = sorted(range(8), key=lambda i: min(groups[i][0]))
    if len(docs) != {"qwen3_1_7b": 138, "qwen3_4b": 149}[mid] or any(
        c not in range(256) or a.shape != (8,) or not np.isfinite(a).all()
        for c, a in docs.items()
    ):
        raise ValueError("Expected original calibration panel")
    data = []
    scores = defaultdict(lambda: defaultdict(list))
    for s in range(1, 256):
        if s.bit_count() > 2:
            continue
        ids = [i for i in range(8) if s & (1 << i)]
        bs = sorted(b for b in docs if b and not b & s and b | s in docs)
        if len(bs) < 2 or not {0, s}.issubset(docs):
            raise ValueError("Insufficient distinct endpoints")
        x = np.stack([docs[b] - docs[0] for b in bs])
        y = np.stack([docs[b | s] - docs[b] for b in bs])
        z = np.broadcast_to(docs[s] - docs[0], x.shape)
        meta = dict(
            model=mid,
            exchange=s,
            groups="+".join(f"G{i + 1}" for i in ids),
            size=len(ids),
            depth=min(min(groups[i][0]) for i in ids),
            backgrounds=len(bs) + 1,
            documents=8,
        )
        changes = np.vstack((z[0], y))
        data.append(
            dict(
                **meta,
                pairs=len(bs) * (len(bs) + 1) // 2,
                base_document_sd=z[0].std(ddof=1),
                background_sd=changes.mean(axis=1).std(ddof=1),
                document_sd=changes.mean(axis=0).std(ddof=1),
                mean_within_background_sd=changes.std(axis=1, ddof=1).mean(),
                **_describe(x, z, y),
            )
        )
        prefix = _depth_neighbors(bs, order)
        panel = np.stack((x, z, y), axis=2)
        for row in _pair_order(panel, prefix):
            out["pair_order"].append(dict(**meta, **row))
        for fold in FOLDS:
            pred = _cv(panel, prefix, fold)
            evals = [(fold, y, pred)]
            if fold == "background":
                # A new background's 8-document mean effect is closer to the
                # eventual search target than any individual document's change.
                avg = {m: v.mean(axis=1) for m, v in pred.items()}
                evals.append(("background_mean", y.mean(axis=1), avg))
                for i, b in enumerate(bs):
                    out["covariance_means"].append(
                        dict(
                            **meta,
                            background=b,
                            target=b | s,
                            actual=y[i].mean(),
                            **{m + "_prediction": a[i] for m, a in avg.items()},
                        )
                    )
            for key, truth, estimated in evals:
                for row in _metrics(truth, estimated):
                    out["covariance_by_exchange"].append(
                        dict(**meta, fold=key, targets=len(bs), **row)
                    )
                    scores[key][row["method"]].append(row)
    out["exchange_correlations"].extend(data)
    for size in (1, 2, 0):
        subset = [r for r in data if not size or r["size"] == size]
        for metric in (
            "base_document_sd",
            "background_sd",
            "document_sd",
            "mean_within_background_sd",
        ):
            out["depth_correlation"].append(
                dict(
                    model=mid,
                    scope={0: "all", 1: "single", 2: "pair"}[size],
                    statistic=metric,
                    exchanges=len(subset),
                    documents=8,
                    **_corr(
                        np.array([r["depth"] for r in subset]),
                        np.array([r[metric] for r in subset]),
                    ),
                )
            )
    for fold, items in scores.items():
        # First average MSE within each S, then give every exchange equal weight.
        mse = {m: np.mean([r["mse"] for r in rows]) for m, rows in items.items()}
        for method, rows in items.items():
            valid = [r for r in rows if r["pearson"] is not None]
            out["covariance_prediction"].append(
                dict(
                    model=mid,
                    fold=fold,
                    method=method,
                    exchanges=len(data),
                    squares=sum(r["backgrounds"] - 1 for r in data),
                    documents=8,
                    mse=mse[method],
                    rmse=np.sqrt(mse[method]),
                    mae=np.mean([r["mae"] for r in rows]),
                    sign_accuracy=np.mean([r["sign_accuracy"] for r in rows]),
                    ranked_exchanges=len(valid),
                    **{
                        k: np.mean([r[k] for r in valid]) if valid else None
                        for k in ("pearson", "spearman")
                    },
                    **{
                        f"r2_vs_{m}": 1 - mse[method] / mse[m] if mse[m] > 0 else None
                        for m in ("mean", "config", "exchange", "contrast")
                    },
                )
            )


def target_predictions(
    mid: str, docs: dict[int, np.ndarray], exchange: int, background: int
) -> list[dict]:
    """Freeze calibration predictions from the other observed backgrounds only."""
    target = background | exchange
    if background & exchange or target in docs:
        raise ValueError("Remove the combined endpoint before predicting")
    others = sorted(c for c in docs if c and not c & exchange and c | exchange in docs)
    order = sorted(range(8), key=lambda i: min(GROUPS[mid][i][0]))
    depth = _depth_neighbors([background, *others], order)[0, 1:]
    z = docs[exchange] - docs[0]
    y = np.stack([docs[c | exchange] - docs[c] for c in others])
    x = np.stack([docs[c] - docs[0] for c in others])
    panel = np.stack([x, np.broadcast_to(z, x.shape), y], axis=2)
    known = np.column_stack([docs[background] - docs[0], z])
    estimates = _cov_predictions(panel.reshape(-1, 3), known)
    estimates.update(
        mean=y.mean(),
        marginal=y.mean(axis=0),
        depth=y[depth == depth.max()].mean(),
        transfer=z,
    )
    return [
        dict(
            model=mid,
            exchange=exchange,
            background=background,
            target=target,
            training_backgrounds=len(others),
            method=m,
            delta_pred=float(np.mean(estimates[m])),
            nll_pred=float(docs[background].mean() + np.mean(estimates[m])),
        )
        for m in METHODS
    ]
