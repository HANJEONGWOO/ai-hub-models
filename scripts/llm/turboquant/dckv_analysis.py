# SPDX-License-Identifier: BSD-3-Clause
"""Post-selection CPU diagnostics on observed calibration placements only."""

from __future__ import annotations

import math
from itertools import combinations

import boks_design
import numpy as np
from boks_design import keys as design_keys
from boks_search import quadratic
from dckv_search import plan, predict
from scipy.stats import rankdata

SINGLES = {0, *(1 << i for i in range(8))}
PAIRS = {c for c in range(256) if c.bit_count() <= 2}


def _corr(x: np.ndarray, y: np.ndarray) -> dict:
    if len(x) < 2 or not np.ptp(x) or not np.ptp(y):
        return dict(pearson=None, spearman=None)
    return dict(
        pearson=float(np.corrcoef(x, y)[0, 1]),
        spearman=float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]),
    )


def _metrics(truth: dict, pred: dict, codes: set[int]) -> dict:
    """Both rankings are restricted to the same labeled codes. Ties use code."""
    actual = sorted(codes, key=lambda c: (truth[c], c))
    predicted = sorted(codes, key=lambda c: (pred[c], c))
    x = np.array([truth[c] for c in actual])
    y = np.array([pred[c] for c in actual])
    if not codes:
        raise ValueError("No evaluable calibration masks")
    return dict(
        n=len(actual),
        **_corr(x, y),
        rmse=float(np.sqrt(np.mean((x - y) ** 2))),
        mae=float(np.mean(np.abs(x - y))),
        actual_best_code=actual[0],
        predicted_rank=1 + predicted.index(actual[0]),
        **{
            f"recall{k}": len(set(actual[:k]).intersection(predicted[:k])) / k
            if len(codes) >= k
            else None
            for k in (5, 10)
        },
    )


def _boks_surrogate(values: dict[int, float]) -> tuple[dict[int, float], set[int]]:
    """Post hoc consensus polynomial. BOKS itself ranks observed corners only."""
    design = {c: values[c] for c in design_keys()}
    fit = boks_design.infer(design)
    intercept = math.fsum(design.values()) / 32
    estimates = {}
    for c in range(256):
        x = [1 if c & (1 << i) else -1 for i in range(8)]
        estimates[c] = math.fsum(
            [
                intercept,
                *(r["delta"] * x[r["i"]] / 2 for r in fit["main_effects"]),
                *(r["b"] * x[r["i"]] * x[r["j"]] for r in fit["interactions"]),
            ]
        )
    # Even the extra four corners are excluded from comparisons with BOKS Full.
    return estimates, set(design).union(fit["square"])


def _prediction(mid: str, values: dict, legacy: set[int], out: dict) -> None:
    measure = set(plan(mid)["measure"])
    dckv = predict(mid, {c: values[c] for c in measure})
    main = [values[1 << i] - values[0] for i in range(8)]
    boks, boks_fit = _boks_surrogate(values)
    if not (PAIRS | boks_fit) <= legacy:
        raise ValueError("Incomplete BOKS reference measurements")
    estimates = {
        "Single": {
            c: math.fsum([values[0], *(v for i, v in enumerate(main) if c & (1 << i))])
            for c in range(256)
        },
        "Pairwise": quadratic({c: values[c] for c in PAIRS}),
        "BOKS": boks,
        "DCKV": dict(enumerate(dckv["predicted"])),
    }
    unseen = legacy - measure
    common = unseen - PAIRS - boks_fit
    for method, pred in estimates.items():
        for c in sorted(unseen if method == "DCKV" else common):
            out["prediction_pairs"].append(
                dict(
                    model=mid,
                    method=method,
                    code=c,
                    common=c in common,
                    actual=values[c],
                    predicted=pred[c],
                    residual=pred[c] - values[c],
                )
            )
        for scope, targets in (("common", common), ("dckv_unseen", unseen)):
            if scope == "dckv_unseen" and method != "DCKV":
                continue
            metrics = _metrics(values, pred, targets)
            order = sorted(pred, key=lambda c: (pred[c], c))
            out["prediction_metrics"].append(
                dict(
                    model=mid,
                    method=method,
                    support=scope,
                    **metrics,
                    rank_in_256=order.index(metrics["actual_best_code"]) + 1,
                )
            )


def _historical(values: dict[int, float], mask: int) -> tuple[int, dict[int, float]]:
    """Use a split only for codes whose exact Early-only measurement exists."""
    bases = {c for c in values if c & mask == c}
    late = [
        (1 << i, values[1 << i] - values[0]) for i in range(8) if not mask & (1 << i)
    ]
    preds = {
        c: values[c & mask] + math.fsum(beta for bit, beta in late if bit & c)
        for c in values.keys() - bases - SINGLES
        if c & mask in bases
    }
    return len(bases), preds


def _ablation(mid: str, old: dict[int, float], depth_mask: int, out: dict) -> None:
    """Use only pre-DCKV rows for all 56 splits, including the depth split."""
    _, depth_pred = _historical(old, depth_mask)
    depth_order = sorted(range(8), key=lambda i: min(boks_design.GROUPS[mid][i][0]))
    rows = []
    for early in combinations(range(8), 5):
        mask = sum(1 << i for i in early)
        n, pred = _historical(old, mask)
        common = set(depth_pred).intersection(pred)
        row = dict(
            model=mid,
            early_mask=mask,
            is_depth=mask == depth_mask,
            early=" ".join(f"G{i + 1}" for i in depth_order if i in early),
            late=" ".join(f"G{i + 1}" for i in depth_order if i not in early),
            observed_anchors=n,
            anchor_coverage=n / 32,
            eligible=len(old) - n - 3,
            **_metrics(old, pred, set(pred)),
            matched_codes=" ".join(map(str, sorted(common))),
        )
        for prefix, method in (("matched", pred), ("depth", depth_pred)):
            row.update(
                {f"{prefix}_{k}": v for k, v in _metrics(old, method, common).items()}
            )
        rows.append(row)
    out["depth_ablation"].extend(rows)
    others = [r for r in rows if not r["is_depth"]]
    for metric in ("spearman", "pearson", "rmse", "mae", "recall5", "recall10"):
        # One vote for each alternative. A mask can appear in several intersections.
        pairs = [
            r
            for r in others
            if r[f"depth_{metric}"] is not None and r[f"matched_{metric}"] is not None
        ]
        if not pairs:
            continue
        depth = np.array([r[f"depth_{metric}"] for r in pairs])
        rand = np.array([r[f"matched_{metric}"] for r in pairs])
        gain = (depth - rand) * (-1 if metric in ("rmse", "mae") else 1)
        out["depth_random"].append(
            dict(
                model=mid,
                metric=metric,
                comparisons=len(pairs),
                min_common=min(r["matched_n"] for r in pairs),
                max_common=max(r["matched_n"] for r in pairs),
                depth_mean=float(depth.mean()),
                random_mean=float(rand.mean()),
                depth_advantage=float(gain.mean()),
                wins=int((gain > 0).sum()),
                losses=int((gain < 0).sum()),
                ties=int((gain == 0).sum()),
            )
        )


def _volatility(mid: str, old: dict[int, np.ndarray], mask: int, out: dict) -> None:
    """Sample variance over paired documents, holding the two codes fixed."""
    groups = []
    for i, (layers, _, _) in enumerate(boks_design.GROUPS[mid]):
        bit = 1 << i
        delta = old[bit] - old[0]
        contextual = np.stack(
            [
                old[c | bit] - old[c]
                for c in sorted(old)
                if not c & bit and c | bit in old
            ]
        )
        groups.append(
            dict(
                model=mid,
                group=f"G{i + 1}",
                depth=min(layers),
                side="Early" if mask & bit else "Late",
                delta_mean=float(delta.mean()),
                delta_sd=float(delta.std(ddof=1)),
                delta_variance=float(delta.var(ddof=1)),
                backgrounds=len(contextual),
                mean_context_variance=float(contextual.var(axis=1, ddof=1).mean()),
            )
        )
    out["depth_groups"].extend(groups)
    for statistic in ("delta_sd", "delta_variance", "mean_context_variance"):
        early = [r[statistic] for r in groups if r["side"] == "Early"]
        late = [r[statistic] for r in groups if r["side"] == "Late"]
        out["depth_correlation"].append(
            dict(
                model=mid,
                statistic=statistic,
                early_mean=float(np.mean(early)),
                late_mean=float(np.mean(late)),
                **_corr(
                    np.array([r["depth"] for r in groups]),
                    np.array([r[statistic] for r in groups]),
                ),
            )
        )
    # Share all five Early bits versus differing on at least one. Condition on
    # the number of changed groups, since same-Early pairs differ by at most 3.
    for distance in (1, 2, 3):
        for same in (True, False):
            pairs = [
                (a, b)
                for a, b in combinations(sorted(old), 2)
                if (a ^ b).bit_count() == distance and (not ((a ^ b) & mask)) == same
            ]
            if not pairs:
                continue
            change = np.stack([old[b] - old[a] for a, b in pairs])
            variance = change.var(axis=1, ddof=1)
            out["stability"].append(
                dict(
                    model=mid,
                    hamming=distance,
                    same_early=same,
                    pairs=len(pairs),
                    mean_abs_delta=float(np.mean(np.abs(change.mean(axis=1)))),
                    mean_variance=float(variance.mean()),
                    mean_sd=float(np.sqrt(variance).mean()),
                    median_sd=float(np.median(np.sqrt(variance))),
                )
            )


def analyze(
    mid: str, docs: dict[int, np.ndarray], legacy: set[int], early: list[int], out: dict
) -> None:
    """All input arrays must be aligned, eight-document calibration losses."""
    p = plan(mid)
    if (
        list(early) != p["early"]
        or set(docs) != legacy.union(p["measure"])
        or not SINGLES.issubset(legacy)
    ):
        raise ValueError("Invalid depth split or calibration code set")
    if any(
        c not in range(256) or x.shape != (8,) or not np.isfinite(x).all()
        for c, x in docs.items()
    ):
        raise ValueError("Expected eight calibration losses per mask")
    values = {c: float(x.mean(dtype=np.float64)) for c, x in docs.items()}
    _prediction(mid, values, legacy, out)
    _ablation(mid, {c: values[c] for c in legacy}, p["mask"], out)
    _volatility(mid, {c: docs[c] for c in legacy}, p["mask"], out)
