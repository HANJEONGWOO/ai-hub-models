# SPDX-License-Identifier: BSD-3-Clause
"""Post-selection diagnostics for the depth of the first KV precision change.

Each loss matrix is placement by document. Test is only a reference for
descriptive comparisons, never an input to ranks or sample-size selection.
"""

from __future__ import annotations

import math

import numpy as np
from boks_bootstrap import RESAMPLES, SEED
from boks_design import GROUPS
from scipy.stats import rankdata

BUDGETS = (2, 4, 8, 16, 32, 64)
TARGET_RMSE = 0.005
CONTROLS = ("group_count", "layer_count", "change_type")


def _design(mid: str, code: int) -> dict:
    """Recover changed locations from the disjoint, ordered BOKS groups."""
    groups = []
    layers = []
    transitions = []
    for i, (positions, before, after) in enumerate(GROUPS[mid]):
        if code & (1 << i):
            groups.append(f"G{i + 1}")
            # Write each transition in layer order, even for reversed groups.
            # Swapping H and L can promote either the earlier or the later layer.
            changes = sorted(zip(positions, before, after, strict=True))
            src = "".join(a for _, a, _ in changes)
            dst = "".join(b for _, _, b in changes)
            transitions.append(f"{src}->{dst}")
            layers.extend(p for p, a, b in changes if a != b)
    if not layers or len(layers) != len(set(layers)):
        raise ValueError("Undefined first change or overlapping BOKS groups")
    return dict(
        code=code,
        groups="+".join(groups),
        group_count=len(groups),
        layer_count=len(layers),
        changed_layers=" ".join(map(str, sorted(layers))),
        depth=min(layers),
        change_type="+".join(sorted(transitions)),
    )


def _bootstrap(delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resample the same document columns for every mask, preserving pairing."""
    d = delta.shape[1]
    ix = np.random.default_rng(SEED).integers(d, size=(RESAMPLES, d))
    ix += np.arange(RESAMPLES)[:, None] * d
    count = np.bincount(ix.ravel(), minlength=RESAMPLES * d).reshape(RESAMPLES, d)
    # Sufficient statistics avoid materializing a draws x placements x docs cube.
    centered = delta - delta[:, :1]
    means = count @ centered.T / d
    var = (count @ (centered**2).T - d * means**2) / (d - 1)
    return means + delta[:, 0], np.sqrt(np.maximum(var, 0.0))


def _ci(key: str, values: np.ndarray) -> dict:
    valid = values[np.isfinite(values)]
    lo, hi = np.percentile(valid, [2.5, 97.5]) if valid.size else (None, None)
    return {f"{key}_lo": lo, f"{key}_hi": hi}


def _correlations(x: np.ndarray, y: np.ndarray, strata: list[np.ndarray]) -> np.ndarray:
    """Partial correlation after removing exact stratum means, per row of y."""
    dx, dy = np.asarray(x, dtype=float).copy(), np.asarray(y, dtype=float).copy()
    for ix in strata:
        # Remove a common offset first, so constant strata stay exactly zero.
        dx[ix] -= dx[ix[0]]
        dy[:, ix] -= dy[:, ix[:1]]
        dx[ix] -= dx[ix].mean()
        dy[:, ix] -= dy[:, ix].mean(axis=1, keepdims=True)
    denom = np.linalg.norm(dx) * np.linalg.norm(dy, axis=1)
    return np.divide(dy @ dx, denom, out=np.full(len(y), np.nan), where=denom > 0).clip(
        -1, 1
    )


def _controls(mid: str, design: list[dict], samples: dict, out: dict) -> None:
    """Raw correlations and exact-stratum controls, keeping masks fixed."""
    depth = np.array([r["depth"] for r in design])
    x = {"pearson": depth, "spearman": rankdata(depth)}
    for split, (delta, _, boot_sd) in samples.items():
        sd = delta.std(axis=1, ddof=1)
        all_sd = np.vstack([sd, boot_sd])
        y = {"pearson": all_sd, "spearman": rankdata(all_sd, axis=1)}
        for control in ("none", *CONTROLS):
            labels = np.array([row.get(control, "all") for row in design])
            strata = []
            varying = 0
            support = 0
            for label in np.unique(labels):
                ix = np.flatnonzero(labels == label)
                strata.append(ix)
                if np.ptp(depth[ix]):
                    varying += 1
                    support += len(ix)
                out["depth_strata"].append(
                    dict(
                        model=mid,
                        split=split,
                        control=control,
                        stratum=label,
                        placements=len(ix),
                        distinct_depths=len(np.unique(depth[ix])),
                        min_depth=depth[ix].min(),
                        max_depth=depth[ix].max(),
                        delta_mean=delta[ix].mean(),
                        delta_sd_mean=sd[ix].mean(),
                        **_ci("delta_sd_mean", boot_sd[:, ix].mean(axis=1)),
                    )
                )
            stats = {}
            for key, feature in x.items():
                cor = _correlations(feature, y[key], strata)
                stats[key] = cor[0] if np.isfinite(cor[0]) else None
                stats.update(_ci(key, cor[1:]))
                stats[f"{key}_valid_draws"] = np.isfinite(cor[1:]).sum()
            out["depth_controls"].append(
                dict(
                    model=mid,
                    split=split,
                    control=control,
                    placements=len(design),
                    documents=delta.shape[1],
                    strata=len(strata),
                    varying_depth_strata=varying,
                    varying_depth_placements=support,
                    seed=SEED,
                    resamples=RESAMPLES,
                    **stats,
                )
            )


def _ranks(delta: np.ndarray) -> np.ndarray:
    """Rank all 37 masks including baseline. Resolve ties by ascending code."""
    scores = np.vstack((np.zeros((1, delta.shape[1])), delta))
    return np.argsort(scores.argsort(axis=0, kind="stable"), axis=0)[1:] + 1


def _first_hit(rows: list[dict], key: str) -> dict:
    """Separate the first sampled-budget hit from a sustained threshold hit."""
    hits = [r["n"] for r in rows if r[f"{key}_rmse"] <= TARGET_RMSE]
    sustained = [n for n in hits if all(m in hits for m in BUDGETS if m >= n)]
    return {
        f"min_n_{key}": min(hits, default=None),
        f"sustained_n_{key}": min(sustained, default=None),
    }


def _curve(ix: list[int], samples: dict, estimates: dict, metadata: dict) -> list[dict]:
    """Pool squared errors across placements and seeds before taking roots."""
    stats = {}
    var = {}
    avg = {}
    rank = {}
    for split, (delta, boot_mean, boot_sd) in samples.items():
        sd = delta[ix].std(axis=1, ddof=1)
        var[split] = np.mean(sd**2)
        avg[split] = delta[ix].mean(axis=1, keepdims=True)
        rank[split] = _ranks(delta.mean(axis=1, keepdims=True))[ix]
        stats.update(
            {
                f"{split}_mean": avg[split].mean(),
                f"{split}_sd": sd.mean(),
                f"{split}_sd_rms": math.sqrt(var[split]),
                f"{split}_rank": rank[split].mean(),
                **_ci(f"{split}_mean", boot_mean[:, ix].mean(axis=1)),
                **_ci(f"{split}_sd", boot_sd[:, ix].mean(axis=1)),
            }
        )
    v, m = var["cal"], samples["cal"][0].shape[1]
    observed_gap_mse = np.mean((avg["cal"] - avg["test"]) ** 2)
    target_var = TARGET_RMSE**2
    stats.update(
        target_rmse=TARGET_RMSE,
        theory_n=max(1, math.ceil(v / target_var)),
        theory_n_fpc=max(1, math.ceil(v / (target_var + v / m))),
    )
    rows = []
    for n, (deltas, ranks) in estimates.items():
        forecast, order = deltas[ix], ranks[ix]
        errors = {}
        for split in samples:
            error = forecast - avg[split]
            errors.update(
                {
                    f"{split}_bias": error.mean(),
                    f"{split}_mae": np.abs(error).mean(),
                    f"{split}_rmse": math.sqrt(np.mean(error**2)),
                    f"{split}_rank_mae": np.abs(order - rank[split]).mean(),
                }
            )
        rows.append(
            dict(
                **metadata,
                n=n,
                seeds=forecast.shape[1],
                placements=len(ix),
                **stats,
                estimate_mean=forecast.mean(),
                rank_mean=order.mean(),
                rank_sd=order.std(axis=1).mean(),
                rank_mae=errors["test_rank_mae"],
                sign_accuracy=(np.sign(forecast) == np.sign(avg["test"])).mean(),
                se=math.sqrt(v / n),
                se_fpc=math.sqrt(v * (1 / n - 1 / m)),
                test_rmse_expected=math.sqrt(v * (1 / n - 1 / m) + observed_gap_mse),
                se_independent_gap=math.sqrt(
                    v / n + var["test"] / samples["test"][0].shape[1]
                ),
                **errors,
            )
        )
    counts = {k: v for s in samples for k, v in _first_hit(rows, s).items()}
    return [dict(**row, **counts) for row in rows]


def analyze(
    mid: str,
    codes: list[int],
    cal: np.ndarray,
    test: np.ndarray,
    perms: np.ndarray,
    out: dict,
) -> None:
    """Summarize the six nested budgets and depth associations after selection."""
    if (
        mid not in GROUPS
        or list(codes) != [c for c in range(256) if c.bit_count() <= 2]
        or cal.shape != (37, 64)
        or test.shape != (37, 32)
        or not np.isfinite(cal).all()
        or not np.isfinite(test).all()
        or perms.shape != (100, 64)
        or not np.issubdtype(perms.dtype, np.integer)
        or not (np.sort(perms, axis=1) == np.arange(64)).all()
    ):
        raise ValueError("Expected ordered 37-mask panel and nested document indices")
    design = [_design(mid, int(c)) for c in codes[1:]]
    samples = {}
    for name, matrix in (("cal", cal), ("test", test)):
        x = np.asarray(matrix, dtype=np.float64)
        delta = x[1:] - x[0]
        samples[name] = (delta, *_bootstrap(delta))
    _controls(mid, design, samples, out)
    estimates = {}
    cal_delta = samples["cal"][0]
    for n in BUDGETS:
        if n == cal.shape[1]:
            pred = cal_delta.mean(axis=1, keepdims=True)
        else:
            pred = cal_delta[:, perms[:, :n]].mean(axis=2)
        estimates[n] = (pred, _ranks(pred))
    for i, info in enumerate(design):
        rows = _curve([i], samples, estimates, dict(model=mid, **info))
        out["depth_candidates"].extend(rows)
    depths = sorted({r["depth"] for r in design})
    for h in depths:
        selected = [i for i, row in enumerate(design) if row["depth"] == h]
        rows = _curve(selected, samples, estimates, dict(model=mid, depth=h))
        out["depth_analysis"].extend(rows)
