# SPDX-License-Identifier: BSD-3-Clause
"""Paired four-endpoint DC-KV contrasts. Each document is one sampling unit."""

from __future__ import annotations

import math

import numpy as np
from boks_bootstrap import RESAMPLES, SEED
from scipy.stats import rankdata


def draws_for(n: int, pooled: bool) -> np.ndarray:
    """Paired document bootstrap, preserving both test cohorts in the union."""
    rng = np.random.default_rng(SEED)
    if not pooled:
        return rng.integers(n, size=(RESAMPLES, n))
    if n != 64:
        raise ValueError("Expected both 32-document cohorts")
    return np.hstack([i + rng.integers(32, size=(RESAMPLES, 32)) for i in (0, 32)])


def _interval(name: str, x: np.ndarray) -> dict:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return {name + "_lo": lo, name + "_hi": hi}


def _reduce(diff: np.ndarray, ix: np.ndarray) -> dict:
    """Change versus the corresponding reference, in nats per target."""
    delta = float(diff.mean())
    bs = diff[ix].mean(axis=1)
    return dict(
        delta_nll=delta,
        delta_sd=diff.std(ddof=1),
        **_interval("delta_nll", bs),
        ppl_improvement_pct=-100 * math.expm1(delta),
        **_interval("ppl_improvement_pct", -100 * np.expm1(bs)),
        wins=int((diff < 0).sum()),
        losses=int((diff > 0).sum()),
        ties=int((diff == 0).sum()),
    )


def _compare(x: np.ndarray, y: np.ndarray, ix: np.ndarray) -> dict:
    base, actual = float(x.mean()), float(y.mean())
    a, b = x[ix].mean(axis=1), y[ix].mean(axis=1)
    return dict(
        **_reduce(y - x, ix),
        nll_improvement_pct=100 * (1 - actual / base),
        **_interval("nll_improvement_pct", 100 * (1 - b / a)),
        delta_ppl=math.exp(actual) - math.exp(base),
        **_interval("delta_ppl", np.exp(b) - np.exp(a)),
    )


def _correlations(label: str, x: np.ndarray, y: np.ndarray) -> dict:
    result = {label + "_cov": float(np.cov(x, y)[0, 1])}
    for name, a, b in (("pearson", x, y), ("spearman", rankdata(x), rankdata(y))):
        result[label + "_" + name] = (
            float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) and np.ptp(b) else None
        )
    return result


def covariance(x: np.ndarray, z: np.ndarray, y: np.ndarray) -> dict:
    """For x = E-0, z = L-0 and y = EL-E, config compares x with x+y."""
    var_x = float(x.var(ddof=1))
    total = var_x + float(y.var(ddof=1))
    return dict(
        **_correlations("config", x, x + y),
        **_correlations("exchange", z, y),
        **_correlations("parallel", x, x + y - z),
        **_correlations("cross", x, y),
        config_identity=var_x,
        config_pearson_if_uncorrelated=math.sqrt(var_x / total) if total else None,
    )


def evaluate(
    mid: str, split: str, endpoints: dict[int, np.ndarray], coordinates: dict, out: dict
) -> None:
    """The ordered keys represent 0, L, E, E|L. Never choose a configuration."""
    base, l, e, el = endpoints
    zero, left, right, joint = endpoints.values()
    n = len(zero)
    if (
        base
        or e & l
        or el != e | l
        or n < 2
        or any(
            a.shape != (n,) or not np.isfinite(a).all() or (a <= 0).any()
            for a in endpoints.values()
        )
    ):
        raise ValueError("Invalid four-point panel")
    pooled = split == "combined"
    ix = draws_for(n, pooled)
    meta = dict(
        model=mid,
        split=split,
        documents=n,
        targets=n * 1023,
        seed=SEED,
        resamples=RESAMPLES,
        bootstrap="stratified" if pooled else "paired",
    )
    for c, v in endpoints.items():
        nll = float(v.mean())
        bs = v[ix].mean(axis=1)
        out["summary"].append(
            dict(
                **meta,
                **coordinates[c],
                nll=nll,
                ppl=math.exp(nll),
                **_interval("nll", bs),
                **_interval("ppl", np.exp(bs)),
                **_compare(zero, v, ix),
            )
        )
    for a, b in ((base, l), (base, e), (base, el), (e, el), (l, el), (l, e)):
        out["paired"].append(
            dict(
                **meta, reference=a, code=b, **_compare(endpoints[a], endpoints[b], ix)
            )
        )
    x, z, y = right - zero, left - zero, joint - right
    interaction = y - z
    paired = interaction[ix]
    change = paired.mean(axis=1)
    stats = dict(**meta, exchange=l, background=e, combined_code=el)
    out["covariance_analysis"].append(dict(**stats, **covariance(x, z, y)))
    out["interaction_effects"].append(
        dict(
            **stats,
            delta_base=z.mean(),
            delta_other=y.mean(),
            **_interval("delta_base", z[ix].mean(axis=1)),
            **_interval("delta_other", y[ix].mean(axis=1)),
            both_improve=bool(z.mean() < 0 and y.mean() < 0),
            both_win_docs=int(((z < 0) & (y < 0)).sum()),
            both_lose_docs=int(((z > 0) & (y > 0)).sum()),
            flips=int((z * y < 0).sum()),
            sign_agreement=float((np.sign(z) == np.sign(y)).mean()),
            interaction_mean=interaction.mean(),
            interaction_sd=interaction.std(ddof=1),
            mean_absolute_interaction=np.abs(interaction).mean(),
            **_interval("interaction", change),
            **_interval("interaction_sd", paired.std(axis=1, ddof=1)),
            **_interval("mean_absolute_interaction", np.abs(paired).mean(axis=1)),
        )
    )
