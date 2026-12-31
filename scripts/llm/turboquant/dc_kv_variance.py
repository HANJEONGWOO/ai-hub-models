# SPDX-License-Identifier: BSD-3-Clause
"""DC-KV Phase 1 crossed background/document diagnostics on frozen calibration data."""

from __future__ import annotations

import math

import numpy as np
from boks_bootstrap import RESAMPLES, SEED
from boks_design import GROUPS, PAIRS

COUNTS = {"qwen3_1_7b": 138, "qwen3_4b": 149}


def _anova(x: np.ndarray) -> dict:
    """Decompose a complete background by document grid for one exchange.

    Fixed-grid SS fractions describe the observed cells. The crossed random
    effects method-of-moments estimates are reported separately and retain
    negative values. With one score per cell, interaction and residual noise
    cannot be separated. Backgrounds are selected, so these are diagnostics.
    """
    b, d = x.shape
    if min(b, d) < 2:
        raise ValueError("Both factors require at least two levels")
    centered = np.asarray(x, dtype=np.float64) - x[0, 0]
    centered -= centered.mean()
    bg = centered.mean(axis=1, keepdims=True)
    doc = centered.mean(axis=0, keepdims=True)
    resid = centered - bg - doc
    ss = {
        "background": float(d * np.sum(bg**2)),
        "document": float(b * np.sum(doc**2)),
        "interaction": float(np.sum(resid**2)),
    }
    df = {"background": b - 1, "document": d - 1, "interaction": (b - 1) * (d - 1)}
    total = math.fsum(ss.values())
    if not math.isclose(total, np.sum(centered**2), rel_tol=1e-12, abs_tol=1e-24):
        raise ValueError("Inconsistent crossed decomposition")
    ms = {term: value / df[term] for term, value in ss.items()}
    result = dict(
        total_variance=total / x.size,
        background_component=(ms["background"] - ms["interaction"]) / d,
        document_component=(ms["document"] - ms["interaction"]) / b,
        interaction_component=ms["interaction"],
    )
    for term, value in ss.items():
        result[term + "_df"] = df[term]
        result[term + "_ms"] = ms[term]
        result[term + "_variance"] = value / x.size
        result[term + "_share"] = value / total if total else None
    return result


def _holdout(x: np.ndarray, name: str) -> dict:
    """Omit an entire row, predicting from column means on remaining rows."""
    predictions = np.stack(
        [np.delete(x, i, axis=0).mean(axis=0) for i in range(len(x))]
    )
    metrics = {}
    for label, pred in (
        (name, predictions),
        (name + "_mean", predictions.mean(axis=1, keepdims=True)),
    ):
        error = pred - x
        metrics[label + "_rmse"] = float(np.sqrt(np.mean(error**2)))
        metrics[label + "_mae"] = float(np.mean(np.abs(error)))
        metrics[label + "_sign_accuracy"] = float((np.sign(pred) == np.sign(x)).mean())
    return metrics


def _effects(x: np.ndarray, draws: np.ndarray) -> dict:
    """Keep each document's cross-background vector intact during resampling."""
    a, b = np.triu_indices(len(x), k=1)
    bg = x.mean(axis=1)
    doc = x.mean(axis=0)
    wins = int((bg < 0).sum())
    mu = float(doc.mean())
    samples = doc[draws].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return dict(
        delta_mean=mu,
        delta_lo=float(lo),
        delta_hi=float(hi),
        ppl_improvement_pct=-100 * math.expm1(mu),
        ppl_improvement_pct_lo=-100 * math.expm1(hi),
        ppl_improvement_pct_hi=-100 * math.expm1(lo),
        background_wins=wins,
        document_wins=int((doc < 0).sum()),
        background_win_rate=float((bg < 0).mean()),
        document_win_rate=float((doc < 0).mean()),
        cell_win_rate=float((x < 0).mean()),
        background_sd=float(bg.std(ddof=1)),
        document_sd=float(doc.std(ddof=1)),
        base_document_sd=float(x[0].std(ddof=1)),
        background_pairs=len(a),
        sign_agreement=float((np.sign(bg[a]) == np.sign(bg[b])).mean()),
        matched_document_sign_agreement=float((np.sign(x[a]) == np.sign(x[b])).mean()),
        baseline_sign_agreement=float((np.sign(bg[1:]) == np.sign(bg[0])).mean()),
        # Given a uniformly drawn winning source, sample one OTHER background.
        retained_after_win_rate=(wins - 1) / (len(x) - 1) if wins else None,
        **_holdout(x, "lobo"),
        **_holdout(x.T, "lodo"),
    )


def analyze(mid: str, docs: dict[int, np.ndarray], out: dict) -> None:
    """Use only pairs that add every bit in S to a background disjoint from S."""
    if (
        len(docs) != COUNTS[mid]
        or (mid == "qwen3_4b" and 216 in docs)  # Newly scored in this phase.
        or any(c not in range(256) for c in docs)
        or any(x.shape != (8,) or not np.isfinite(x).all() for x in docs.values())
    ):
        raise ValueError("Expected the frozen DCKV calibration grid of eight documents")
    draws = np.random.default_rng(SEED).integers(8, size=(RESAMPLES, 8))
    for indices in [*((i,) for i in range(8)), *PAIRS]:
        mask = sum(1 << i for i in indices)
        backgrounds = sorted(c for c in docs if not c & mask and (c | mask) in docs)
        if len(backgrounds) < 2 or backgrounds[0] != 0:
            raise ValueError("Expected baseline and alternate matched backgrounds")
        x = np.stack([docs[c | mask] - docs[c] for c in backgrounds])
        meta = dict(
            model=mid,
            exchange=mask,
            groups="+".join(f"G{i + 1}" for i in indices),
            size=len(indices),
            depth=min(min(GROUPS[mid][i][0]) for i in indices),
            backgrounds=len(backgrounds),
            documents=x.shape[1],
        )
        variance = _anova(x)
        out["variance_decomposition"].append({**meta, **variance})
        out["exchange_effects"].append(
            dict(
                **meta,
                **_effects(x, draws),
                interaction_sd=math.sqrt(variance["interaction_component"]),
            )
        )
        for code, delta in zip(backgrounds, x, strict=True):
            out["exchange_backgrounds"].append(
                dict(
                    model=mid,
                    exchange=mask,
                    background=code,
                    changed=code | mask,
                    delta_mean=float(delta.mean()),
                    **{f"delta_{j:02d}": float(a) for j, a in enumerate(delta)},
                )
            )
