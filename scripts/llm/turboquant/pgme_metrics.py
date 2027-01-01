# SPDX-License-Identifier: BSD-3-Clause
"""Evaluate sealed decisions with a paired document bootstrap and explicit costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from kvcal_metrics import comparison, interval, resample
from pgme_search import CODES, MATCHED, MAXIMUM, METHODS, SIZES, Decision

LABELS = np.array(CODES)
CAPS = (296, 480, 592, 720, 960, 1184, 1776, 2368)
Searches = dict[str, tuple[Decision, ...]]
Trials = dict[int, list[Searches]]


@dataclass(frozen=True)
class Results:
    # Columns are the 37 codes. Each row is a distribution conditional on a
    # document order, including the exact uniform mixture for PGME-Random.
    probability: np.ndarray
    cost: np.ndarray
    loss: np.ndarray

    @classmethod
    def pool(
        cls, trials: list[Searches], key: str, n: int, truth: np.ndarray
    ) -> Results:
        probability = np.zeros((len(trials), len(CODES)))
        costs = []
        for row, trial in zip(probability, trials, strict=True):
            paths = trial[key]
            for a in paths:
                row[CODES.index(a.code)] += 1 / len(paths)
            cells = {n * len(a.reads) for a in paths}
            if len(cells) != 1:
                raise ValueError("Random branches consumed different budgets")
            costs.append(cells.pop())
        # Normalize before dot products so that identical choices give
        # exactly identical paired statistics even with ten random paths.
        probability /= probability.sum(axis=1, keepdims=True)
        return cls(probability, np.array(costs), mixture(probability, truth))


def mixture(probability: np.ndarray, truth: np.ndarray) -> np.ndarray:
    p = probability.mean(axis=0)
    return truth[:, 0] + (truth - truth[:, :1]) @ (p / p.sum())


def describe(result: Results, truth: np.ndarray, reference: Results) -> dict:
    x = result.probability
    p = x.mean(axis=0)
    mode = int(p.argmax())
    best = truth[0].argmin()
    n = len(x)
    repeat = ((p @ p) * n * n - (x * x).sum()) / (n * (n - 1)) if n > 1 else None
    loss = result.loss
    dp = truth[:, 0]
    expected_ppl = np.exp(truth) @ p
    regret = np.maximum(0, loss - truth.min(axis=1))
    record = dict(
        seeds=n,
        evaluations=result.cost.mean(),
        min_cost=result.cost.min(),
        max_cost=result.cost.max(),
        saved_pct=100 * (1 - result.cost.mean() / reference.cost.mean()),
        test_nll=loss[0],
        test_ppl=np.exp(loss[0]),
        mean_path_ppl=expected_ppl[0],
        regret=regret[0],
        worse_dp=p @ (truth[0] > dp[0]),
        dp_rate=p[0],
        oracle_rate=p[best],
        mode=LABELS[mode],
        mode_rate=p[mode],
        distinct_codes=np.count_nonzero(p),
        same_choice_rate=repeat,
        **interval("test_nll", loss[1:]),
        **interval("test_ppl", np.exp(loss[1:])),
        **interval("mean_path_ppl", expected_ppl[1:]),
        **interval("regret", regret[1:]),
    )
    for label, base in (("dp", dp), ("marginal", reference.loss)):
        for metric, value in comparison(base, loss).items():
            record[label + "_" + metric] = value
    return record


def paired(
    mid: str,
    n: int,
    trials: list[Searches],
    results: dict[str, Results],
    truth: np.ndarray,
    out: dict,
) -> None:
    """Use identical document orders and test resamples. No subset uses Test."""
    early = results["early"]
    active = early.cost == 15 * n
    for m in METHODS:
        if m == "early":
            continue
        other = results[m]
        equal = np.array_equal(early.cost, other.cost)
        if m in MATCHED and not equal:
            raise ValueError("Top-4/PGME gate inconsistent")
        same = (early.probability * other.probability).sum(axis=1)
        scopes = {"all": np.ones(len(trials), dtype=bool), "triggered": active}
        # Two strategies can have the very same probe sets despite different
        # names. The following diagnostic never changes the deployed choice.
        if m in ("late", "harmful"):
            different = np.array(
                [set(t[m][0].probes) != set(t["early"][0].probes) for t in trials]
            )
            scopes["different_probes"] = active & different
        for scope, keep in scopes.items():
            if not keep.any():
                continue
            a = mixture(other.probability[keep], truth)
            b = mixture(early.probability[keep], truth)
            out["paired"].append(
                dict(
                    model=mid,
                    n=n,
                    scope=scope,
                    reference=m,
                    seeds=keep.sum(),
                    equal_cost=bool(np.array_equal(early.cost[keep], other.cost[keep])),
                    reference_evaluations=other.cost[keep].mean(),
                    early_evaluations=early.cost[keep].mean(),
                    same_choice=same[keep].mean(),
                    reference_ppl=np.exp(a[0]),
                    early_ppl=np.exp(b[0]),
                    **comparison(a, b),
                )
            )
    for key in ("late", "harmful", "random"):
        matched = sum(
            sum(set(d.probes) == set(t["early"][0].probes) for d in t[key])
            / len(t[key])
            for t in trials
            if t["early"][0].probes
        )
        out["probe_overlap"].append(
            dict(
                model=mid,
                n=n,
                method=key,
                trials=len(trials),
                triggered=active.sum(),
                fraction_active=active.mean(),
                same_pair_given_active=matched / active.sum() if active.any() else None,
            )
        )


def analyze(
    mid: str, all_trials: Trials, test: dict[int, np.ndarray], out: dict
) -> None:
    truth = resample(np.stack([test[c] for c in CODES]))
    grid = {}
    losses = {}
    for n, trials in all_trials.items():
        keys = (*METHODS, *(f"count{k}" for k in range(6)))
        results = {k: Results.pool(trials, k, n, truth) for k in keys}
        paired(mid, n, trials, results, truth, out)
        for k, z in results.items():
            metrics = describe(z, truth, results["marginal"])
            if k not in METHODS:
                count = int(k[-1])
                gain = comparison(results["single"].loss, z.loss)
                extra = metrics["evaluations"] - 9 * n
                out["probe_count"].append(
                    dict(
                        model=mid,
                        n=n,
                        probes=count,
                        enabled_rate=(z.cost > 9 * n).mean(),
                        **metrics,
                        extra_evaluations=extra,
                        pct_per_100_extra=100 * gain["ppl_improvement_pct"] / extra
                        if extra
                        else None,
                        **gain,
                    )
                )
                continue
            grid[n, k] = metrics
            losses[n, k] = z.loss
            out["summary"].append(dict(model=mid, n=n, method=k, **metrics))
            for i, rate in enumerate(z.probability.mean(axis=0)):
                if rate:
                    out["choices"].append(
                        dict(
                            model=mid,
                            n=n,
                            method=k,
                            code=CODES[i],
                            frequency=rate,
                            equivalent_selections=rate * len(trials),
                            test_nll=truth[0, i],
                            test_ppl=np.exp(truth[0, i]),
                        )
                    )
            for j, pr in enumerate(z.probability):
                out["seed_results"].append(
                    dict(
                        model=mid,
                        n=n,
                        seed=-1 if n == 64 else j,
                        method=k,
                        evaluations=z.cost[j],
                        mode=LABELS[pr.argmax()],
                        codes=np.count_nonzero(pr),
                        test_nll=pr @ truth[0],
                        expected_ppl=pr @ np.exp(truth[0]),
                        worse_dp=pr @ (truth[0] > truth[0, 0]),
                    )
                )
    # These caps are ex ante maxima. No speculative use of a longer prefix
    # and no padding: the realized budget may be strictly smaller.
    for cap in CAPS:
        early_n = max(n for n in SIZES if n * MAXIMUM["early"] <= cap)
        for m in METHODS:
            size = max(n for n in SIZES if n * MAXIMUM[m] <= cap)
            row = grid[size, m]
            out["budget_caps"].append(
                dict(
                    model=mid,
                    cap=cap,
                    method=m,
                    n=size if m != "dp" else None,
                    planned_max=MAXIMUM[m] * size,
                    early_n=early_n,
                    early_evaluations=grid[early_n, "early"]["evaluations"],
                    early_test_ppl=grid[early_n, "early"]["test_ppl"],
                    **comparison(losses[size, m], losses[early_n, "early"]),
                    **{
                        k: row[k]
                        for k in (
                            "evaluations",
                            "max_cost",
                            "test_nll",
                            "test_ppl",
                            "test_ppl_lo",
                            "test_ppl_hi",
                            "worse_dp",
                        )
                    },
                )
            )
