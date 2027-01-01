# SPDX-License-Identifier: BSD-3-Clause
"""Score previously frozen calibration decisions. Only this stage sees Test."""

from __future__ import annotations

import math

import numpy as np
from kvcal_gpu import CODES, SIZES
from kvcal_policy import BOOT_SEED, FAMILIES, RESAMPLES, trials
from scipy.stats import rankdata

LABELS = np.asarray(CODES)
I, J = np.triu_indices(len(CODES), k=1)


def norm(x: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, length, out=np.full_like(x, np.nan), where=length > 0)


def vectors(x: np.ndarray) -> dict:
    """Cosines are Pearson, Spearman (midranks) and Kendall tau-b respectively."""
    ranks = rankdata(x, axis=-1)
    return dict(
        pearson=norm(x - x.mean(axis=1, keepdims=True)),
        spearman=norm(ranks - ranks.mean(axis=1, keepdims=True)),
        kendall=norm(np.sign(x[:, I] - x[:, J])),
    )


def interval(name: str, v: np.ndarray) -> dict:
    available = v[np.isfinite(v)]
    lo, hi = np.percentile(available, [2.5, 97.5]) if available.size else (None, None)
    return {name + "_lo": lo, name + "_hi": hi}


def resample(test: np.ndarray) -> np.ndarray:
    """Resample 32 documents, pairing all methods, placements and models."""
    if test.shape != (37, 32) or not np.isfinite(test).all():
        raise ValueError("Expected the same 32 test documents for all 37 codes")
    test = np.asarray(test, dtype=np.float64)
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(32, size=(RESAMPLES, 32))
    draws += np.arange(RESAMPLES)[:, None] * 32
    weights = np.bincount(draws.ravel(), minlength=RESAMPLES * 32).reshape(-1, 32)
    return np.vstack([test.mean(axis=1), weights @ test.T / 32])


def rank_metrics(
    est: np.ndarray, truth: np.ndarray, observed: dict
) -> tuple[dict, dict]:
    row, raw = {}, {}
    representations = vectors(est)
    for key, x in representations.items():
        # Linearity lets us bootstrap the seed-mean correlation in one matvec.
        valid = x[np.isfinite(x).all(axis=1)]
        raw[key] = x @ observed[key][0]
        boot = (
            observed[key] @ valid.mean(axis=0)
            if len(valid)
            else np.full(len(truth), np.nan)
        )
        row.update(
            {
                key: float(boot[0]) if len(valid) else None,
                key + "_valid": len(valid),
                **interval(key, boot[1:]),
            }
        )
    actual = truth[0].argsort(kind="stable")
    order = est.argsort(axis=1, kind="stable")
    for k in [1, 3, 5]:
        raw[f"recall{k}"] = np.isin(order[:, :k], actual[:k]).mean(axis=1)
        raw[f"hit{k}"] = (order[:, :k] == actual[0]).any(axis=1)
        row[f"recall{k}"] = raw[f"recall{k}"].mean()
        row[f"hit{k}"] = raw[f"hit{k}"].mean()
        inclusion = np.bincount(order[:, :k].ravel(), minlength=37) / len(est)
        row.update(
            interval(f"recall{k}", inclusion[observed["order"][1:, :k]].mean(axis=1))
        )
        row.update(interval(f"hit{k}", inclusion[observed["order"][1:, 0]]))
    # Average pairwise Spearman over distinct permutations. 64 & legacy are singletons.
    z = representations["spearman"]
    n = len(z)
    row["between_seed_spearman"] = (
        (np.sum(z.sum(axis=0) ** 2) - n) / (n * (n - 1))
        if n > 1 and np.isfinite(z).all()
        else None
    )
    return row, raw


def comparison(a: np.ndarray, b: np.ndarray) -> dict:
    """Report b relative to a, for the original sample and the common bootstrap."""
    delta = b - a
    pct = -100 * np.expm1(delta)
    return dict(
        delta_nll=delta[0],
        ppl_improvement_pct=pct[0],
        **interval("delta_nll", delta[1:]),
        **interval("ppl_improvement_pct", pct[1:]),
    )


def group(
    mid: str,
    cohort: str,
    n: int,
    family: str,
    method: str,
    est: np.ndarray,
    counts: np.ndarray,
    seeds: np.ndarray,
    truth: np.ndarray,
    v: dict,
    out: dict,
) -> np.ndarray:
    """Average over the calibration experiment, not over independent test samples."""
    idx = est.argmin(axis=1)
    freq = np.bincount(idx, minlength=len(CODES))
    p = freq / len(idx)
    y = truth[0]
    opt = int(y.argmin())
    best = truth.min(axis=1)
    # Subtract the DP score first, preserving exact zero for the baseline.
    delta = truth - truth[:, :1]
    effect = delta @ p
    loss = truth[:, 0] + effect
    reg = np.maximum(loss - best, 0.0)
    ppl = np.exp(loss)
    benefit = -100 * np.expm1(effect)
    sel_counts = counts[np.arange(len(idx)), idx]
    meta = dict(model=mid, cohort=cohort, n=n, method=method)
    metrics = dict(
        **meta,
        seeds=len(seeds),
        budget=37 * n,
        dp_nll=y[0],
        dp_ppl=math.exp(y[0]),
        oracle=int(LABELS[opt]),
        oracle_nll=y[opt],
        oracle_ppl=math.exp(y[opt]),
        test_nll=loss[0],
        test_ppl=ppl[0],
        mean_seed_ppl=np.exp(y[idx]).mean(),
        seed_ppl_sd=np.exp(y[idx]).std(ddof=1) if len(idx) > 1 else None,
        delta_nll=effect[0],
        ppl_improvement_pct=benefit[0],
        regret=reg[0],
        optimal_rate=p[opt],
        worse_dp_rate=(y[idx] > y[0]).mean(),
        better_dp_rate=(y[idx] < y[0]).mean(),
        dp_rate=p[0],
        winner_kinds=np.count_nonzero(freq),
        mode=int(LABELS[freq.argmax()]),
        mode_rate=p.max(),
        same_choice_rate=(freq @ (freq - 1)) / (len(idx) * (len(idx) - 1))
        if len(idx) > 1
        else None,
        selected_docs=sel_counts.mean(),
        selected_only_two=(sel_counts == 2).mean(),
        baseline_docs=counts[:, 0].mean(),
        **interval("optimal_rate", p[v["order"][1:, 0]]),
        **interval("worse_dp_rate", (delta[1:] > 0) @ p),
        **interval("test_nll", loss[1:]),
        **interval("test_ppl", ppl[1:]),
        **interval("delta_nll", effect[1:]),
        **interval("ppl_improvement_pct", benefit[1:]),
        **interval("regret", reg[1:]),
        **interval("fixed_oracle_gap", loss[1:] - truth[1:, opt]),
    )
    out["summary" if family == "predict" else "adaptive_calibration"].append(metrics)
    info = dict(**meta, family=family)
    residual = est[:, 1:] - delta[0, 1:]
    out["prediction_errors"].append(
        dict(
            **info,
            seeds=len(est),
            rmse=np.sqrt((residual**2).mean()),
            mae=np.abs(residual).mean(),
            bias=residual.mean(),
            sign_agreement=(np.sign(est[:, 1:]) == np.sign(delta[0, 1:])).mean(),
            selected_bias=(est[np.arange(len(idx)), idx] - delta[0, idx]).mean(),
            selected_rank=v["order"][0].argsort()[idx].mean() + 1,
        )
    )
    ranks, raw = rank_metrics(est, truth, v)
    out["ranking"].append(dict(**info, seeds=len(idx), **ranks))
    for a, code in enumerate(CODES):
        out["choices"].append(
            dict(
                **info,
                code=code,
                selections=freq[a],
                rate=p[a],
                mean_docs=counts[:, a].mean(),
                min_docs=counts[:, a].min(),
                max_docs=counts[:, a].max(),
            )
        )
    for j, (seed, index) in enumerate(zip(seeds, idx, strict=True)):
        record = dict(
            **meta,
            seed=int(seed),
            selected=CODES[index],
            docs=sel_counts[j],
            dp_docs=counts[j, 0],
            estimate=est[j, index],
            test_nll=y[index],
            test_ppl=math.exp(y[index]),
            ppl_improvement_pct=-100 * math.expm1(y[index] - y[0]),
            regret=y[index] - y[opt],
            optimal=int(index == opt),
            worse_dp=int(y[index] > y[0]),
        )
        out["seed_results" if family == "predict" else "adaptive_seeds"].append(record)
        if family == "predict":
            out["seed_ranks"].append(
                dict(**meta, seed=int(seed), **{k: x[j] for k, x in raw.items()})
            )
    return loss


def evaluate(mid: str, decisions: dict, test: np.ndarray, out: dict) -> None:
    truth = resample(test)
    v = vectors(truth)
    v["order"] = truth.argsort(axis=1, kind="stable")
    oracle = truth[0].argmin()
    curves = {}
    grid = np.array(trials())
    for cohort, ns in [("nested", SIZES), ("legacy", (8,))]:
        for n in ns:
            ix = (grid[:, 1] == n) & ((grid[:, 0] == -2) == (cohort == "legacy"))
            outcomes = {}
            for family, methods in FAMILIES.items():
                for j, method in enumerate(methods):
                    arrays = decisions[family]
                    est = arrays["scores"][ix, j]
                    counts = arrays["counts"][ix, j]
                    if (
                        not np.array_equal(
                            LABELS[est.argmin(axis=1)], arrays["selected"][ix, j]
                        )
                        or not (counts.sum(axis=1) == 37 * n).all()
                    ):
                        raise ValueError("Winner or total cost changed")
                    value = group(
                        mid,
                        cohort,
                        n,
                        family,
                        method,
                        est,
                        counts,
                        grid[ix, 0],
                        truth,
                        v,
                        out,
                    )
                    outcomes[family, method] = value
                    curves[cohort, n, family, method] = value
            baseline = outcomes["predict", "mean"]
            np.testing.assert_array_equal(baseline, outcomes["allocate", "uniform"])
            for (family, method), values in outcomes.items():
                out["paired"].append(
                    dict(
                        model=mid,
                        cohort=cohort,
                        n=n,
                        family=family,
                        method=method,
                        reference="uniform_mean",
                        **comparison(baseline, values),
                    )
                )
    for (cohort, n, family, method), current in curves.items():
        if cohort != "nested":
            continue
        for ref, size in (("nested", 2), ("nested", 8), ("legacy", 8)):
            before = curves[ref, size, family, method]
            out["generalization"].append(
                dict(
                    model=mid,
                    cohort=cohort,
                    n=n,
                    family=family,
                    method=method,
                    reference_cohort=ref,
                    reference_n=size,
                    ref_test_ppl=math.exp(before[0]),
                    test_ppl=math.exp(current[0]),
                    **comparison(before, current),
                )
            )
    for i, c in enumerate(CODES):
        out["test_panel"].append(
            dict(
                model=mid,
                code=c,
                nll=truth[0, i],
                ppl=np.exp(truth[0, i]),
                rank=int(truth[0].argsort(kind="stable").argsort()[i]) + 1,
                oracle=bool(i == oracle),
                wins=int((test[i] < test[0]).sum()),
                **comparison(truth[:, 0], truth[:, i]),
            )
        )
