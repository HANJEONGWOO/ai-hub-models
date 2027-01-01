# SPDX-License-Identifier: BSD-3-Clause
"""Retrospective PGME comparisons on fixed splits and paired document draws."""

from __future__ import annotations

import numpy as np
from kvcal_metrics import comparison, interval
from kvcal_policy import BOOT_SEED, RESAMPLES
from pgme2a_metrics import weights
from pgme2b_search import METHODS, PRIMARY, SENSITIVITY, SIZES, bootstrap
from pgme_search import CODES, Decision

REFERENCES = ("dp", "early", "gate")
Trials = dict[int, dict[str, list[Decision]]]


def _purchases(decisions: list[Decision], n: int) -> np.ndarray:
    if any(len(set(d.reads)) != len(d.reads) for d in decisions):
        raise ValueError("Duplicate calibration charges")
    return n * np.array([len(d.reads) for d in decisions])


def _ratio(gain: float, cost: float) -> float | None:
    """Percentage points of PPL improvement per 100 calibration cells."""
    return 100 * gain / cost if cost else None


def _label(method: str) -> tuple[str, float]:
    for prefix in ("gate", "lcb"):
        if method.startswith(prefix):
            return prefix, float(method[len(prefix) :] or 1)
    raise ValueError("Unknown LCB sensitivity method")


def cross_validate(cal: dict, orders: np.ndarray, trials: Trials, out: dict) -> None:
    """Score on the unused suffix of the same permutation. Never read Test."""
    if (
        orders.shape != (100, 64)
        or orders.dtype.kind not in "iu"
        or np.any(np.sort(orders, axis=1) != np.arange(64))
    ):
        raise ValueError("Expected 100 permutations of the 64 calibration documents")
    if set(cal) != set(CODES) or any(
        v.shape != (64,) or not np.isfinite(v).all() for v in cal.values()
    ):
        raise ValueError("Invalid calibration panel")
    for n in SIZES:
        for m in (*METHODS, *SENSITIVITY):
            decisions = trials[n][m]
            if len(decisions) != (100 if n < 64 else 1):
                raise ValueError("Missing calibration decisions")
            costs = _purchases(decisions, n)
            active = np.array([bool(d.probes) for d in decisions])
            codes = np.array([d.code for d in decisions])
            common = dict(
                n=n,
                seeds=len(codes),
                heldout=64 - n,
                evaluations=costs.mean(),
                probe_rate=active.mean(),
                code34_rate=(codes == 34).mean(),
            )
            quality = dict.fromkeys(
                ("cv_nll", "cv_ppl", "delta_nll", "ppl_improvement_pct", "worse_dp")
            )
            if n < 64:
                suffix = orders[:, n:]
                base = cal[0][suffix].mean(axis=1)
                y = np.array(
                    [cal[c][docs].mean() for c, docs in zip(codes, suffix, strict=True)]
                )
                change = y - base
                quality = dict(
                    cv_nll=y.mean(),
                    cv_ppl=np.exp(y.mean()),
                    delta_nll=change.mean(),
                    ppl_improvement_pct=-100 * np.expm1(change.mean()),
                    worse_dp=(change > 0).mean(),
                )
                for j, d in enumerate(decisions):
                    out["cv_seeds"].append(
                        dict(
                            n=n,
                            method=m,
                            seed=j,
                            heldout=64 - n,
                            code=d.code,
                            evaluations=costs[j],
                            cv_nll=y[j],
                            dp_nll=base[j],
                            delta_nll=change[j],
                        )
                    )
                if m in METHODS:
                    out["cv"].append(dict(method=m, **common, **quality))
            if m in ("gate", "lcb", *SENSITIVITY):
                name, lam = _label(m)
                out["sensitivity"].append(
                    {"method": name, "lambda": lam, **common, **quality}
                )


def _test_panel(split: str, panel: dict, w: np.ndarray, out: dict) -> tuple:
    """Use only measured masks, with the same 32 document weights for each."""
    codes = tuple(sorted(panel))
    if (
        not codes
        or codes[0] != 0
        or not set(codes) <= set(CODES)
        or (split == "old" and codes != CODES)
    ):
        raise ValueError("Invalid mask coverage")
    raw = np.column_stack([panel[c] for c in codes])
    if raw.shape != (32, len(codes)) or not np.isfinite(raw).all():
        raise ValueError("Invalid Test documents")
    truth = np.vstack((raw.mean(axis=0), w @ raw))
    for i, c in enumerate(codes):
        v = truth[:, i]
        out["test_masks"].append(
            dict(
                split=split,
                code=c,
                test_nll=v[0],
                test_ppl=np.exp(v[0]),
                **interval("test_nll", v[1:]),
                **interval("test_ppl", np.exp(v[1:])),
                **comparison(truth[:, 0], v),
            )
        )
    return codes, raw, truth


def _joint(
    codes: tuple[int, ...], test: np.ndarray, sampled: np.ndarray | None
) -> tuple[dict, np.ndarray | None]:
    """Evaluate each calibration reselection against one independent Test draw."""
    if sampled is None:
        return {}, None
    if (
        codes != CODES
        or sampled.shape != (len(test) - 1,)
        or not np.isin(sampled, codes).all()
    ):
        raise ValueError("Joint bootstrap requires all 37 masks and valid choices")
    indices = np.searchsorted(codes, sampled)
    y = test[np.arange(1, len(test)), indices]
    p = np.bincount(indices, minlength=len(codes)) / len(y)
    return (
        dict(
            joint_same_choice=p @ p,
            joint_code34_rate=p[codes.index(34)],
            joint_worse_dp=(y > test[1:, 0]).mean(),
            **interval("joint_test_nll", y),
            **interval("joint_test_ppl", np.exp(y)),
        ),
        y,
    )


def _summary(
    meta: dict,
    costs: np.ndarray,
    codes: tuple[int, ...],
    selected: np.ndarray,
    truth: np.ndarray,
    joint_stats: dict,
) -> tuple[dict, np.ndarray, np.ndarray]:
    counts = np.bincount(np.searchsorted(codes, selected), minlength=len(codes))
    p = counts / len(selected)
    dp = truth[:, 0]
    # Use differences from DP to keep exact zero on rows selecting DP.
    y = dp + (truth - dp[:, None]) @ p
    delta = comparison(dp, y)
    count = len(selected)
    row = dict(
        **meta,
        seeds=count,
        evaluations=costs.mean(),
        min_cost=costs.min(),
        max_cost=costs.max(),
        test_nll=y[0],
        test_ppl=np.exp(y[0]),
        mean_path_ppl=np.exp(truth[0]) @ p,
        worse_dp=p @ (truth[0] > dp[0]),
        mode=codes[p.argmax()],
        mode_rate=p.max(),
        same_choice_rate=counts @ (counts - 1) / (count * (count - 1))
        if count > 1
        else None,
        code34_rate=(selected == 34).mean(),
        distinct_codes=np.count_nonzero(counts),
        pct_per_100_evals=_ratio(delta["ppl_improvement_pct"], costs.mean()),
        **interval("test_nll", y[1:]),
        **interval("test_ppl", np.exp(y[1:])),
        **{"dp_" + k: v for k, v in delta.items()},
        **joint_stats,
    )
    return row, y, p


def _paired(
    split: str, n: int, choices: dict, costs: dict, losses: dict, joint: dict, out: dict
) -> None:
    for method, y in losses.items():
        for ref in REFERENCES:
            if ref == method or ref not in losses:
                continue
            equal = np.array_equal(costs[method], costs[ref])
            if {method, ref} == {"lcb", "gate"} and not equal:
                raise ValueError(
                    "Gate and LCB must have identical costs for every order"
                )
            stats = {}
            if joint:
                diff = joint[method] - joint[ref]
                stats = dict(
                    **interval("joint_delta_nll", diff),
                    **interval("joint_ppl_improvement_pct", -100 * np.expm1(diff)),
                    joint_win_rate=(diff < 0).mean(),
                    joint_tie_rate=(diff == 0).mean(),
                )
            out["paired"].append(
                dict(
                    split=split,
                    n=n,
                    method=method,
                    reference=ref,
                    same_choice=(choices[method] == choices[ref]).mean(),
                    equal_cost=equal,
                    evaluations=costs[method].mean(),
                    reference_evaluations=costs[ref].mean(),
                    **comparison(losses[ref], y),
                    **stats,
                )
            )


def analyze(
    cal: dict, orders: np.ndarray, tests: dict, trials: Trials, out: dict
) -> None:
    """Pair all methods by document, keeping permutation outcomes fixed for Test CIs.

    The old split has full placement coverage and permits additional joint
    resampling. The new split only supports the predeclared primary comparisons.
    """
    cross_validate(cal, orders, trials, out)
    t = np.random.default_rng(BOOT_SEED).integers(32, size=(RESAMPLES, 32))
    c = np.random.default_rng(BOOT_SEED + 1).integers(64, size=(RESAMPLES, 64))
    w = weights(t, 32)
    if tests.keys() != {"old", "new"}:
        raise ValueError("Expected both retrospective Test splits")
    panels = {s: _test_panel(s, tests[s], w, out) for s in ("old", "new")}
    for n in SIZES:
        sampled = bootstrap(cal, c[:, :n])
        for split, (codes, raw, truth) in panels.items():
            losses, costs, choices, joint = {}, {}, {}, {}
            for m in METHODS if split == "old" else PRIMARY:
                meta = dict(split=split, n=n, method=m)
                decisions = trials[n][m]
                sel = np.array([d.code for d in decisions])
                missing = ~np.isin(sel, codes)
                out["test_coverage"].append(
                    dict(
                        **meta,
                        seeds=len(sel),
                        covered=(~missing).sum(),
                        missing_codes=" ".join(map(str, np.unique(sel[missing]))),
                        joint_available=split == "old",
                    )
                )
                # No imputation, and do not silently drop incomplete permutations.
                if missing.any():
                    continue
                choices[m] = sel
                costs[m] = _purchases(decisions, n)
                stats, jloss = _joint(
                    codes, truth, sampled[m] if split == "old" else None
                )
                if jloss is not None:
                    joint[m] = jloss
                    for code in codes:
                        out["joint_choices"].append(
                            dict(**meta, code=code, rate=(sampled[m] == code).mean())
                        )
                row, losses[m], prob = _summary(
                    meta, costs[m], codes, sel, truth, stats
                )
                out["summary"].append(row)
                change = (raw - raw[:, :1]) @ prob
                for j, diff in enumerate(change):
                    out["document_delta"].append(
                        dict(
                            **meta,
                            number=j,
                            dp_nll=raw[j, 0],
                            test_nll=raw[j, 0] + diff,
                            delta_nll=diff,
                        )
                    )
            _paired(split, n, choices, costs, losses, joint, out)
