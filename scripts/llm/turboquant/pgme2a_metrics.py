# SPDX-License-Identifier: BSD-3-Clause
"""Frozen-policy and joint document bootstrap for old and independent new Test."""

from __future__ import annotations

import numpy as np
from kvcal_metrics import comparison, interval
from pgme2a_design import PAIRS, SIZES, TEST
from pgme2a_search import ALTERNATIVES, METHODS, run
from pgme2a_select import DRAWS, SEED

REFERENCES = (
    "dp",
    "single",
    "direct",
    "original",
    "late",
    "marginal",
    "random",
    "harmful",
)
PRIMARY = "A+B"


def probabilities(selection: np.ndarray) -> np.ndarray:
    """Rows are subsets. Random contributes ten equal options within each row."""
    return np.stack(
        [(selection == j).mean(axis=1) for j in range(len(ALTERNATIVES))], axis=1
    )


def weights(draws: np.ndarray, size: int) -> np.ndarray:
    bins = draws + np.arange(len(draws))[:, None] * size
    return (
        np.bincount(bins.ravel(), minlength=len(draws) * size).reshape(-1, size)
        / draws.shape[1]
    )


def joint_choices(cal: dict, n: int, draws: np.ndarray) -> dict:
    """Draw n documents from calibration's 64, and reselect on every draw."""
    w = weights(draws[:, :n], 64)
    names = list(cal)
    means = w @ np.column_stack([cal[k] for k in names])
    joint, _ = run(dict(zip(names, means.T, strict=True)))
    return {k: probabilities(x) for k, x in joint.items()}


def _paired(out: dict, split: str, n: int, loss: dict, joint: dict, prob: dict) -> None:
    for m in METHODS:
        for base in REFERENCES:
            if m == base:
                continue
            a, b = loss[base], loss[m]
            diff = joint[m] - joint[base]
            se = prob[m] * prob[base]
            out["paired"].append(
                dict(
                    split=split,
                    n=n,
                    method=m,
                    reference=base,
                    same_choice=se.sum(axis=1).mean(),
                    **comparison(a, b),
                    **interval("joint_delta_nll", diff),
                    **interval("joint_ppl_improvement_pct", -100 * np.expm1(diff)),
                    joint_win_rate=(diff < 0).mean(),
                    joint_tie_rate=(diff == 0).mean(),
                )
            )


def _test(panel: dict, split: str, draws: np.ndarray, out: dict) -> tuple:
    raw = np.stack([panel[k] for k in TEST])
    if raw.shape != (7, 32) or not np.isfinite(raw).all():
        raise ValueError("Expected exactly seven masks over 32 test documents")
    truth = np.vstack((raw.mean(axis=1), weights(draws, 32) @ raw.T))
    best = truth[0].argmin()
    for j, name in enumerate(TEST):
        y = truth[:, j]
        out["test_masks"].append(
            dict(
                split=split,
                placement=name,
                test_nll=y[0],
                test_ppl=np.exp(y[0]),
                best_of_seven=j == best,
                **interval("test_nll", y[1:]),
                **interval("test_ppl", np.exp(y[1:])),
                **comparison(truth[:, 0], y),
            )
        )
    return (
        truth[:, [TEST.index(k) for k in ALTERNATIVES]],
        truth[:, best],
        truth.min(axis=1),
    )


def analyze(cal: dict, tests: dict, trials: dict, decisions: list, out: dict) -> None:
    """Use identical test draws across methods, independent calibration draws."""
    test_draws = np.random.default_rng(SEED).integers(32, size=(DRAWS, 32))
    cal_draws = np.random.default_rng(SEED + 1).integers(64, size=(DRAWS, 64))
    truth = {s: _test(panel, s, test_draws, out) for s, panel in tests.items()}
    costs = {}
    for row in decisions:
        name = row["method"]
        n = row["n"]
        keys = row["read_keys"].split()
        if len(set(keys)) * n != row["evaluations"] or row[
            "evaluations"
        ] != costs.setdefault((n, name), row["evaluations"]):
            raise ValueError("Incorrect cost or overlapping read records")
    for n in SIZES:
        if len({costs[n, k] for k in PAIRS}) != 1:
            raise ValueError("Two-probe costs disagree")
        costs[n, "random"] = costs[n, "original"]
        jp = joint_choices(cal, n, cal_draws)
        prob = {m: probabilities(trials[n][m]) for m in METHODS}
        for split, (y, fixed_best, rebest) in truth.items():
            loss, joint = {}, {}
            # Best among feasible two-candidate choices, separate from all seven.
            opt = 1 + y[0, 1:].argmin()
            for m in METHODS:
                x = prob[m]
                count = len(x)
                p = x.mean(axis=0)
                p /= p.sum()
                v = y[:, 0] + (y - y[:, :1]) @ p
                loss[m] = v
                jloss = y[1:, 0] + ((y[1:] - y[1:, :1]) * jp[m]).sum(axis=1)
                joint[m] = jloss
                avgpath = np.exp(y[0]) @ p
                regret = v[0] - fixed_best[0]
                frequency = jp[m].mean(axis=0)
                rep = (
                    ((p @ p) * count * count - (x * x).sum()) / (count * (count - 1))
                    if count > 1
                    else None
                )
                evaluations = costs[n, m]
                out["summary"].append(
                    dict(
                        split=split,
                        n=n,
                        method=m,
                        seeds=count,
                        evaluations=evaluations,
                        per_doc=evaluations // n,
                        selection_extra=3 * n if m == "harmful" else 0,
                        test_nll=v[0],
                        test_ppl=np.exp(v[0]),
                        mean_path_ppl=avgpath,
                        **interval("test_nll", v[1:]),
                        **interval("test_ppl", np.exp(v[1:])),
                        mode=ALTERNATIVES[p.argmax()],
                        mode_rate=p.max(),
                        same_choice_rate=rep,
                        best_pair=ALTERNATIVES[opt],
                        best_pair_rate=p[opt],
                        best_seven_rate=p @ (y[0] == fixed_best[0]),
                        worse_dp=p @ (y[0] > y[0, 0]),
                        regret_seven=regret,
                        **interval("regret_seven", v[1:] - rebest[1:]),
                        **interval("joint_test_nll", jloss),
                        **interval("joint_test_ppl", np.exp(jloss)),
                        joint_same_choice=frequency @ frequency,
                        joint_best_pair_rate=np.mean(
                            (
                                jp[m][:, 1:]
                                * (y[1:, 1:] == y[1:, 1:].min(axis=1, keepdims=True))
                            ).sum(axis=1)
                        ),
                        joint_worse_dp=np.mean(
                            (jp[m] * (y[1:] > y[1:, :1])).sum(axis=1)
                        ),
                        joint_best_seven_rate=np.mean(
                            (jp[m] * (y[1:] == rebest[1:, None])).sum(axis=1)
                        ),
                    )
                )
                for k, label in enumerate(ALTERNATIVES):
                    out["choices"].append(
                        dict(
                            split=split,
                            n=n,
                            method=m,
                            placement=label,
                            rate=p[k],
                            equivalent_count=count * p[k],
                            cal_bootstrap_rate=frequency[k],
                            ppl=np.exp(y[0, k]),
                        )
                    )
            _paired(out, split, n, loss, joint, prob)
            a = prob[PRIMARY]
            b = prob["late"]
            for j, (aa, bb) in enumerate(zip(a, b, strict=True)):
                ca, cb = int(aa.argmax()), int(bb.argmax())
                out["ab_bc"].append(
                    dict(
                        split=split,
                        n=n,
                        seed=j if n != 64 else -1,
                        ab=ALTERNATIVES[ca],
                        bc=ALTERNATIVES[cb],
                        different=ca != cb,
                        delta_nll=y[0, ca] - y[0, cb],
                        ppl_improvement_pct=-100 * np.expm1(y[0, ca] - y[0, cb]),
                    )
                )
