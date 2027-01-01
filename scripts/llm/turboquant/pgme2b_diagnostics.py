# SPDX-License-Identifier: BSD-3-Clause
"""Post-selection diagnostics. Only complete panels can define oracle regret."""

from __future__ import annotations

from collections import Counter

import numpy as np
from pgme2b_search import METHODS, SIZES, stats
from pgme_search import CODES, SINGLES, Decision

PAIR = 2 | 32  # G2 + G6, the prespecified pair tracked across all splits.
PGME = ("early", "gate", "lcb")


def _rate(event: np.ndarray, given: np.ndarray) -> float | None:
    return float(event[given].mean()) if given.any() else None


def _frequencies(n: int, method: str, paths: list[Decision], out: dict) -> None:
    counts = Counter(d.code for d in paths)
    if not counts.keys() <= set(CODES):
        raise ValueError("Unknown final placement")
    total = len(paths)
    mode = min(counts, key=lambda c: (-counts[c], c))
    matches = sum(v * (v - 1) for v in counts.values())
    out["stability"].append(
        dict(
            n=n,
            method=method,
            trials=total,
            mode=mode,
            mode_rate=counts[mode] / total,
            distinct=len(counts),
            same_choice=matches / (total * (total - 1)) if total > 1 else None,
            code34_rate=counts[PAIR] / total,
        )
    )
    for code in CODES:
        out["selection_frequency"].append(
            dict(
                n=n,
                method=method,
                code=code,
                count=counts[code],
                rate=counts[code] / total,
            )
        )


def _groups(cal: dict, train: np.ndarray, out: dict) -> tuple[np.ndarray, ...]:
    """Record the pre-gate top three, even if the actual path used no probes."""
    n = train.shape[1]
    mu, sd, se = (
        np.stack(x) for x in zip(*(stats(cal, docs) for docs in train), strict=True)
    )
    lcb = mu - se
    bits = np.array(SINGLES)
    top = []
    ranks = []
    for scores in (mu, lcb):
        order = np.argsort(scores, axis=1, kind="stable")
        ranks.append(order.argsort(axis=1) + 1)
        top.append(bits[order[:, :3]].sum(axis=1))
    for row in range(len(train)):
        for j, code in enumerate(SINGLES):
            out["group_stats"].append(
                dict(
                    n=n,
                    seed=-1 if n == 64 else row,
                    group=f"G{j + 1}",
                    code=code,
                    mu=mu[row, j],
                    sd=sd[row, j],
                    se=se[row, j],
                    lcb=lcb[row, j],
                    mu_rank=ranks[0][row, j],
                    lcb_rank=ranks[1][row, j],
                )
            )
    return *top, np.minimum((mu < 0).sum(axis=1), 2)


def _candidates(
    n: int,
    method: str,
    paths: list[Decision],
    top: np.ndarray,
    k: np.ndarray,
    gate: list[Decision],
    out: dict,
) -> None:
    final = np.array([d.code for d in paths])
    probes = np.array([sum(d.probes) for d in paths])
    active = probes != 0
    pool = np.array([sum(d.candidates) for d in paths])
    if (
        not np.array_equal(pool, np.where(active, top, final))
        or (top & probes).any()
        or ((final & top) != final).any()
        or not np.array_equal(k, [d.code.bit_count() for d in paths])
    ):
        raise ValueError(
            "Candidate set, K or final code inconsistent with PGME decision"
        )

    both = (top & PAIR) == PAIR
    possible = both & (k == 2)
    success = final == PAIR
    stopped = ~active
    summary = dict(
        n=n,
        method=method,
        trials=len(paths),
        probe_rate=active.mean(),
        both_top3=both.mean(),
        both_candidate=(both & active).mean(),
        both_given_probe=_rate(both, active),
        both_retained=((pool & PAIR) == PAIR).mean(),
        code34_rate=success.mean(),
        # Mutually exclusive reasons for missing the tracked pair, all trials.
        insufficient_k=(k < 2).mean(),
        missing_top3=((k == 2) & ~both).mean(),
        lost_at_stop=(possible & stopped & ~success).mean(),
        lost_at_ranking=(possible & active & ~success).mean(),
        missed_given_stop=_rate(~success, stopped),
        opportunity_given_stop=_rate(possible & ~success, stopped),
        # Actual recoveries when only the gate changes, keeping mu-based ranks.
        recovered_by_gate=sum(
            not d.probes and d.code != PAIR and g.code == PAIR
            for d, g in zip(paths, gate, strict=True)
        )
        if method == "early"
        else None,
    )
    out["candidate_summary"].append(summary)
    for j, bit in enumerate(SINGLES):
        before = (top & bit) != 0
        out["candidate_frequency"].append(
            dict(
                n=n,
                method=method,
                group=f"G{j + 1}",
                code=bit,
                trials=len(paths),
                top3_rate=before.mean(),
                candidate_rate=(before & active).mean(),
                candidate_given_probe=_rate(before, active),
                retained_rate=((pool & bit) != 0).mean(),
                probe_rate=((probes & bit) != 0).mean(),
                final_rate=((final & bit) != 0).mean(),
            )
        )


def _decompose(loss: dict[int, float], top: int, final: int, active: bool) -> dict:
    """Telescope regret through nested feasible sets at the actual cardinality.

    With no probe call, the gap to the best K-subset of the *pre-gate* top
    three is an opportunity cost. It does not assume a forced call would have
    identified the oracle subset.
    """
    k = final.bit_count()
    same_k = [c for c in CODES if c.bit_count() == k]
    pool = [c for c in same_k if c & top == c]
    if final not in pool:
        raise ValueError("Final code outside pre-gate top three")
    best = min(CODES, key=loss.__getitem__)
    fixed = min(same_k, key=loss.__getitem__)
    shortlisted = min(pool, key=loss.__getitem__)
    gap = loss[final] - loss[shortlisted]
    return dict(
        k=k,
        probe=active,
        code=final,
        top3_mask=top,
        best37=best,
        best_k=fixed,
        best_top3=shortlisted,
        nll=loss[final],
        best37_nll=loss[best],
        k_loss=loss[fixed] - loss[best],
        candidate_loss=loss[shortlisted] - loss[fixed],
        stop_loss=0.0 if active else gap,
        ranking_loss=gap if active else 0.0,
        regret=loss[final] - loss[best],
    )


def _regret(
    n: int, method: str, paths: list[Decision], top: np.ndarray, panels: dict, out: dict
) -> None:
    for split, losses in panels.items():
        rows = [
            dict(
                split=split,
                n=n,
                method=method,
                seed=-1 if n == 64 else j,
                **_decompose(z, int(mask), d.code, bool(d.probes)),
            )
            for j, (z, mask, d) in enumerate(zip(losses, top, paths, strict=True))
        ]
        out["regret_trials"].extend(rows)
        active = np.array([r["probe"] for r in rows])
        stop_gap = np.array([r["stop_loss"] > 0 for r in rows])
        keys = (
            "nll",
            "best37_nll",
            "k_loss",
            "candidate_loss",
            "stop_loss",
            "ranking_loss",
            "regret",
        )
        out["regret"].append(
            dict(
                split=split,
                n=n,
                method=method,
                trials=len(rows),
                **{key: np.mean([r[key] for r in rows]) for key in keys},
                stop_miss_rate=stop_gap.mean(),
                miss_given_stop=_rate(stop_gap, ~active),
            )
        )


def _panel(panel: dict[int, np.ndarray], n: int) -> np.ndarray:
    if set(panel) != set(CODES):
        raise ValueError("Regret requires all 37 placements")
    values = np.stack([panel[c] for c in CODES]).astype(float)
    if values.shape != (len(CODES), n) or not np.isfinite(values).all():
        raise ValueError("Incomplete regret panel")
    return values


def analyze(
    cal: dict, orders: np.ndarray, tests: dict, trials: dict, out: dict
) -> None:
    """Use old Test and the unused tail of each calibration permutation for regret."""
    panel = _panel(cal, 64)
    old = dict(zip(CODES, _panel(tests["old"], 32).mean(axis=1), strict=True))
    if orders.shape != (100, 64) or not np.all(
        np.sort(orders, axis=1) == np.arange(64)
    ):
        raise ValueError("Expected 100 calibration permutations")
    for n in SIZES:
        train = orders[:, :n] if n < 64 else np.arange(n)[None, :]
        by_mu, by_lcb, k = _groups(cal, train, out)
        panels = {"old": [old] * len(train)}
        if n < 64:
            panels["cv"] = [
                dict(zip(CODES, panel[:, tail].mean(axis=1), strict=True))
                for tail in orders[:, n:]
            ]
        for method in METHODS:
            paths = trials[n][method]
            if len(paths) != len(train):
                raise ValueError("Inconsistent trial count")
            _frequencies(n, method, paths, out)
            if method in PGME:
                top = by_lcb if method == "lcb" else by_mu
                _candidates(n, method, paths, top, k, trials[n]["gate"], out)
                _regret(n, method, paths, top, panels, out)
