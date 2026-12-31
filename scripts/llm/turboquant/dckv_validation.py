# SPDX-License-Identifier: BSD-3-Clause
"""Post-selection diagnostics. Unobserved counterfactual NLLs stay missing."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from boks_design import GROUPS
from dckv_analysis import _corr
from dckv_search import adjust


def _loo(mid: str, p: dict, docs: dict[int, np.ndarray], out: dict) -> None:
    """Report both fixed-six and adaptive leave-one-document-out.

    When a different sixth point would be queried and has no saved measurement,
    the adaptive result is unknown. Never substitute a predicted observation.
    """
    for skip in range(8):
        means = {c: float(np.delete(a, skip).mean()) for c, a in docs.items()}
        _, extra = adjust(p, {c: means[c] for c in p["anchors"]})
        for m, codes in p["shortlist"].items():
            winner = min(codes, key=lambda c: (means[c], c))
            todo = [*p["anchors"], extra] if m == "I" else codes
            changed = (
                min(todo, key=lambda c: (means[c], c))
                if set(todo) <= set(means)
                else None
            )
            original = p["winner"][m]
            out["loo"].append(
                dict(
                    model=mid,
                    method=m,
                    omit=skip,
                    original=original,
                    fixed_winner=winner,
                    fixed_match=winner == original,
                    extra=extra if m == "I" else None,
                    original_eligible=original in todo,
                    adaptive_winner=changed,
                    adaptive_match=changed == original if changed is not None else None,
                    fixed_omitted_delta=docs[winner][skip] - docs[0][skip],
                    adaptive_omitted_delta=docs[changed][skip] - docs[0][skip]
                    if changed is not None
                    else None,
                )
            )


def diagnose(
    mid: str,
    p: dict,
    cal: dict[int, float],
    docs: dict[int, np.ndarray],
    old_val: set[int],
    out: dict,
) -> None:
    val = {c: float(a.mean(dtype=np.float64)) for c, a in docs.items()}
    observed = set(val)
    groups = GROUPS[mid]
    for order, i in enumerate(p["early"] + p["late"], 1):
        layers, before, after = groups[i]
        out["groups"].append(
            dict(
                model=mid,
                group=f"G{i + 1}",
                depth=min(layers),
                order=order,
                partition="Early" if i in p["early"] else "Late",
                layers=" ".join(map(str, layers)),
                before=before,
                after=after,
                beta=p["beta"][p["late"].index(i)] if i in p["late"] else None,
            )
        )
    for a, score in zip(p["bases"], p["scores"], strict=True):
        member = a in p["anchors"]
        out["anchors"].append(
            dict(
                model=mid,
                anchor=a,
                score=score,
                best_cal_code=next(c for c in p["ranks"] if c & p["mask"] == a),
                calibration=cal[a],
                selected=member,
                validation=val[a] if member else None,
                correction=val[a] - cal[a] if member else None,
                late_candidate=p["extra"] if a == p["extra"] & p["mask"] else None,
            )
        )
    for m, subset in p["shortlist"].items():
        for c in subset:
            out["validation"].append(
                dict(
                    model=mid,
                    method=m,
                    code=c,
                    anchor=c & p["mask"],
                    prediction=p["predicted"][c],
                    corrected=p["validation"][c] if m == "I" else None,
                    observed=val[c],
                    from_archive=c in old_val,
                    chosen=c == p["winner"][m],
                )
            )
    eligible = sorted(
        c for c in observed if p["validation"][c] is not None and c not in p["anchors"]
    )
    if p["extra"] not in eligible:
        raise ValueError("The corrected sixth candidate was not observed")
    names = ("raw", "centered", "anchor", "corrected")
    rows = []
    for c in eligible:
        a = c & p["mask"]
        row = dict(
            model=mid,
            code=c,
            early=a,
            actual=val[c],
            from_archive=c in old_val,
            raw=p["predicted"][c],
            centered=p["predicted"][c] + (val[0] - cal[0]),
            anchor=val[a],
            corrected=p["validation"][c],
            extra=c == p["extra"],
            validation_delta=val[c] - val[a],
            predicted_delta=p["effect"][c],
            sign_match=(val[c] - val[a]) * p["effect"][c] > 0,
        )
        if not math.isclose(
            row["corrected"], row["raw"] + val[a] - cal[a], abs_tol=2e-14, rel_tol=0
        ):
            raise ValueError("Recalibration identity failed")
        rows.append(row)
    out["recalibration_pairs"].extend(rows)
    for name in names:
        err = np.asarray([r[name] - r["actual"] for r in rows])
        out["recalibration"].append(
            dict(
                model=mid,
                method=name,
                count=len(rows),
                rmse=float(np.sqrt(np.mean(err**2))),
                mae=float(np.mean(np.abs(err))),
                bias=float(err.mean()),
                codes=" ".join(map(str, eligible)),
            )
        )
    common = sorted(observed & cal.keys())
    for scope, cs in (
        ("all_measured", common),
        ("anchors", p["anchors"]),
        ("I_measured", sorted(set(p["shortlist"]["I"]) & cal.keys())),
    ):
        ca = np.asarray([cal[c] for c in cs])
        va = np.asarray([val[c] for c in cs])
        ca_order = sorted(cs, key=lambda c: (cal[c], c))
        va_order = sorted(cs, key=lambda c: (val[c], c))
        out["rank_transfer"].append(
            dict(
                model=mid,
                scope=scope,
                count=len(cs),
                calibration_order=" ".join(map(str, ca_order)),
                validation_order=" ".join(map(str, va_order)),
                **_corr(ca, va),
            )
        )
    # Direct signs across two independent document splits. Keep the predicted
    # late-only comparison above separate from this observed-to-observed check.
    for a, b in combinations(common, 2):
        if (a ^ b) & p["mask"]:
            continue
        dx = cal[b] - cal[a]
        dy = val[b] - val[a]
        out["direction"].append(
            dict(
                model=mid,
                early=a & p["mask"],
                a=a,
                b=b,
                calibration_delta=dx,
                validation_delta=dy,
                match=dx * dy > 0,
                tie=dx * dy == 0,
            )
        )
    _loo(mid, p, docs, out)
