# SPDX-License-Identifier: BSD-3-Clause
"""Compare four KV allocation objectives on paired documents and shared masks."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from dp_placement_report import DOCS, MODELS, TARGETS, _export
from dp_sweep_search import _simulate
from kv_plot_utils import rows
from projection_report import (
    CTF,
    DRAWS,
    EXPERIMENTS,
    SPLITS,
    TIERS,
    _errors,
    _pooled,
    _verify_loss,
    _windows,
    read,
)
from scipy.stats import spearmanr

PRIOR = EXPERIMENTS / "output_projection_gpu"
METHODS = ("A", "B", "C", "D")
PAIRS = (("A", "B"), ("B", "C"), ("B", "D"), ("C", "D"), ("A", "D"))


def _edges(records: list[dict], n: int) -> dict:
    """Validate a tree with signed interaction matrices in canonical (i,j) order."""
    edges = {}
    neighbors = [set() for _ in range(n)]
    for row in records:
        i, j = row["i"], row["j"]
        matrix = np.asarray(row["matrix"], dtype=np.float64)
        if (
            not 0 <= i < j < n
            or (i, j) in edges
            or matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or matrix[1].any()
            or matrix[:, 1].any()
        ):
            raise ValueError(f"Invalid interaction matrix for edge {(i, j)}")
        edges[i, j] = matrix
        neighbors[i].add(j)
        neighbors[j].add(i)
    seen, stack = {0}, [0]
    while stack:
        new = neighbors[stack.pop()] - seen
        seen.update(new)
        stack.extend(new)
    if len(edges) != n - 1 or len(seen) != n:
        raise ValueError("Interactions do not form a spanning tree")
    return edges


def _costs(mid: str, n: int, raw: dict) -> dict:
    attention = _errors(rows(PRIOR / mid / "errors.csv"), n)["attention"]
    unary = np.asarray(raw["unary"], dtype=np.float64)
    f0 = float(raw["f0"])
    if (
        not math.isfinite(f0)
        or f0 <= 0
        or unary.shape != (n, 3)
        or not np.isfinite(unary).all()
        or unary[:, 1].any()
    ):
        raise ValueError(f"Invalid single-layer NLLs for {mid}")
    adjacent, tree = (_edges(raw[k], n) for k in ("adjacent", "tree"))
    if any(j != i + 1 for i, j in adjacent) or any(
        not np.array_equal(adjacent[edge], tree[edge])
        for edge in adjacent.keys() & tree.keys()
    ):
        raise ValueError("Incorrect chain or inconsistent shared interactions")
    return dict(attention=attention, unary=unary, f0=f0, adjacent=adjacent, tree=tree)


def _interaction_stats(mid: str, costs: dict) -> list[dict]:
    """Count each measured H/L cell once per cohort. M rows/columns are structural zeros."""
    chain, tree = costs["adjacent"], costs["tree"]
    groups = {
        "adjacent": chain,
        "tree": tree,
        "tree_adjacent": {e: t for e, t in tree.items() if e in chain},
        "tree_non_adjacent": {e: t for e, t in tree.items() if e not in chain},
    }
    output = []
    for group, edges in groups.items():
        data = np.array([mat[::2, ::2] for mat in edges.values()]).ravel()
        mag = np.abs(data)
        output.append(
            dict(
                model=mid,
                group=group,
                edges=len(edges),
                cells=data.size,
                positive=int((data > 0).sum()),
                zero=int((data == 0).sum()),
                negative=int((data < 0).sum()),
                negative_fraction=float((data < 0).mean()) if data.size else None,
                mean=float(data.mean()) if data.size else None,
                mean_abs=float(mag.mean()) if data.size else None,
                median_abs=float(np.median(mag)) if data.size else None,
                max_abs=float(mag.max()) if data.size else None,
            )
        )
    return output


def _scores(costs: dict, bits: list) -> dict:
    """Cross-score one placement under all four objectives. B-D predict a change in NLL."""
    states = ["LMH".index(TIERS[tuple(p)]) for p in bits]
    local = math.fsum(costs["attention"][i, tuple(p)] for i, p in enumerate(bits))
    unary = [costs["unary"][i, s] for i, s in enumerate(states)]
    result = dict(A=local, B=math.fsum(unary))
    for m, key in (("C", "adjacent"), ("D", "tree")):
        interactions = (mat[states[i], states[j]] for (i, j), mat in costs[key].items())
        result[m] = math.fsum([*unary, *interactions])
    return result


def _check_plans(plans: dict, baseline: dict) -> int:
    n = len(baseline["h00"]["bits"])
    keys = {f"h{h:02d}" for h in range(n // 3 + 1)}
    if set(plans) != set(METHODS) or plans["A"] != baseline:
        raise ValueError("Missing methods or changed attention DP masks")
    for method, grid in plans.items():
        if set(grid) != keys or grid["h00"] != baseline["h00"]:
            raise ValueError(f"Incomplete grid or changed H=0 control for {method}")
        for name, plan in grid.items():
            bits, h = plan["bits"], int(name[1:])
            if (
                len(bits) != n
                or [bits.count(list(p)) for p in TIERS] != [2 * h, n - 3 * h, h]
                or plan["k8_layers"] != [i for i, (k, _) in enumerate(bits) if k == 8]
                or plan["v4_layers"] != [i for i, (_, v) in enumerate(bits) if v == 4]
                or plan["cache_bytes"] != n * 8 * 132 * 1024
                or not math.isclose(plan["k_mean"], 4 + 4 * h / n)
                or not math.isclose(plan["v_mean"], 4 - 4 * h / n)
            ):
                raise ValueError(f"Invalid KV budget for {method}/{name}")
    return n


def _losses(mid: str, plans: dict, windows: dict, data: list[dict]) -> dict:
    """Require exactly one paired score per allocation, split and document."""
    expected = {
        (m, name, split, f)
        for m, grid in plans.items()
        for name in grid
        for split in SPLITS
        for f in windows[split]
    }
    scores, seen = {}, {}
    for row in data:
        key = row["method"], row["plan"], row["split"], row["file"]
        if row["model"] != mid or key not in expected:
            raise ValueError(f"Unexpected or duplicate score at {mid}/{key}")
        expected.remove(key)
        m, name, split, f = key
        config = plans[m][name]["config_hash"]
        value = _verify_loss(row, windows[split][f], config)
        if seen.setdefault((config, split, f), value) != value:
            raise ValueError(f"Changed NLL for identical mask at {mid}/{key}")
        scores.setdefault((m, name, split), {})[f] = value
    if expected:
        raise ValueError(f"Incomplete scores for {mid}")
    return scores


def _selection(mid: str, plans: dict, losses: dict, saved: dict) -> dict:
    """Replay CTF and exhaustive search using only pooled validation losses."""
    searches = {}
    for m in METHODS:
        grid = {name: _pooled(losses[m, name, "validation"]) for name in plans[m]}
        searches[m] = {k: _simulate(k, grid) for k in (CTF, "exhaustive")}
    if searches != saved:
        raise ValueError("Replayed validation selection differs from frozen search")
    if searches["A"] != read(PRIOR / mid / "selection.json")["attention"]:
        raise ValueError("Attention DP validation trace changed")
    return searches


def _grid(mid: str, plans: dict, losses: dict, costs: dict) -> tuple[list, list]:
    """Report long-form curves and a single cross-scored record per distinct mask."""
    budgets, unique, by_hash = [], {}, {}
    for name in sorted(plans["A"]):
        h = int(name[1:])
        candidates = {}
        for m in METHODS:
            plan = plans[m][name]
            bits, sha = plan["bits"], plan["config_hash"]
            mask = "".join(TIERS[tuple(b)] for b in bits)
            if not sha or by_hash.setdefault(sha, mask) != mask:
                raise ValueError(
                    "One configuration hash represents multiple placements"
                )
            scores = _scores(costs, bits)
            candidates[m] = scores
            shared = dict(model=mid, h=h, mask=mask, config_hash=sha)
            metrics = {}
            for split in SPLITS:
                loss = _pooled(losses[m, name, split])
                metrics[f"{split}_nll"] = loss
                metrics[f"{split}_ppl"] = math.exp(loss)
            budgets.append(
                dict(
                    **shared,
                    method=m,
                    medium=len(bits) - 3 * h,
                    low=2 * h,
                    k_mean=plan["k_mean"],
                    v_mean=plan["v_mean"],
                    cache_bytes=plan["cache_bytes"],
                    cost=scores[m],
                    predicted_nll=None if m == "A" else costs["f0"] + scores[m],
                    **metrics,
                )
            )
            record = dict(
                **shared, **{f"{k}_cost": v for k, v in scores.items()}, **metrics
            )
            if mask not in unique:
                unique[mask] = dict(**record, origin=m)
            else:
                if any(unique[mask][k] != v for k, v in record.items()):
                    raise ValueError("Mismatched score or hash for identical mask")
                unique[mask]["origin"] += m
        for m in METHODS:
            if candidates[m][m] > min(s[m] for s in candidates.values()) + 1e-12:
                raise ValueError(f"Suboptimal placement for {mid}/{m}/{name}")
    return budgets, list(unique.values())


def _correlations(mid: str, union: list[dict]) -> list[dict]:
    result = []
    for m in METHODS:
        for cohort in ("own", "union"):
            group = [x for x in union if cohort == "union" or m in x["origin"]]
            costs = [x[f"{m}_cost"] for x in group]
            for split in SPLITS:
                actual = [x[f"{split}_nll"] for x in group]
                result.append(
                    dict(
                        model=mid,
                        method=m,
                        cohort=cohort,
                        split=split,
                        candidates=len(group),
                        rho=float(spearmanr(costs, actual).statistic)
                        if min(len(set(costs)), len(set(actual))) > 1
                        else None,
                    )
                )
    return result


def _pair(
    result: dict,
    mid: str,
    comparison: str,
    split: str,
    docs: dict,
    left: dict,
    right: dict,
    losses: dict,
) -> dict:
    """Pair by document, holding both allocations fixed in the bootstrap."""
    changed = [
        i
        for i, (a, b) in enumerate(zip(left["mask"], right["mask"], strict=True))
        if a != b
    ]
    a, b = left["method"], right["method"]
    ha, hb = left["h"], right["h"]
    x = losses[a, f"h{ha:02d}", split]
    y = losses[b, f"h{hb:02d}", split]
    key = dict(
        model=mid,
        comparison=comparison,
        split=split,
        baseline=a,
        variant=b,
        baseline_h=ha,
        variant_h=hb,
    )
    deltas = []
    for f, doc in sorted(docs.items()):
        start, end = x[f] / TARGETS, y[f] / TARGETS
        deltas.append(end - start)
        result["document_delta"].append(
            dict(
                **key,
                file=f,
                title=doc["title"].strip("= "),
                tokens_sha256=doc["tokens_sha256"],
                scored_tokens=TARGETS,
                baseline_nll=start,
                variant_nll=end,
                delta_nll=end - start,
                ppl_reduction_pct=-100 * math.expm1(end - start),
            )
        )
    delta = np.asarray(deltas)
    lo, hi = np.percentile(delta[DRAWS].mean(axis=1), [2.5, 97.5])
    diff = _pooled(y) - _pooled(x)
    item = dict(
        **key,
        changed_layers=len(changed),
        layer_ids=" ".join(map(str, changed)),
        delta_nll=diff,
        lower_95=lo,
        upper_95=hi,
        ppl_reduction_pct=-100 * math.expm1(diff),
        ppl_reduction_lower_95_pct=-100 * math.expm1(hi),
        ppl_reduction_upper_95_pct=-100 * math.expm1(lo),
        better_docs=int((delta < 0).sum()),
        equal_docs=int((delta == 0).sum()),
        worse_docs=int((delta > 0).sum()),
    )
    result["paired"].append(item)
    return item


def collect(root: Path, mid: str) -> dict[str, list[dict]]:
    src = root / mid
    plans = read(src / "plans.json")
    baseline = read(PRIOR / mid / "plans.json")["attention"]
    n = _check_plans(plans, baseline)
    costs = _costs(mid, n, read(src / "costs.json"))
    windows = _windows(mid)
    losses = _losses(mid, plans, windows, rows(src / "document_nll.csv"))
    for row in rows(PRIOR / mid / "document_nll.csv"):
        if (
            row["method"] == "attention"
            and float(row["nll_sum"])
            != losses["A", row["plan"], row["split"]][row["file"]]
        ):
            raise ValueError("Historical attention DP NLL changed")
    searches = _selection(mid, plans, losses, read(src / "selection.json"))
    budgets, union = _grid(mid, plans, losses, costs)
    result = dict(
        budgets=budgets,
        union=union,
        spearman=_correlations(mid, union),
        interaction_stats=_interaction_stats(mid, costs),
        search=[],
        paired=[],
        document_delta=[],
    )
    with_h = {(r["method"], r["h"]): r for r in budgets}
    summary = dict(
        model=mid,
        documents=DOCS,
        scored_tokens=DOCS * TARGETS,
        cache_bytes=budgets[0]["cache_bytes"],
    )
    selected = {}
    for m in METHODS:
        ctf = searches[m][CTF]
        best = searches[m]["exhaustive"]
        h = int(ctf["winner"][1:])
        selected[m] = with_h[m, h]
        minimum = min(
            (r for r in budgets if r["method"] == m), key=lambda r: (r["cost"], r["h"])
        )
        result["search"].append(
            dict(
                model=mid,
                method=m,
                candidates=len(plans[m]),
                queries=ctf["count"],
                saved_queries_pct=100 * (1 - ctf["count"] / len(plans[m])),
                visited=" ".join(ctf["visited"]),
                cost_min_h=minimum["h"],
                ctf_h=h,
                exhaustive_h=int(best["winner"][1:]),
                hit=int(ctf["winner"] == best["winner"]),
                ctf_validation_nll=ctf["mean_nll"],
                exhaustive_validation_nll=best["mean_nll"],
                regret=ctf["mean_nll"] - best["mean_nll"],
            )
        )
        for field in (
            "h",
            "mask",
            "config_hash",
            "k_mean",
            "v_mean",
            "validation_nll",
            "test_nll",
            "test_ppl",
        ):
            summary[f"{m}_{field}"] = selected[m][field]
    for split in SPLITS:
        for a, b in PAIRS:
            for h in range(len(plans["A"])):
                _pair(
                    result,
                    mid,
                    "same_h",
                    split,
                    windows[split],
                    with_h[a, h],
                    with_h[b, h],
                    losses,
                )
            pair = _pair(
                result,
                mid,
                "ctf",
                split,
                windows[split],
                selected[a],
                selected[b],
                losses,
            )
            if split == "test" and (a, b) == ("A", "D"):
                for k in (
                    "delta_nll",
                    "lower_95",
                    "upper_95",
                    "ppl_reduction_pct",
                    "better_docs",
                    "equal_docs",
                    "worse_docs",
                ):
                    summary[f"D_vs_A_{k}"] = pair[k]
    result["summary"] = [summary]
    return result


def publish(root: Path, output: Path) -> None:
    reports = [collect(root, mid) for mid in MODELS]
    output.mkdir(parents=True, exist_ok=True)
    for key in reports[0]:
        _export(output / (key + ".csv"), [row for t in reports for row in t[key]])
    for mid, report in zip(MODELS, reports, strict=True):
        (output / mid).mkdir(exist_ok=True)
        _export(output / mid / "budgets.csv", report["budgets"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish(args.root, args.output)
