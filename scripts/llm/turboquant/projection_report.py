# SPDX-License-Identifier: BSD-3-Clause
"""Paired GPU ablation of attention and projected-output allocation objectives."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from dp_placement_report import DOCS, MODELS, TARGETS, _export
from dp_sweep_search import _simulate
from kv_plot_utils import rows
from scipy.stats import spearmanr

EXPERIMENTS = Path(__file__).resolve().parent / "experiments"
PRIOR = EXPERIMENTS / "dp_placement_gpu"
METHODS = ("attention", "projection")
SPLITS = ("validation", "test")
TIERS = {(4, 2): "L", (4, 4): "M", (8, 4): "H"}
CTF = "coarse_to_fine"
DRAWS = np.random.default_rng(42).integers(0, DOCS, (20_000, DOCS))


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _errors(data: list[dict], layers: int) -> dict:
    """Verify the pooled denominators, then allow cross-scoring either mask."""
    expected = {(i, pair) for i in range(layers) for pair in TIERS}
    errors = {m: {} for m in METHODS}
    energy = {}
    for row in data:
        layer = int(row["layer"])
        key = layer, (int(row["k"]), int(row["v"]))
        if key not in expected:
            raise ValueError(f"Duplicate or unexpected layer and precision {key}")
        expected.remove(key)
        for m in METHODS:
            sse, ref, value = [
                float(row[f"{m}_{k}"]) for k in ("sse", "energy", "error")
            ]
            if (
                not all(math.isfinite(x) and x >= 0 for x in (sse, ref, value))
                or ref == 0
                or energy.setdefault((m, layer), ref) != ref
                or not math.isclose(sse / (ref + 1e-12), value, rel_tol=1e-12)
            ):
                raise ValueError(f"Invalid pooled error {m} {key}")
            errors[m][key] = value
    if expected:
        raise ValueError("Incomplete layer error table")
    return errors


def _score_mask(costs: dict, bits: list) -> float:
    """Use equal weight across layers. Dividing by N preserves the DP ranking."""
    return math.fsum(costs[i, tuple(b)] for i, b in enumerate(bits)) / len(bits)


def _depth_gains(mid: str, costs: dict, n: int) -> list[dict]:
    """Describe where precision helps locally, without changing the DP scores."""
    result = []
    for start in range(0, n, n // 4):
        stop = start + n // 4
        for method in METHODS:
            low, medium, high = (
                100
                * math.fsum(costs[method][i, b] for i in range(start, stop))
                / (stop - start)
                for b in TIERS
            )
            result.append(
                dict(
                    model=mid,
                    method=method,
                    first_layer=start,
                    last_layer=stop - 1,
                    low_pct=low,
                    medium_pct=medium,
                    high_pct=high,
                    low_to_medium_pp=low - medium,
                    medium_to_high_pp=medium - high,
                )
            )
    return result


def _windows(mid: str) -> dict:
    if mid.startswith("qwen"):
        data = read(EXPERIMENTS / "dp_sweep_gpu" / mid / "windows.json")
    else:
        data = read(EXPERIMENTS / "llama_radius_gpu" / "data_manifest.json")["windows"]
    result = {s: {r["file"]: r for r in data[s]} for s in SPLITS}
    if (
        any(len(result[s]) != DOCS for s in SPLITS)
        or len(
            {
                row["tokens_sha256"]
                for split in result.values()
                for row in split.values()
            }
        )
        != 2 * DOCS
    ):
        raise ValueError(f"Missing or overlapping windows for {mid}")
    return result


def _verify_loss(row: dict, doc: dict, config: str) -> float:
    value = float(row["nll_sum"])
    if (
        row["tokens_sha256"] != doc["tokens_sha256"]
        or row["config_hash"] != config
        or int(row["scored_tokens"]) != TARGETS
        or not math.isfinite(value)
        or value < 0
        or not math.isclose(value / TARGETS, float(row["mean_nll"]), rel_tol=1e-12)
        or not math.isclose(value / TARGETS, math.log(float(row["ppl"])), rel_tol=1e-12)
    ):
        raise ValueError(f"Invalid loss or unmatched window for {doc['file']}")
    return value


def _losses(mid: str, plans: dict, windows: dict, data: list[dict]) -> dict:
    """Read one token-loss sum per split, mask, method and matched document."""
    expected = {
        (m, name, s, f)
        for m in METHODS
        for name in plans[m]
        for s in SPLITS
        for f in windows[s]
    }
    losses = {}
    seen = {}
    for row in data:
        key = m, name, split, f = tuple(
            row[k] for k in ("method", "plan", "split", "file")
        )
        if row["model"] != mid or key not in expected:
            raise ValueError(f"Unexpected or duplicate document loss {mid} {key}")
        expected.remove(key)
        mask = plans[m][name]["config_hash"]
        value = _verify_loss(row, windows[split][f], mask)
        if seen.setdefault((mask, split, f), value) != value:
            raise ValueError(f"Same mask, different NLL for {mid} {key}")
        losses.setdefault((m, name, split), {})[f] = value
    if expected:
        raise ValueError(f"Incomplete document losses for {mid}")
    return losses


def _pooled(losses: dict) -> float:
    return math.fsum(losses.values()) / (DOCS * TARGETS)


def _controls(mid: str, archive: dict, windows: dict, losses: dict) -> dict:
    """Require the archived baseline and H=0 test results before comparing."""
    prior = archive["plans"]
    baseline = archive["search"]["winner"]
    values = {m: {} for m in ("boundary", "ctf")}
    for row in rows(PRIOR / "document_nll.csv"):
        m, f = row["method"], row["file"]
        if row["model"] == mid and m in values:
            if f in values[m]:
                raise ValueError(f"Duplicate archived document for {mid}/{m}/{f}")
            values[m][f] = _verify_loss(
                row, windows["test"][f], prior[m]["config_hash"]
            )
    if (
        set(values["boundary"]) != set(windows["test"])
        or values["ctf"] != losses["attention", baseline, "test"]
    ):
        raise ValueError(f"Archived document mismatch for {mid}")
    for m, scores in values.items():
        (summary,) = [
            r
            for r in rows(PRIOR / "summary.csv")
            if r["model"] == mid and r["method"] == m
        ]
        mean = _pooled(scores)
        if (
            summary["config_hash"] != prior[m]["config_hash"]
            or int(summary["cache_bytes"]) != prior[m]["cache_bytes"]
            or float(summary["mean_nll"]) != mean
            or float(summary["ppl"]) != math.exp(mean)
        ):
            raise ValueError(f"Archived summary mismatch for {mid}/{m}")
    h00 = losses["attention", "h00", "test"]
    (ref,) = [r for r in rows(PRIOR / "k4v4_vs_ctf.csv") if r["model"] == mid]
    if float(ref["k4v4_nll"]) != _pooled(h00) or float(ref["k4v4_ppl"]) != math.exp(
        _pooled(h00)
    ):
        raise ValueError(f"Archived K4/V4 mismatch for {mid}")
    return {"k4v4": h00, "boundary": values["boundary"]}


def _selection(plans: dict, losses: dict, saved: dict, archive: dict) -> dict:
    searches = {}
    for m in METHODS:
        scores = {h: _pooled(losses[m, h, "validation"]) for h in plans[m]}
        run = {kind: _simulate(kind, scores) for kind in (CTF, "exhaustive")}
        if any(saved[m][kind] != values for kind, values in run.items()):
            raise ValueError(f"Replayed validation selection differs for {m}")
        searches[m] = run
    old = searches["attention"][CTF]
    if (
        any(old[k] != archive["search"][k] for k in old)
        or plans["attention"][old["winner"]] != archive["plans"]["ctf"]
    ):
        raise ValueError("Historical Attention + CTF result changed")
    return searches


def _union(mid: str, plans: dict, costs: dict, losses: dict) -> list[dict]:
    """Give identical placements a single vote in both objective rankings."""
    result = {}
    masks = {}
    for m in METHODS:
        for name, plan in sorted(plans[m].items()):
            bits, token = plan["bits"], plan["config_hash"]
            key = "".join(TIERS[tuple(p)] for p in bits)
            if masks.setdefault(token, key) != key:
                raise ValueError("One config hash identifies different masks")
            item = dict(
                model=mid,
                h=int(name[1:]),
                config_hash=token,
                mask=key,
                **{
                    f"{metric}_error": _score_mask(costs[metric], bits)
                    for metric in METHODS
                },
                **{f"{s}_nll": _pooled(losses[m, name, s]) for s in SPLITS},
            )
            if key in result:
                if any(result[key][k] != v for k, v in item.items()):
                    raise ValueError("Inconsistent scores or hashes on shared mask")
                result[key]["origin"] = "both"
            else:
                result[key] = dict(item, origin=m)
    return sorted(result.values(), key=lambda item: (item["h"], item["origin"]))


def _correlations(mid: str, candidates: list[dict]) -> list[dict]:
    """Rank both objectives on each cohort, separating search and test labels."""
    output = []
    for cohort in (*METHODS, "union"):
        group = [
            r
            for r in candidates
            if cohort == "union" or r["origin"] in (cohort, "both")
        ]
        for split in SPLITS:
            nll = [r[f"{split}_nll"] for r in group]
            coeffs = {}
            for m in METHODS:
                error = [r[f"{m}_error"] for r in group]
                coeffs[m] = (
                    float(spearmanr(error, nll).statistic)
                    if min(len(set(nll)), len(set(error))) > 1
                    else None
                )
            output.append(
                dict(
                    model=mid,
                    cohort=cohort,
                    split=split,
                    candidates=len(group),
                    attention_rho=coeffs["attention"],
                    projection_rho=coeffs["projection"],
                    delta_rho=(coeffs["projection"] - coeffs["attention"])
                    if None not in coeffs.values()
                    else None,
                )
            )
    return output


def _compare(
    result: dict,
    mid: str,
    split: str,
    docs: dict,
    a: dict,
    b: dict,
    control: str,
    h_a: int | None,
    h_b: int,
    comparison: str,
) -> dict:
    """Negative ΔNLL and positive relative PPL reduction favor projected output."""
    pair = dict(
        model=mid,
        comparison=comparison,
        split=split,
        control=control,
        control_h=h_a,
        projection_h=h_b,
    )
    items = []
    for f, doc in sorted(docs.items()):
        x, y = a[f] / TARGETS, b[f] / TARGETS
        items.append(
            dict(
                **pair,
                file=f,
                title=doc["title"].strip("= "),
                tokens_sha256=doc["tokens_sha256"],
                scored_tokens=TARGETS,
                control_nll=x,
                projection_nll=y,
                delta_nll=y - x,
                ppl_reduction_pct=-100 * math.expm1(y - x),
            )
        )
    result["document_delta"].extend(items)
    delta = np.array([r["delta_nll"] for r in items])
    low, high = np.percentile(delta[DRAWS].mean(axis=1), [2.5, 97.5])
    diff = _pooled(b) - _pooled(a)
    row = dict(
        **pair,
        delta_nll=diff,
        lower_95=low,
        upper_95=high,
        ppl_reduction_pct=-100 * math.expm1(diff),
        ppl_reduction_lower_95_pct=-100 * math.expm1(high),
        ppl_reduction_upper_95_pct=-100 * math.expm1(low),
        better_docs=int((delta < 0).sum()),
        equal_docs=int((delta == 0).sum()),
        worse_docs=int((delta > 0).sum()),
    )
    result["paired"].append(row)
    return row


def _budgets(
    result: dict, mid: str, plans: dict, windows: dict, losses: dict, costs: dict
) -> None:
    for name, control in sorted(plans["attention"].items()):
        h = int(name[1:])
        n = len(control["bits"])
        masks = {m: plans[m][name]["bits"] for m in METHODS}
        changed = []
        for layer, (x, y) in enumerate(zip(*masks.values(), strict=True)):
            if x != y:
                changed.append(layer)
            result["placements"].append(
                dict(
                    model=mid,
                    h=h,
                    layer=layer,
                    attention=TIERS[tuple(x)],
                    projection=TIERS[tuple(y)],
                    changed=int(x != y),
                )
            )
        row = dict(
            model=mid,
            h=h,
            medium=n - 3 * h,
            low=2 * h,
            k_mean=control["k_mean"],
            v_mean=control["v_mean"],
            cache_bytes=control["cache_bytes"],
            changed_layers=len(changed),
            layer_ids=" ".join(map(str, changed)),
        )
        for m in METHODS:
            mask = plans[m][name]
            row[f"{m}_mask"] = "".join(TIERS[tuple(b)] for b in mask["bits"])
            row[f"{m}_hash"] = mask["config_hash"]
            row[f"{m}_error"] = _score_mask(costs[m], mask["bits"])
        for s in SPLITS:
            for m in METHODS:
                nll = _pooled(losses[m, name, s])
                row[f"{m}_{s}_nll"] = nll
                row[f"{m}_{s}_ppl"] = math.exp(nll)
            contrast = _compare(
                result,
                mid,
                s,
                windows[s],
                losses["attention", name, s],
                losses["projection", name, s],
                "attention",
                h,
                h,
                "same_h",
            )
            row[f"{s}_delta_nll"] = contrast["delta_nll"]
            row[f"{s}_ppl_reduction_pct"] = contrast["ppl_reduction_pct"]
        result["budgets"].append(row)


def _final(
    result: dict,
    mid: str,
    plans: dict,
    windows: dict,
    losses: dict,
    controls: dict,
    searches: dict,
) -> None:
    names = {m: searches[m][CTF]["winner"] for m in METHODS}
    a, b = (names[m] for m in METHODS)
    ha, hb = int(a[1:]), int(b[1:])
    row = dict(
        model=mid,
        documents=DOCS,
        scored_tokens=DOCS * TARGETS,
        cache_bytes=plans["attention"][a]["cache_bytes"],
    )
    for ctrl, values in controls.items():
        row[f"{ctrl}_nll"] = _pooled(values)
        row[f"{ctrl}_ppl"] = math.exp(_pooled(values))
        _compare(
            result,
            mid,
            "test",
            windows["test"],
            values,
            losses["projection", b, "test"],
            ctrl,
            0 if ctrl == "k4v4" else None,
            hb,
            "ctf",
        )
    for m, name in names.items():
        mask = plans[m][name]
        ctf = searches[m][CTF]
        best = searches[m]["exhaustive"]
        e = min(result["budgets"], key=lambda item: (item[f"{m}_error"], item["h"]))
        result["search"].append(
            dict(
                model=mid,
                method=m,
                candidates=len(plans[m]),
                queries=ctf["count"],
                saved_queries_pct=100 * (1 - ctf["count"] / len(plans[m])),
                visited=" ".join(ctf["visited"]),
                error_min_h=e["h"],
                ctf_h=int(name[1:]),
                exhaustive_h=int(best["winner"][1:]),
                hit=int(name == best["winner"]),
                ctf_validation_nll=ctf["mean_nll"],
                exhaustive_validation_nll=best["mean_nll"],
                regret=ctf["mean_nll"] - best["mean_nll"],
            )
        )
        row[f"{m}_h"] = int(name[1:])
        for key in ("k_mean", "v_mean", "config_hash"):
            row[f"{m}_{key}"] = mask[key]
        row[f"{m}_validation_nll"] = ctf["mean_nll"]
        row[f"{m}_nll"] = _pooled(losses[m, name, "test"])
        row[f"{m}_ppl"] = math.exp(row[f"{m}_nll"])
    for s in SPLITS:
        contrast = _compare(
            result,
            mid,
            s,
            windows[s],
            losses["attention", a, s],
            losses["projection", b, s],
            "attention",
            ha,
            hb,
            "ctf",
        )
        if s == "test":
            for k in (
                "delta_nll",
                "lower_95",
                "upper_95",
                "ppl_reduction_pct",
                "better_docs",
                "worse_docs",
                "equal_docs",
            ):
                row[k] = contrast[k]
    result["summary"].append(row)


def collect(root: Path, mid: str) -> dict[str, list[dict]]:
    src = root / mid
    archive = read(PRIOR / "manifest.json")[mid]
    n = len(archive["plans"]["ctf"]["bits"])
    plans = read(src / "plans.json")
    expected = {f"h{h:02d}" for h in range(n // 3 + 1)}
    if (
        set(plans) != set(METHODS)
        or plans["attention"]["h00"] != plans["projection"]["h00"]
    ):
        raise ValueError(f"Unexpected objectives or H=0 mismatch for {mid}")
    for m in METHODS:
        if set(plans[m]) != expected:
            raise ValueError(f"Incomplete budget grid for {mid}")
        for name, plan in plans[m].items():
            bits = plan["bits"]
            h = int(name[1:])
            if (
                len(bits) != n
                or bits.count([8, 4]) != h
                or bits.count([4, 4]) != n - 3 * h
                or bits.count([4, 2]) != 2 * h
                or not math.isclose(plan["k_mean"], 4 + 4 * h / n)
                or not math.isclose(plan["v_mean"], 4 - 4 * h / n)
                or plan["cache_bytes"] != archive["plans"]["ctf"]["cache_bytes"]
            ):
                raise ValueError(f"Invalid allocation for {mid} {name}")
    costs = _errors(rows(src / "errors.csv"), n)
    windows = _windows(mid)
    losses = _losses(mid, plans, windows, rows(src / "document_nll.csv"))
    controls = _controls(mid, archive, windows, losses)
    searches = _selection(plans, losses, read(src / "selection.json"), archive)
    result = {
        k: []
        for k in (
            "summary",
            "search",
            "paired",
            "document_delta",
            "budgets",
            "placements",
        )
    }
    result["union"] = _union(mid, plans, costs, losses)
    result["spearman"] = _correlations(mid, result["union"])
    result["depth_gains"] = _depth_gains(mid, costs, n)
    _budgets(result, mid, plans, windows, losses, costs)
    _final(result, mid, plans, windows, losses, controls, searches)
    return result


def publish(root: Path, output: Path) -> None:
    results = [collect(root, m) for m in MODELS]
    output.mkdir(parents=True, exist_ok=True)
    for key in results[0]:
        _export(output / (key + ".csv"), [row for data in results for row in data[key]])
    for mid, data in zip(MODELS, results, strict=True):
        (output / mid).mkdir(parents=True, exist_ok=True)
        _export(output / mid / "budgets.csv", data["budgets"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish(args.root, args.output)
