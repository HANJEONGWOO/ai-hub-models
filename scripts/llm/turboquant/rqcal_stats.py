# SPDX-License-Identifier: BSD-3-Clause
"""Select V gains on calibration only and evaluate paired fixed-mask contrasts."""

from __future__ import annotations

import math
from itertools import product

import numpy as np
from scipy.stats import rankdata

LEVELS = (-4, -2, 0, 2, 4)
GRID = tuple(product(LEVELS, repeat=2))
BASE = (0, 0)
METHODS = "ABCDEF"
SPLITS = ("calibration", "validation", "test", "heldout")
CAL_DOCS = 8
WEIGHT = 1 / math.sqrt(CAL_DOCS - 1)
DRAWS, SEED = 20_000, 42
Gain = tuple[int, int]


def _group(rows: list[dict], split: str) -> tuple[list[str], dict]:
    """Index equal-length windows by ID, rejecting duplicates and partial grids."""
    blocks: dict[Gain, dict[str, dict]] = {}
    if not rows or len({r["model"] for r in rows}) != 1:
        raise ValueError("Expected data for one model")
    keys = ("nll", "d1q", "attention", "d0f", "d1f", "d0q")
    gains = set(GRID)
    for r in rows:
        pair = r["alpha"], r["beta"]
        name = r["file"]
        if r["split"] != split or pair not in gains or not name:
            raise ValueError(f"Unexpected split or gain for {split}")
        if name in blocks.setdefault(pair, {}):
            raise ValueError(f"Duplicate {split} window at {pair}")
        if any(not math.isfinite(r[k]) or r[k] < 0 for k in keys):
            raise ValueError(f"Invalid {split} metrics for {pair}")
        blocks[pair][name] = r
    if blocks.keys() != gains:
        raise ValueError(f"Incomplete {split} gain grid")
    files = sorted(blocks[BASE])
    if (len(files) < 32 if split == "heldout" else len(files) != CAL_DOCS) or any(
        sorted(b) != files for b in blocks.values()
    ):
        raise ValueError(f"Missing or unpaired {split} documents")
    return files, {
        pair: {
            k: np.array([blocks[pair][f][k] for f in files], dtype=np.float64)
            for k in keys
        }
        for pair in sorted(blocks)
    }


def _score(blocks: dict) -> dict:
    """Compute per-document effects before reduction. All five scores maximize."""
    baseline = blocks[BASE]["d1q"]
    candidates = {}
    for (a, b), x in blocks.items():
        x["hf"] = x["d0f"] - x["d1f"]
        x["hq"] = x["d0q"] - x["d1q"]
        x["i_rq"] = x["hq"] - x["hf"]
        x["g"] = baseline - x["d1q"]
        if a == 0 and (x["hf"].any() or x["hq"].any()):
            raise ValueError("Nonzero history effect at zero penultimate gain")
        item = {k: float(v.mean()) for k, v in x.items()}
        item.update(
            {k + "_std": float(x[k].std(ddof=0)) for k in ("hf", "hq", "i_rq", "g")}
        )
        up, down = (x["hf"] > 0) & (x["hq"] < 0), (x["hf"] < 0) & (x["hq"] > 0)
        x["reversal"] = up | down
        item.update(
            ppl=math.exp(item["nll"]),
            nll_gain=float((blocks[BASE]["nll"] - x["nll"]).mean()),
            reversal_pct=float(100 * x["reversal"].mean()),
            benefit_to_harm=int(up.sum()),
            harm_to_benefit=int(down.sum()),
            ties=int(((x["hf"] == 0) | (x["hq"] == 0)).sum()),
            score_B=-item["attention"],
            score_C=item["g"],
            score_D=item["g"] - WEIGHT * item["g_std"],
            score_E=item["g"] - WEIGHT * item["hq_std"],
            score_F=item["g"] - WEIGHT * item["i_rq_std"],
        )
        candidates[a, b] = item
    return candidates


def select(cal: list[dict]) -> dict[str, Gain]:
    """Return gains as integer percentages. Break ties by L1 gain then (alpha, beta)."""
    _, blocks = _group(cal, "calibration")
    scores = _score(blocks)
    result = {"A": BASE}
    for method in METHODS[1:]:

        def key(g: Gain, method: str = method) -> tuple:
            return (-scores[g]["score_" + method], abs(g[0]) + abs(g[1]), g)

        result[method] = min(GRID, key=key)
    return result


def _spearman(x: list, y: list) -> float | None:
    """Average ranks on ties. Never report zero for an undefined correlation."""
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def _generalization(mid: str, split: str, cal: dict, scores: dict, out: dict) -> None:
    """Contrast relative improvements to remove split difficulty offsets."""
    rows = []
    for pair, x in scores.items():
        delta = cal[pair]["g"] - x["g"]
        nll_delta = cal[pair]["nll_gain"] - x["nll_gain"]
        rows.append(
            dict(
                model=mid,
                split=split,
                alpha=pair[0],
                beta=pair[1],
                cal_i_rq_std=cal[pair]["i_rq_std"],
                cal_g=cal[pair]["g"],
                g=x["g"],
                g_gap=delta,
                abs_g_gap=abs(delta),
                cal_nll_gain=cal[pair]["nll_gain"],
                nll_gain=x["nll_gain"],
                nll_gain_gap=nll_delta,
                abs_nll_gain_gap=abs(nll_delta),
            )
        )
    out.setdefault("generalization", []).extend(rows)

    def corr(scope: str, left: str, right: str, x: list, y: list) -> None:
        out.setdefault("correlations", []).append(
            dict(
                model=mid,
                split=split,
                scope=scope,
                candidates=len(x),
                calibration=left,
                comparison=right,
                spearman=_spearman(x, y),
            )
        )

    for name in [
        *("score_" + m for m in METHODS[1:]),
        "nll",
        "d1q",
        "attention",
        "i_rq_std",
    ]:
        x = [cal[k][name] for k in GRID]
        for target in dict.fromkeys((name, "nll", "d1q")):
            corr("grid", name, target, x, [scores[k][target] for k in GRID])

    # For alpha=0 all history effects vanish by construction. Also inspect
    # nonzero interventions and comparisons within a fixed magnitude.
    for scope, items in {
        "grid": rows,
        "grid_nonzero_alpha": [r for r in rows if r["alpha"] != 0],
        "grid_abs_alpha_2": [r for r in rows if abs(r["alpha"]) == 2],
        "grid_abs_alpha_4": [r for r in rows if abs(r["alpha"]) == 4],
    }.items():
        for target in ("g_gap", "abs_g_gap", "nll_gain_gap", "abs_nll_gain_gap"):
            corr(
                scope,
                "i_rq_std",
                target,
                [r["cal_i_rq_std"] for r in items],
                [r[target] for r in items],
            )


def _paired(mid: str, split: str, selected: dict, blocks: dict, out: dict) -> None:
    """All paths share the same resampled documents. Deltas are variant minus control."""
    docs = len(blocks[BASE]["nll"])
    draws = np.random.default_rng(SEED).integers(docs, size=(DRAWS, docs))
    for control, variant in [
        *(("A", m) for m in METHODS[1:]),
        *((m, "F") for m in "CDE"),
    ]:
        old, new = blocks[selected[control]], blocks[selected[variant]]
        row = dict(
            model=mid,
            split=split,
            control=control,
            variant=variant,
            documents=docs,
            same_gain=selected[control] == selected[variant],
        )
        for name, key in (("nll", "nll"), ("kl", "d1q")):
            delta = new[key] - old[key]
            samples = delta[draws].mean(1)
            lo, hi = np.percentile(samples, [2.5, 97.5])
            row.update(
                {
                    name + "_delta": float(delta.mean()),
                    name + "_lower95": float(lo),
                    name + "_upper95": float(hi),
                    name + "_improved": int((delta < 0).sum()),
                    name + "_equal": int((delta == 0).sum()),
                    name + "_worse": int((delta > 0).sum()),
                }
            )
        out.setdefault("paired", []).append(row)


def analyze(mid: str, rows: list[dict], out: dict) -> None:
    """Append diagnostics and fixed method results for one matched four-split study."""
    if {r["model"] for r in rows} != {mid} or {r["split"] for r in rows} != set(SPLITS):
        raise ValueError("Unexpected model or split in counterfactual study")
    by_split = {s: [r for r in rows if r["split"] == s] for s in SPLITS}
    selected = select(by_split["calibration"])
    cal = {}
    for split in SPLITS:
        files, blocks = _group(by_split[split], split)
        scores = _score(blocks)
        for (a, b), values in scores.items():
            candidate = dict(model=mid, split=split, alpha=a, beta=b)
            out.setdefault("candidates", []).append(
                dict(**candidate, documents=len(files), **values)
            )
            for i, f in enumerate(files):
                item = {k: v[i].item() for k, v in blocks[a, b].items()}
                out.setdefault("effects", []).append(dict(**candidate, file=f, **item))
        if split == "calibration":
            cal = scores
        else:
            _generalization(mid, split, cal, scores, out)
        _paired(mid, split, selected, blocks, out)

        base = blocks[BASE]
        base_kl = float(base["d1q"].mean())
        for method, (a, b) in selected.items():
            config = dict(model=mid, split=split, method=method, alpha=a, beta=b)
            x = blocks[a, b]
            nll = float(x["nll"].mean())
            kl = float(x["d1q"].mean())
            dnll = x["nll"] - base["nll"]
            dkl = x["d1q"] - base["d1q"]
            out.setdefault("summary", []).append(
                dict(
                    **config,
                    documents=len(files),
                    targets=len(files) * 1023,
                    kl=kl,
                    nll=nll,
                    ppl=math.exp(nll),
                    kl_delta=float(dkl.mean()),
                    nll_delta=float(dnll.mean()),
                    kl_reduction_pct=float(-100 * dkl.mean() / base_kl)
                    if base_kl
                    else None,
                    ppl_reduction_pct=-100 * math.expm1(float(dnll.mean())),
                    calibration_score=cal[a, b].get("score_" + method),
                )
            )
            for i, f in enumerate(files):
                out.setdefault("documents", []).append(
                    dict(
                        **config,
                        file=f,
                        targets=1023,
                        kl=float(x["d1q"][i]),
                        nll=float(x["nll"][i]),
                        ppl=math.exp(float(x["nll"][i])),
                        kl_delta=float(dkl[i]),
                        nll_delta=float(dnll[i]),
                    )
                )
