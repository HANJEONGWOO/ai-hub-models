# SPDX-License-Identifier: BSD-3-Clause
"""Build DCKV Phase 1 CSVs and plots on CPU from authenticated score archives."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from boks_archive import Replay
from boks_bootstrap import RESAMPLES, SEED, _seed_mean
from boks_report import coordinates
from boks_search import RANDOM
from compare_cross_model_budgets import digest
from cross_model_plans import _freeze_json
from dckv_analysis import analyze
from dckv_archive import copy_scores, replay
from dckv_figures import plot
from dckv_gpu import OUT, ROOT
from dckv_search import EXPECTED, METHODS, SPLITS
from dckv_validation import diagnose
from dp_placement_report import _export
from refinement_data import publish


def paired(mid: str, split: str, values: dict, out: dict) -> None:
    """Bootstrap entire aligned documents, including the same three seeds per draw."""
    n = len(values["A"])
    draws = np.random.default_rng(SEED).integers(n, size=(RESAMPLES, n))
    nll = {m: np.r_[x.mean(), x[draws].mean(axis=1)] for m, x in values.items()}
    ppl = {m: np.exp(x) for m, x in nll.items()}
    doc = dict(values)
    for a in (doc, nll, ppl):
        a["B"] = _seed_mean(a)
    comparisons = [(m, "A") for m in doc if m != "A"] + [
        ("I", m) for m in doc if m not in ("A", "I")
    ]
    for m, ref in comparisons:
        diff = doc[m] - doc[ref]
        row = dict(
            model=mid,
            split=split,
            method=m,
            reference=ref,
            documents=n,
            wins=int((diff < 0).sum()),
            losses=int((diff > 0).sum()),
            ties=int((diff == 0).sum()),
            seed=SEED,
            resamples=RESAMPLES,
        )
        for label, metric in (("nll", nll), ("ppl", ppl)):
            delta = metric[m] - metric[ref]
            for key, x in (
                ("delta", delta),
                ("improvement_pct", -100 * delta / metric[ref]),
            ):
                name = label + "_" + key
                lo, hi = np.percentile(x[1:], [2.5, 97.5])
                row.update({name: x[0], name + "_lo": lo, name + "_hi": hi})
        out["paired"].append(row)


def accuracy(r: Replay, winners: dict, docs: dict, out: dict) -> None:
    for split in ("validation", *SPLITS):
        vals = {m: docs[split][winners[m]] for m in METHODS}
        base = float(vals["A"].mean())
        if split != "validation":
            paired(r.model, split, vals, out)
        for m in (*METHODS, "B"):
            pick = RANDOM if m == "B" else (m,)
            info = coordinates(r, winners[pick[0]])
            if m == "B":
                for k in (
                    "code",
                    "groups",
                    "H",
                    "M",
                    "L",
                    "k_bits",
                    "v_bits",
                    "mask",
                    "config_hash",
                ):
                    info[k] = None
            scores = np.array([vals[k].mean() for k in pick])
            nll, ppl = scores.mean(), np.exp(scores).mean()
            out["summary"].append(
                dict(
                    model=r.model,
                    split=split,
                    method=m,
                    documents=len(vals["A"]),
                    targets_per_seed=1023 * len(vals["A"]),
                    seeds=len(pick),
                    nll=nll,
                    ppl=ppl,
                    nll_sd=scores.std(ddof=1) if m == "B" else None,
                    ppl_sd=np.exp(scores).std(ddof=1) if m == "B" else None,
                    nll_improvement_pct=100 * (1 - nll / base),
                    ppl_improvement_pct=100 * (1 - ppl / np.exp(base)),
                    **info,
                )
            )
            series = _seed_mean(vals) if m == "B" else vals[m]
            for i, x in enumerate(series):
                out["document_delta"].append(
                    dict(
                        model=r.model,
                        split=split,
                        method=m,
                        file=r.docs[split][i]["file"],
                        nll=x,
                        delta_vs_a=x - vals["A"][i],
                        delta_vs_i=x - vals["I"][i],
                    )
                )


def documents(r: Replay, out: dict) -> dict:
    docs = {}
    for s in ("calibration", "validation", *SPLITS):
        docs[s] = {}
        for code, tokens in sorted(r.data[s].items()):
            docs[s][code] = tokens.mean(axis=1, dtype=np.float64)
            for idx, (d, x) in enumerate(zip(r.docs[s], tokens, strict=True)):
                mean = docs[s][code][idx]
                out["document_nll"].append(
                    dict(
                        model=r.model,
                        split=s,
                        code=code,
                        config_hash=r.cache[str(code)]["config_hash"],
                        batch=r.origin[s, code],
                        **{
                            k: d[k]
                            for k in (
                                "file",
                                "title",
                                "offset",
                                "document_sha256",
                                "tokens_sha256",
                            )
                        },
                        scored_tokens=len(x),
                        nll_sum=x.sum(dtype=np.float64),
                        nll=mean,
                        ppl=math.exp(mean),
                    )
                )
    return docs


def ledger(r: Replay, base: dict, p: dict, win: dict, out: dict) -> None:
    """Record non-additive per-method attribution and additive physical totals."""
    lookup = {b["batch"]: b for b in r.batches}
    out["batches"].extend(r.batches)
    for s in ("calibration", "validation", *SPLITS):
        physical = [b for b in r.batches if b["split"] == s]
        if s == "calibration":
            req = {**base["order"], **dict.fromkeys(("G", "H", "I"), p["measure"])}
        elif s == "validation":
            req = {**base["shortlist"], **p["shortlist"]}
        else:
            req = {m: [win[m]] for m in METHODS}
        union = set().union(*req.values())
        old = {c for c in union if r.origin[s, c].startswith("prior/")}
        if set(r.data[s]) != union or len(union) - len(old) != sum(
            b["masks"] for b in physical
        ):
            raise ValueError("Unaccounted score or duplicate execution")
        newly_requested = set().union(*(req[m] for m in ("G", "H", "I")))
        out["totals"].append(
            dict(
                model=r.model,
                split=s,
                requested=sum(map(len, req.values())),
                distinct=len(union),
                reused=len(old),
                dckv_distinct=len(newly_requested),
                dckv_reused=len(newly_requested & old),
                new_masks=len(union - old),
                jobs=len(physical),
                gpu_documents=sum(b["forwards"] for b in physical),
                seconds=sum(b["seconds"] for b in physical),
                peak_bytes=max((b["peak_bytes"] for b in physical), default=0),
                reserved_bytes=max((b["reserved_bytes"] for b in physical), default=0),
            )
        )
        for m in METHODS:
            codes = req[m]
            measured = [lookup[r.origin[s, c]] for c in codes if c not in old]
            out["search_cost"].append(
                dict(
                    model=r.model,
                    method=m,
                    split=s,
                    logical=len(codes),
                    reused=len(set(codes) & old),
                    new_including_shared=len(measured),
                    gpu_documents_including_shared=len(measured) * len(r.docs[s]),
                    prorated_seconds_including_shared=sum(
                        b["seconds"] / b["masks"] for b in measured
                    ),
                    shared_peak_bytes=max(
                        (b["peak_bytes"] for b in measured), default=0
                    ),
                    kv_bytes=r.cache["0"]["cache_bytes"],
                    codes=" ".join(map(str, codes)),
                    reused_codes=" ".join(str(c) for c in codes if c in old),
                    batches=" ".join(dict.fromkeys(b["batch"] for b in measured)),
                )
            )


def tables(r: Replay, base: dict, p: dict, out: dict) -> None:
    win = {**base["winner"], **p["winner"]}
    docs = documents(r, out)
    accuracy(r, win, docs, out)
    ledger(r, base, p, win, out)
    cal = docs["calibration"]
    val = docs["validation"]

    def old(s: str) -> set[int]:
        return {c for c in r.data[s] if r.origin[s, c].startswith("prior/")}

    analyze(r.model, cal, old("calibration"), p["early"], out)
    means = {c: float(a.mean()) for c, a in cal.items()}
    diagnose(r.model, p, means, val, old("validation"), out)
    for c in range(256):
        a = c & p["mask"]
        out["predictions"].append(
            dict(
                model=r.model,
                **coordinates(r, c),
                early=a,
                late=c ^ a,
                calibration_input=c in p["measure"],
                source="measured" if c in p["measure"] else "predicted",
                predicted_nll=p["predicted"][c],
                rank=p["ranks"].index(c) + 1,
                actual_nll=means.get(c),
                actual_batch=r.origin.get(("calibration", c)),
                late_effect=p["effect"][c],
                anchor=a in p["anchors"],
                corrected_nll=p["validation"][c],
                validation_nll=float(val[c].mean()) if c in val else None,
                extra=c == p["extra"],
                selected=" ".join(m for m in METHODS if win[m] == c),
            )
        )


def report(root: Path, dst: Path) -> None:
    dst.mkdir(exist_ok=True, parents=True)
    out = defaultdict(list)
    checkpoints = {}
    for mid in EXPECTED:
        r, base, p = replay(root, mid)
        tables(r, base, p, out)
        copy_scores(r, dst)
        checkpoints[mid] = digest(r.folder / "complete.json")
    publish(
        dst / "data" / "manifest.json", (root / "data" / "manifest.json").read_bytes()
    )
    for key, rows in out.items():
        _export(dst / (key + ".csv"), rows)
    plot(dst, out)
    files = [k + ".csv" for k in out] + [
        "data/manifest.json",
        "ppl.png",
        "scatter.png",
        "depth.png",
        "recalibration.png",
    ]
    _freeze_json(
        dst / "outputs.json",
        dict(archive=checkpoints, files={f: digest(dst / f) for f in files}),
    )
    for row in out["summary"]:
        if row["split"] == "new":
            print(row["model"], row["method"], row["code"], round(row["ppl"], 5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    report(args.root, args.out)
