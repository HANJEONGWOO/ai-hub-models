# SPDX-License-Identifier: BSD-3-Clause
"""Publish verified BOKS Phase 1 results and reproducible per-document comparisons."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import boks_design as design
import numpy as np
from boks_archive import Replay
from boks_bootstrap import RESAMPLES, SEED, paired
from boks_figures import plot
from boks_inputs import OUT, ROOT, TARGET
from boks_search import METHODS, RANDOM
from compare_cross_model_budgets import digest
from cross_model_plans import _freeze_json
from dp_placement_report import _export
from refinement_data import publish


def coordinates(r: Replay, code: int) -> dict:
    mask = r.masks[code]
    return dict(
        code=code,
        groups=" ".join(f"G{i + 1}" for i in range(8) if code & (1 << i)),
        H=mask.count("H"),
        M=mask.count("M"),
        L=mask.count("L"),
        k_bits=4 + 4 * mask.count("H") / len(mask),
        v_bits=4 - 2 * mask.count("L") / len(mask),
        **r.cache[str(code)],
    )


def conditional_docs(
    r: Replay, split: str, codes: list[int], pair: str, out: dict
) -> dict:
    """Paired four-corner differences at the fixed main-effect background."""
    docs = r.docs[split]
    per_doc = {c: r.data[split][c].mean(axis=1, dtype=np.float64) for c in codes}
    effects = []
    for i, doc in enumerate(docs):
        values = design.contrast({c: xs[i] for c, xs in per_doc.items()}, codes)
        effects.append(values["actual"])
        out["contrast_documents"].append(
            dict(model=r.model, split=split, pair=pair, file=doc["file"], **values)
        )
    x = np.asarray(effects)
    rng = np.random.default_rng(SEED)
    samples = x[rng.integers(len(x), size=(RESAMPLES, len(x)))].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return dict(
        positive_docs=int((x > 0).sum()),
        negative_docs=int((x < 0).sum()),
        actual_lo=float(lo),
        actual_hi=float(hi),
    )


def design_tables(r: Replay, sel: dict, means: dict, out: dict) -> None:
    mid = r.model
    cal = means["calibration"]
    fit = sel["fit"]
    for i, (layers, before, after) in enumerate(design.GROUPS[mid]):
        out["groups"].append(
            dict(
                model=mid,
                group=f"G{i + 1}",
                bit=i,
                layers=" ".join(map(str, layers)),
                before=before,
                after=after,
                bytes_before=design.kv_bytes(before),
                bytes_after=design.kv_bytes(after),
            )
        )
    for i, code in enumerate(design.keys()):
        out["design_masks"].append(
            dict(
                model=mid,
                design="AB"[i // 16],
                row=i % 16 + 1,
                **{f"G{j + 1}": 1 if code & (1 << j) else -1 for j in range(8)},
                **coordinates(r, code),
                calibration_nll=cal[code],
                design_best=code == sel["design_best"],
            )
        )
    for code in r.masks:
        out["space"].append(
            dict(
                model=mid,
                **coordinates(r, code),
                quadratic_prediction=sel["predicted"][code],
                **{s + "_nll": scores.get(code) for s, scores in means.items()},
            )
        )
    for row in fit["main_effects"]:
        i = row["i"]
        actual = cal[1 << i] - cal[0]
        out["main_effects"].append(
            dict(
                model=mid,
                group=f"G{i + 1}",
                **row,
                baseline_actual=actual,
                predicted_gain=-row["delta"],
                observed_gain=-actual,
                same_sign=actual * row["delta"] > 0,
                base=cal[0],
                single=cal[1 << i],
            )
        )
    for row in fit["interactions"]:
        i, j = row["i"], row["j"]
        origin = design.contrast(cal, [0, 1 << j, 1 << i, (1 << i) | (1 << j)])
        actual = origin["actual"]
        conditional = {
            s + "_actual": c["actual"] if row["selected"] else None
            for s, c in sel["contrasts"].items()
        }
        out["interactions"].append(
            dict(
                model=mid,
                pair=f"G{i + 1}/G{j + 1}",
                **row,
                baseline_actual=actual,
                sign_match_at_baseline=actual * row["estimate"] > 0,
                baseline_flip_i=origin["flip_i"],
                baseline_flip_j=origin["flip_j"],
                **conditional,
            )
        )
        if row["selected"]:
            for split, values in sel["contrasts"].items():
                out["contrast"].append(
                    dict(
                        model=mid,
                        split=split,
                        pair=f"G{i + 1}/G{j + 1}",
                        main=fit["main"],
                        fallback=fit["fallback"],
                        estimate=row["estimate"],
                        **dict(
                            zip(
                                ("code00", "code01", "code10", "code11"),
                                fit["square"],
                                strict=True,
                            )
                        ),
                        **values,
                        **conditional_docs(
                            r, split, fit["square"], f"G{i + 1}/G{j + 1}", out
                        ),
                        sign_match=values["actual"] * row["estimate"] > 0,
                        abs_error=abs(values["actual"] - row["estimate"]),
                    )
                )
    for m in METHODS:
        best = math.inf
        for k, code in enumerate(sel["order"][m], 1):
            best = min(best, cal[code])
            out["curve"].append(
                dict(
                    model=mid,
                    method=m,
                    evaluations=k,
                    code=code,
                    nll=cal[code],
                    best_nll=best,
                )
            )
        for code in sel["shortlist"][m]:
            out["validation"].append(
                dict(
                    model=mid,
                    method=m,
                    code=code,
                    calibration_nll=cal.get(code),
                    validation_nll=means["validation"][code],
                    chosen=sel["winner"][m] == code,
                )
            )


def accuracy(r: Replay, sel: dict, out: dict) -> dict:
    mid = r.model
    means = {}
    for split, entries in r.data.items():
        scores = {}
        for code, tokens in entries.items():
            scores[code] = float(tokens.mean(dtype=np.float64))
            for doc, x in zip(r.docs[split], tokens, strict=True):
                nll = float(x.mean(dtype=np.float64))
                out["document_nll"].append(
                    dict(
                        model=mid,
                        split=split,
                        code=code,
                        config_hash=r.cache[str(code)]["config_hash"],
                        batch=r.origin[split, code],
                        **{
                            k: doc[k]
                            for k in (
                                "file",
                                "title",
                                "document_sha256",
                                "offset",
                                "tokens_sha256",
                            )
                        },
                        scored_tokens=x.size,
                        nll_sum=float(x.sum(dtype=np.float64)),
                        nll=nll,
                        ppl=math.exp(nll),
                    )
                )
        means[split] = scores
        if split == "calibration":
            continue
        doc_values = {
            m: entries[sel["winner"][m]].mean(axis=1, dtype=np.float64) for m in METHODS
        }
        if split != "validation":
            out["paired"].extend(paired(mid, split, doc_values))
        for m in (*METHODS, "B"):
            seeds = RANDOM if m == "B" else (m,)
            values = np.array([scores[sel["winner"][k]] for k in seeds])
            nll, ppl = float(values.mean()), float(np.exp(values).mean())
            info = coordinates(r, sel["winner"][seeds[0]])
            if m == "B":
                for name in (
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
                    info[name] = None
            out["summary"].append(
                dict(
                    model=mid,
                    split=split,
                    method=m,
                    documents=len(r.docs[split]),
                    targets_per_seed=1023 * len(r.docs[split]),
                    seeds=len(seeds),
                    nll=nll,
                    ppl=ppl,
                    nll_sd=float(values.std(ddof=1)) if m == "B" else None,
                    ppl_sd=float(np.exp(values).std(ddof=1)) if m == "B" else None,
                    nll_improvement_pct=100 * (1 - nll / scores[0]),
                    ppl_improvement_pct=100 * (1 - ppl / math.exp(scores[0])),
                    **info,
                )
            )
    return means


def cost(r: Replay, sel: dict, out: dict) -> None:
    """Keep logical requests, first-use GPU jobs and prorated times distinct."""
    index = {b["batch"]: b for b in r.batches}
    out["batches"].extend(r.batches)
    for split in r.docs:
        physical = [b for b in r.batches if b["split"] == split]
        unique_gpu = sum(b["masks"] for b in physical)
        requests = {}
        for m in METHODS:
            if split == "calibration":
                requests[m] = sel["order"][m]
            elif split == "validation":
                requests[m] = sel["shortlist"][m]
            else:
                requests[m] = [sel["winner"][m]]
        union = set().union(*requests.values())
        if union != set(r.data[split]) or unique_gpu + int(split != "heldout") != len(
            union
        ):
            raise ValueError("Inconsistent cost ledger")
        out["totals"].append(
            dict(
                model=r.model,
                split=split,
                requested=sum(map(len, requests.values())),
                distinct=len(union),
                cached=len(union) - unique_gpu,
                gpu_masks=unique_gpu,
                gpu_batches=len(physical),
                gpu_forwards=sum(b["forwards"] for b in physical),
                seconds=sum(b["seconds"] for b in physical),
                peak_bytes=max((b["peak_bytes"] for b in physical), default=0),
                reserved_bytes=max((b["reserved_bytes"] for b in physical), default=0),
            )
        )
        for m, codes in requests.items():
            names = [r.origin[split, c] for c in codes]
            measured = [index[k] for k in names if k != "archive"]
            out["search_cost"].append(
                dict(
                    model=r.model,
                    split=split,
                    method=m,
                    requested_masks=len(codes),
                    archived_masks=names.count("archive"),
                    gpu_masks_including_shared=len(measured),
                    gpu_forwards_including_shared=len(measured) * len(r.docs[split]),
                    surrogate_masks=256 if (m == "D" and split == "calibration") else 0,
                    prorated_seconds_including_shared=sum(
                        b["seconds"] / b["masks"] for b in measured
                    ),
                    shared_batch_peak_bytes=max(
                        (b["peak_bytes"] for b in measured), default=0
                    ),
                    batches=" ".join(dict.fromkeys(names)),
                    kv_bytes=r.cache["0"]["cache_bytes"],
                )
            )


def report(root: Path, dst: Path) -> None:
    tables = defaultdict(list)
    dst.mkdir(exist_ok=True, parents=True)
    archive = {}
    for mid in TARGET:
        r = Replay(root, mid)
        selection = r.verify()
        means = accuracy(r, selection, tables)
        design_tables(r, selection, means, tables)
        cost(r, selection, tables)
        r.copy(dst)
        archive[mid] = digest(r.folder / "complete.json")
    manifest = root / "data" / "manifest.json"
    publish(dst / "data" / "manifest.json", manifest.read_bytes())
    for name, rows in tables.items():
        _export(dst / (name + ".csv"), rows)
    plot(dst, tables)
    files = [name + ".csv" for name in tables] + [
        "ppl.png",
        "interactions.png",
        "convergence.png",
        "data/manifest.json",
    ]
    _freeze_json(
        dst / "outputs.json",
        dict(archive=archive, files={name: digest(dst / name) for name in files}),
    )
    for row in tables["summary"]:
        if row["split"] != "validation":
            print(
                row["model"],
                row["split"],
                row["method"],
                row["code"],
                round(row["ppl"], 5),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    report(args.root, args.out)
