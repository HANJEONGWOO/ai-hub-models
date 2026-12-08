# SPDX-License-Identifier: BSD-3-Clause
"""Pool matched GPU document scores and compare the three allocation policies."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gain_kv_figures import MODELS, SPLITS, rows
from gain_kv_figures import REPORT as REFERENCE
from matplotlib.ticker import MaxNLocator

REPORT = REFERENCE.parent / "flexible_gain_kv_gpu"
METHODS = ("early", "fixed", "flexible")
HISTORY = {"early": "early", "fixed": "dp"}


def summarize(folder: Path, reference: Path) -> list[dict]:
    plans = json.loads((folder / "plans.json").read_text())
    old_plans = json.loads((reference / "plans.json").read_text())
    identity = json.loads((folder / "scoring_identity.json").read_text())
    historical_identity = json.loads((reference / "scoring_identity.json").read_text())
    if (
        any(
            identity[key] != historical_identity[key]
            for key in (
                "model_id",
                "model_scorer_sha256",
                "data_manifest_sha256",
                "runtime",
            )
        )
        or identity["source_evaluation_sha256"]
        != historical_identity["identity_sha256"]
    ):
        raise ValueError(
            f"Different model, evaluator or dataset identity in {folder.name}"
        )
    for path, sha in (
        (folder / "plans.json", identity["plans_sha256"]),
        (reference / "document_nll.csv", identity["source_document_scores_sha256"]),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Source hash mismatch: {path}")
    old_rows = rows(reference / "document_nll.csv")
    old = {(r["split"], r["plan"], r["file"]): r for r in old_rows}
    reports = rows(folder / "comparison.csv")
    groups = {(r["split"], r["plan"]): r for r in reports}
    if len(reports) != 6 or set(groups) != {(s, m) for s in SPLITS for m in METHODS}:
        raise ValueError(f"Incomplete split/method combinations in {folder}")
    for method, historical in HISTORY.items():
        if plans[method]["config_hash"] != old_plans[historical]["config_hash"]:
            raise ValueError(f"Baseline mask changed for {folder.name}/{method}")
    documents = rows(folder / "document_nll.csv")
    if len(documents) != 48:
        raise ValueError(f"Expected three methods and 16 windows per model in {folder}")

    result = []
    # All documents contribute the same 1,023 targets to pooled NLL.
    draws = np.random.default_rng(42).integers(0, 8, size=(20_000, 8))
    for split in SPLITS:
        by_method = {
            method: sorted(
                (r for r in documents if r["split"] == split and r["plan"] == method),
                key=lambda r: r["file"],
            )
            for method in METHODS
        }
        losses = {}
        for method, docs in by_method.items():
            if len(docs) != 8 or len({r["tokens_sha256"] for r in docs}) != 8:
                raise ValueError(
                    f"Missing or repeated document in {folder.name}/{split}/{method}"
                )
            for r in docs:
                anchor = old[split, "early", r["file"]]
                if (
                    r["tokens_sha256"] != anchor["tokens_sha256"]
                    or int(r["scored_tokens"]) != 1023
                ):
                    raise ValueError(f"Changed input or target count: {r['file']}")
                loss = float(r["nll_sum"])
                if (
                    not math.isfinite(loss)
                    or loss < 0
                    or not math.isclose(
                        loss / 1023, float(r["mean_nll"]), abs_tol=1e-12
                    )
                ):
                    raise ValueError(f"Invalid per-document NLL: {r['file']}")
                if method in HISTORY and loss != float(
                    old[split, HISTORY[method], r["file"]]["nll_sum"]
                ):
                    raise ValueError(f"Historical score differs: {method}/{r['file']}")
            losses[method] = [float(r["nll_sum"]) for r in docs]

        if (
            plans["flexible"]["config_hash"] == plans["fixed"]["config_hash"]
            and losses["flexible"] != losses["fixed"]
        ):
            raise ValueError(
                f"Same mask produced different scores in {folder.name}/{split}"
            )
        nll = {m: math.fsum(values) / 8184 for m, values in losses.items()}
        ppl = {m: math.exp(value) for m, value in nll.items()}
        for method in METHODS:
            plan = plans[method]
            group = groups[split, method]
            h, m, low = (plan["bits"].count(pair) for pair in ([8, 4], [4, 4], [4, 2]))
            new = sum(r["source_kind"] == "new" for r in by_method[method])
            reused = sum(r["source_kind"] == "reused" for r in by_method[method])
            if (
                h + m + low != len(plan["bits"])
                or 3 * h + m != len(plan["bits"])
                or plan["allocated_cache_bytes"]
                != plans["early"]["allocated_cache_bytes"]
                or plan["config_hash"] != group["config_hash"]
                or int(group["scored_tokens"]) != 8184
                or new + reused != 8
                or (new, reused)
                != (int(group["new_documents"]), int(group["reused_documents"]))
                or not math.isclose(
                    nll[method], float(group["mean_nll"]), abs_tol=1e-12
                )
                or not math.isclose(ppl[method], float(group["ppl"]), abs_tol=1e-12)
            ):
                raise ValueError(
                    f"Budget, mask or aggregates differ in {folder.name}/{split}/{method}"
                )
            paired = (np.asarray(losses[method]) - losses["fixed"]) / 1023
            lower, upper = np.quantile(paired[draws].mean(axis=1), [0.025, 0.975])
            result.append(
                dict(
                    model=folder.name,
                    split=split,
                    method=method,
                    high_layers=h,
                    medium_layers=m,
                    low_layers=low,
                    allocated_cache_bytes=plan["allocated_cache_bytes"],
                    local_error_pct=plan["local_error_pct"],
                    scored_tokens=8184,
                    mean_nll=nll[method],
                    ppl=ppl[method],
                    nll_delta_vs_early=nll[method] - nll["early"],
                    nll_delta_vs_fixed=nll[method] - nll["fixed"],
                    nll_delta_vs_fixed_ci95_low=lower,
                    nll_delta_vs_fixed_ci95_high=upper,
                    ppl_delta_vs_early=ppl[method] - ppl["early"],
                    ppl_delta_vs_fixed=ppl[method] - ppl["fixed"],
                    better_docs_vs_fixed=sum(x < 0 for x in paired),
                    worse_docs_vs_fixed=sum(x > 0 for x in paired),
                    tied_docs_vs_fixed=sum(x == 0 for x in paired),
                    new_documents=new,
                    reused_documents=reused,
                    config_hash=plan["config_hash"],
                )
            )
    return result


def plot(output: Path, records: list[dict]) -> None:
    data = {(r["model"], r["split"], r["method"]): r for r in records}
    deltas = [r["nll_delta_vs_early"] for r in records]
    lo, hi = min(deltas), max(deltas)
    pad = max(hi - lo, 0.002) * 0.32
    fig = plt.figure(figsize=(12.3, 6.5))
    grid = fig.add_gridspec(
        1,
        4,
        width_ratios=[4.7, 1.2, 4.7, 1.2],
        wspace=0.2,
        left=0.19,
        right=0.97,
        top=0.77,
        bottom=0.14,
    )
    fig.suptitle(
        "Full-model quality at the same KV cache budget",
        x=0.045,
        y=0.965,
        ha="left",
        fontweight="bold",
        fontsize=20,
    )
    fig.text(
        0.045,
        0.88,
        "Teacher-forced evaluation on GPU   ·   Eight documents per split   ·   Lower NLL and PPL are better",
        color="#354650",
        fontsize=11,
    )
    colors = {"early": "#657782", "fixed": "#326a95", "flexible": "#be641b"}
    y = [group * 4 + i for group in range(len(MODELS)) for i in range(len(METHODS))]
    labels = [
        f"{label}   ·   Early" if m == "early" else m.title()
        for label in MODELS.values()
        for m in METHODS
    ]
    for col, split in enumerate(SPLITS):
        dots = fig.add_subplot(grid[col * 2])
        values = fig.add_subplot(grid[col * 2 + 1], sharey=dots)
        dots.axvline(0, color="#9ba5aa", lw=1)
        for axis in (dots, values):
            axis.set_ylim(y[-1] + 0.64, -0.64)
            axis.spines[["left", "top", "right"]].set_visible(False)
            for split_y in (3, 7):
                axis.axhline(split_y, color="#e4e7e8", lw=0.9)
        for yp, (model, method) in zip(
            y, ((k, m) for k in MODELS for m in METHODS), strict=True
        ):
            row = data[model, split, method]
            delta = row["nll_delta_vs_early"]
            color = colors[method]
            dots.hlines(yp, 0, delta, color=color, lw=1.3)
            dots.scatter(
                delta,
                yp,
                color=color,
                s=38,
                marker="D" if method == "flexible" else "o",
                zorder=3,
            )
            if method != "early":
                dots.annotate(
                    f"{delta:+.4f}",
                    (delta, yp),
                    xytext=(-6 if delta < 0 else 6, 0),
                    textcoords="offset points",
                    va="center",
                    ha="right" if delta < 0 else "left",
                    fontsize=9,
                )
            values.text(
                0.5,
                yp,
                f"{row['ppl']:.4f}",
                ha="center",
                va="center",
                fontsize=10,
                color=color,
            )
        dots.set(xlim=(lo - pad, hi + pad), xlabel="Change from Early (nats/token)")
        dots.set_title(f"{split.title()} NLL", loc="left", fontsize=13, weight="bold")
        dots.set_yticks(y, labels)
        dots.tick_params(axis="y", length=0, labelleft=col == 0)
        dots.xaxis.set_major_locator(MaxNLocator(nbins=4))
        values.set(xlim=(0, 1), xticks=[])
        values.tick_params(axis="y", length=0, labelleft=False)
        values.spines["bottom"].set_visible(False)
        values.set_title("PPL", fontsize=12, weight="bold")
    fig.savefig(output, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE)
    args = parser.parse_args()
    all_rows = [
        r
        for m in MODELS
        for r in summarize(args.report_dir / m, args.reference_dir / m)
    ]
    with (args.report_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    plot(args.report_dir / "quality_comparison.png", all_rows)
