# SPDX-License-Identifier: BSD-3-Clause
"""Compare five neighboring precision masks and the validation winner on fresh text."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gain_kv_figures import MODELS
from ranked_kv_figures import rows

REPORT = Path(__file__).parent / "experiments/radius_kv_gpu"
DELTA = {"m2": -2, "m1": -1, "fixed": 0, "p1": 1, "p2": 2}


def summarize(folder: Path) -> tuple[list[dict], tuple[str, ...]]:
    plans = json.loads((folder / "plans.json").read_text())
    winner = json.loads((folder / "selection.json").read_text())["winner"]
    documents = rows(folder / "document_nll.csv")
    comparisons = rows(folder / "comparison.csv")
    groups = {(r["split"], r["plan"]): r for r in comparisons}
    expected = {("validation", name) for name in DELTA} | {
        ("test", "fixed"),
        ("test", winner),
    }
    if (
        len(comparisons) != len(groups)
        or set(groups) != expected
        or len(documents) != 8 * len(groups)
    ):
        raise ValueError(f"Missing or unexpected scores in {folder}")

    baseline = plans["fixed"]["bits"]
    splits = {}
    result = []
    draws = np.random.default_rng(42).integers(0, 8, size=(20_000, 8))
    for split in ("validation", "test"):
        ordered = {
            k: sorted(
                (r for r in documents if r["split"] == split and r["plan"] == k),
                key=lambda r: r["file"],
            )
            for k in DELTA
            if (split, k) in groups
        }
        hashes = tuple(r["tokens_sha256"] for r in ordered["fixed"])
        splits[split] = hashes
        if len(set(hashes)) != 8:
            raise ValueError(f"Expected eight distinct {split} windows")
        fixed_losses = np.array([float(r["nll_sum"]) / 1023 for r in ordered["fixed"]])
        for name, docs in ordered.items():
            if tuple(r["tokens_sha256"] for r in docs) != hashes or any(
                int(r["scored_tokens"]) != 1023 for r in docs
            ):
                raise ValueError(
                    f"Inconsistent documents in {folder.name}/{split}/{name}"
                )
            total = [float(r["nll_sum"]) for r in docs]
            nll = math.fsum(total) / 8184
            ppl = math.exp(nll)
            group = groups[split, name]
            if not math.isclose(
                nll, float(group["mean_nll"]), abs_tol=1e-12
            ) or not math.isclose(ppl, float(group["ppl"]), abs_tol=1e-12):
                raise ValueError(
                    f"Score aggregation mismatch in {folder}/{split}/{name}"
                )
            gaps = np.array(total) / 1023 - fixed_losses
            lo, hi = np.quantile(gaps[draws].mean(axis=1), [0.025, 0.975])
            plan = plans[name]
            bits = plan["bits"]
            counts = [bits.count(pair) for pair in ([8, 4], [4, 4], [4, 2])]
            changed = sum(a != b for a, b in zip(baseline, bits, strict=True))
            if (
                changed != 3 * abs(DELTA[name])
                or counts[0] != len(bits) // 4 + DELTA[name]
                or sum(counts) != len(bits)
                or sum(sum(pair) for pair in bits) != 8 * len(bits)
                or plan["allocated_cache_bytes"]
                != plans["fixed"]["allocated_cache_bytes"]
            ):
                raise ValueError(f"Mask budget mismatch in {folder.name}/{name}")
            result.append(
                dict(
                    model=folder.name,
                    split=split,
                    plan=name,
                    winner=winner,
                    delta_high=DELTA[name],
                    high=counts[0],
                    medium=counts[1],
                    low=counts[2],
                    changed_layers=changed,
                    allocated_bytes=plan["allocated_cache_bytes"],
                    local_error_pct=plan["local_error_pct"],
                    mean_nll=nll,
                    ppl=ppl,
                    nll_delta_vs_fixed=float(gaps.mean()),
                    ppl_change_pct_vs_fixed=100 * math.expm1(float(gaps.mean())),
                    ci95_low=lo,
                    ci95_high=hi,
                    better_docs=int(sum(gaps < 0)),
                    tied_docs=int(sum(gaps == 0)),
                    worse_docs=int(sum(gaps > 0)),
                    scored_tokens=8184,
                    new_documents=sum(r["source_kind"] == "new" for r in docs),
                    reused_documents=sum(r["source_kind"] == "reused" for r in docs),
                    config_hash=plan["config_hash"],
                )
            )
    best = min(
        (r for r in result if r["split"] == "validation"),
        key=lambda r: (
            r["mean_nll"],
            r["plan"] != "fixed",
            abs(r["delta_high"]),
            r["delta_high"],
        ),
    )
    if best["plan"] != winner or set(splits["validation"]) & set(splits["test"]):
        raise ValueError(f"Selection or validation/test separation failed in {folder}")
    return result, splits["test"]


def plot(path: Path, records: list[dict]) -> None:
    fig, (val, test) = plt.subplots(
        1,
        2,
        figsize=(11.5, 4.8),
        layout="constrained",
        gridspec_kw={"width_ratios": (1.2, 1)},
    )
    fig.suptitle("Local KV budget search around Fixed", fontsize=16, fontweight="bold")
    colors = ("#315a91", "#ba6729", "#28776b")
    for j, ((key, label), color) in enumerate(zip(MODELS.items(), colors, strict=True)):
        data = [r for r in records if r["model"] == key]
        sweep = [r for r in data if r["split"] == "validation"]
        val.plot(
            [r["delta_high"] for r in sweep],
            [r["nll_delta_vs_fixed"] for r in sweep],
            marker="o",
            ms=5,
            lw=1.6,
            color=color,
            label=label,
        )
        best = next(r for r in sweep if r["plan"] == r["winner"])
        val.scatter(
            best["delta_high"],
            best["nll_delta_vs_fixed"],
            marker="*",
            s=130,
            color=color,
            edgecolor="white",
            lw=0.6,
            zorder=5,
        )
        held = next(
            r for r in data if r["split"] == "test" and r["plan"] == best["plan"]
        )
        test.hlines(j, held["ci95_low"], held["ci95_high"], color=color, lw=2)
        test.scatter(
            held["nll_delta_vs_fixed"], j, marker="D", color=color, s=40, zorder=3
        )
    val.axhline(0, color="#6d757a", lw=0.8)
    val.set(
        xticks=list(DELTA.values()),
        xlabel="Change in number of high-precision layers",
        ylabel="Change in mean NLL from Fixed (nats/token)",
    )
    val.set_title("Validation · star marks selected mask", loc="left", fontsize=11)
    val.legend(frameon=False)
    test.axvline(0, color="#6d757a", lw=0.8)
    test.set(
        yticks=range(len(MODELS)),
        yticklabels=list(MODELS.values()),
        ylim=(2.55, -0.55),
        xlabel="Winner minus Fixed NLL (nats/token)",
    )
    test.set_title(
        "Fresh test · paired 95% bootstrap intervals", loc="left", fontsize=11
    )
    for ax in (val, test):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.16)
    fig.savefig(path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    report = parser.parse_args().report_dir
    all_rows = []
    test_cohorts = set()
    for model in MODELS:
        records, token_hashes = summarize(report / model)
        all_rows.extend(records)
        test_cohorts.add(token_hashes)
    if len(test_cohorts) != 1:
        raise ValueError("The three models did not share the fresh test windows")
    with (report / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(all_rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(all_rows)
    plot(report / "quality_comparison.png", all_rows)
