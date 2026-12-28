# SPDX-License-Identifier: BSD-3-Clause
"""Validate, pool and publish rounded AV errors and paired document NLL."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from kv_plot_utils import rows
from refinement_data import publish
from report_local_kv_scores import export_csv
from value_centroid_evaluate import identity, load_luts
from value_centroid_fit import label
from value_centroid_inputs import (
    BASE,
    ELEMENTS,
    METHODS,
    REPORT,
    RUN,
    STATES,
    TOOLS,
    inputs,
)


def improvement(a: float, b: float) -> float:
    """Positive if the smaller-is-better metric falls from a to b."""
    return 100 * (a - b) / a


def attention(root: Path, out: Path, sha: str, plan: dict, windows: dict) -> None:
    summary, detail, contribution = [], [], []
    names = [label(pair) for pair in STATES]
    mask = np.asarray([STATES.index(tuple(bits)) for bits in plan["bits"]])
    for split, docs in windows.items():
        measured = []
        for doc in docs:
            record = read(
                root / "attention" / split / Path(doc["file"]).with_suffix(".json")
            )
            if (
                record["evaluation"] != sha
                or record["file"] != doc["file"]
                or record["tokens_sha256"] != doc["tokens_sha256"]
                or record["baseline_codec_max_abs"] != 0
                or record["columns"]
                != ["reference_energy", *[s + " " + m for s in names for m in METHODS]]
            ):
                raise ValueError(f"Measurement mismatch at {doc['file']}")
            measured.append(record["sums_by_layer_and_kv_head"])
        raw = np.asarray(measured, dtype=np.float64)
        if raw.shape != (8, 28, 8, 10) or not np.isfinite(raw).all() or np.any(raw < 0):
            raise ValueError("Expected complete AV data")
        totals = raw.sum(axis=0)
        energy = totals[:, :, 0]
        errors = totals[:, :, 1:].reshape(28, 8, 3, 3)
        if split == "calibration":
            source = rows(BASE / "layers.csv")
            baseline = np.array(
                [
                    [float(r[k + "_error_pct"]) for k in ("low", "medium", "high")]
                    for r in source
                ]
            )
            np.testing.assert_allclose(
                100 * errors[:, :, :, 0].sum(1) / (energy.sum(1)[:, None] + 1e-12),
                baseline,
                rtol=1e-12,
            )
        for i in range(28):
            for h in range(8):
                for idx, state in enumerate(names):
                    denom = len(docs) * ELEMENTS // 8
                    values = errors[i, h, idx]
                    detail.append(
                        dict(
                            split=split,
                            layer=i,
                            kv_head=h,
                            kv=state,
                            in_h09=bool(mask[i] == idx),
                            elements=denom,
                            reference_energy=energy[i, h],
                            **{
                                m + suffix: sse / divisor
                                for m, sse in zip(METHODS, values, strict=True)
                                for suffix, divisor in (
                                    ("_sse", 1),
                                    ("_mse", denom),
                                    ("_relative_mse_pct", (energy[i, h] + 1e-12) / 100),
                                )
                            },
                        )
                    )
        # Pool numerator and reference energy before division. Also report the
        # historical equal-layer average separately for cross-study comparison.
        for idx, state in enumerate([*names, "H09"]):
            sse = errors[:, :, idx, :] if idx < 3 else errors[np.arange(28), :, mask, :]
            sums = sse.sum(axis=(0, 1))
            per_layer = sse.sum(axis=1) / (energy.sum(axis=1)[:, None] + 1e-12)
            if state == "H09":
                for code, name in enumerate(names):
                    active = sse[mask == code]
                    base, layer, head = active.sum(axis=(0, 1))
                    contribution.append(
                        dict(
                            split=split,
                            kv=name,
                            layer_count=len(active),
                            kv_heads=len(active) * 8,
                            heads_better_vs_baseline=int(
                                (active[..., 2] < active[..., 0]).sum()
                            ),
                            heads_better_vs_layer=int(
                                (active[..., 2] < active[..., 1]).sum()
                            ),
                            baseline_sse=base,
                            layer_sse=layer,
                            head_sse=head,
                            share_of_total_sse_reduction_pct=(
                                100 * (base - head) / (sums[0] - sums[2])
                                if sums[0] != sums[2]
                                else None
                            ),
                        )
                    )
            for j, m in enumerate(METHODS):
                summary.append(
                    dict(
                        split=split,
                        kv=state,
                        method=m,
                        mse=sums[j] / (len(docs) * 28 * ELEMENTS),
                        relative_mse_pct=100 * sums[j] / (energy.sum() + 1e-12),
                        mean_layer_relative_mse_pct=100 * per_layer[:, j].mean(),
                        reduction_vs_baseline_pct=improvement(sums[0], sums[j]),
                        reduction_vs_layer_pct=improvement(sums[1], sums[j]),
                        layers_better_vs_baseline=int(
                            (per_layer[:, j] < per_layer[:, 0]).sum()
                        ),
                        layers_better_vs_layer=int(
                            (per_layer[:, j] < per_layer[:, 1]).sum()
                        ),
                    )
                )
    export_csv(out / "attention.csv", summary)
    export_csv(out / "head_sums.csv", detail)
    export_csv(out / "h09_contribution.csv", contribution)


def nll(root: Path, out: Path, sha: str, plan: dict, windows: dict) -> None:
    docs = windows["test"]
    old = {
        r["file"]: r
        for r in rows(BASE / "document_nll.csv")
        if r["plan"] == plan["plan_id"] and r["split"] == "test"
    }
    records = []
    totals = []
    for doc in docs:
        scores = []
        for m in METHODS:
            raw = root / "nll" / m / Path(doc["file"]).with_suffix(".json")
            r = read(raw)
            if (
                r["method"] != m
                or r["evaluation"] != sha
                or r["config_hash"] != plan["config_hash"]
                or r["file"] != doc["file"]
                or r["tokens_sha256"] != doc["tokens_sha256"]
                or r["scored_tokens"] != 1023
                or not math.isclose(r["mean_nll"], r["nll_sum"] / 1023, rel_tol=1e-13)
            ):
                raise ValueError(f"Unexpected NLL row at {raw}")
            if m == "baseline" and r["nll_sum"] != float(old[doc["file"]]["nll_sum"]):
                raise ValueError("Historical baseline mismatch")
            scores.append(r["nll_sum"])
            records.append(
                dict(
                    method=m,
                    file=r["file"],
                    title=doc["title"].strip("= "),
                    tokens_sha256=r["tokens_sha256"],
                    scored_tokens=1023,
                    nll_sum=r["nll_sum"],
                    mean_nll=r["mean_nll"],
                    ppl=math.exp(r["mean_nll"]),
                    config_hash=plan["config_hash"],
                    raw_sha256=digest(raw),
                )
            )
        totals.append(scores)
    losses = np.array(totals)
    means = losses.sum(0) / (len(docs) * 1023)
    ppl = np.exp(means)
    summary = [
        dict(
            method=m,
            scored_tokens=len(docs) * 1023,
            nll_sum=losses[:, j].sum(),
            mean_nll=means[j],
            ppl=ppl[j],
            nll_reduction_vs_baseline_pct=improvement(means[0], means[j]),
            nll_reduction_vs_layer_pct=improvement(means[1], means[j]),
            ppl_reduction_vs_baseline_pct=improvement(ppl[0], ppl[j]),
            ppl_reduction_vs_layer_pct=improvement(ppl[1], ppl[j]),
        )
        for j, m in enumerate(METHODS)
    ]
    indices = np.random.default_rng(42).integers(0, len(docs), (20000, len(docs)))
    comparisons = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        delta = (losses[:, j] - losses[:, i]) / 1023
        lo, hi = np.percentile(delta[indices].mean(1), [2.5, 97.5])
        comparisons.append(
            dict(
                method=METHODS[j],
                control=METHODS[i],
                delta_nll=delta.mean(),
                lower_95=lo,
                upper_95=hi,
                better_docs=int((delta < 0).sum()),
                worse_docs=int((delta > 0).sum()),
                equal_docs=int((delta == 0).sum()),
                delta_ppl=ppl[j] - ppl[i],
                ppl_reduction_pct=improvement(ppl[i], ppl[j]),
            )
        )
    export_csv(out / "document_nll.csv", records)
    export_csv(out / "nll.csv", summary)
    export_csv(out / "paired.csv", comparisons)


def plot(output: Path) -> None:
    """Compare reductions on local replay and on the paired full-model test."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(12, 5.25))
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2, width_ratios=(1, 1.5))
    fig.subplots_adjust(left=0.096, right=0.975, top=0.715, bottom=0.16, wspace=0.26)
    ink = "#1E3148"
    fig.text(
        0.035,
        0.9,
        "Qwen3-1.7B   /   Value decoder centroids",
        color=ink,
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.035,
        0.83,
        "W4A16   ·   CL1024   ·   Eight test windows   ·   Same encoder, scale and KV budget",
        color="#4a5c70",
        fontsize=11,
    )
    local = [r for r in rows(output / "attention.csv") if r["split"] == "test"]
    docs = rows(output / "document_nll.csv")
    control = np.array(
        [float(d["mean_nll"]) for d in docs if d["method"] == "baseline"]
    )
    for i, (method, title, color) in enumerate(
        (("layer", "Layer-wise", "#d3842c"), ("head", "KV head-wise", "#28649f"))
    ):
        mse = [
            float(r["reduction_vs_baseline_pct"])
            for r in local
            if r["method"] == method
        ]
        bars = left.barh(
            np.arange(4) + 0.32 * (i - 0.5), mse, 0.27, color=color, label=title
        )
        left.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=9, color=ink)
        test = np.array([float(d["mean_nll"]) for d in docs if d["method"] == method])
        diff = control - test
        right.bar(np.arange(8) + 0.34 * (i - 0.5), diff, width=0.31, color=color)
        right.axhline(diff.mean(), ls="--", lw=1.4, color=color)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, pad=5, labelcolor=ink)
    left.set_yticks(range(4), [*(label(p) for p in STATES), "H09 mix"])
    left.invert_yaxis()
    left.set_xlim(right=left.get_xlim()[1] * 1.23)
    left.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    left.grid(axis="x", color="#e1e7ed")
    left.set_title("Attention MSE reduction", loc="left", weight="bold", color=ink)
    right.set_title(
        "NLL reduction per token   ·   H09 mix", loc="left", weight="bold", color=ink
    )
    right.axhline(0, color=ink, lw=0.95)
    right.grid(axis="y", color="#e1e7ed")
    right.set_xticks(range(8), [f"{idx:02}" for idx in range(8)])
    right.set_xlabel("Test document ID", color=ink)
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.971),
        ncols=2,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.035,
        0.036,
        "Positive values indicate improvement over baseline. Dashed lines show the mean NLL reduction.",
        fontsize=10,
        color="#4a5c70",
    )
    fig.savefig(output / "test_results.png", dpi=150)


def publish_results(root: Path, out: Path) -> None:
    plan, windows = inputs()
    fit = read(root / "fit.json")
    checked(root / "moments.npz", fit["moments_sha256"])
    capture = read(root / "capture.json")
    sha = identity(root)
    codebooks = load_luts(root, "cpu")
    attention(root, out, sha, plan, windows)
    nll(root, out, sha, plan, windows)
    for file in ("protocol.json", "centroids.json", "moments.npz"):
        publish(out / file, (root / file).read_bytes())
    luts = {
        f"k{k}v{v}_{method}": (table[0] if method == "baseline" else table).numpy()
        for ((k, v), method), table in codebooks.items()
    }
    np.savez(root / "centroids_fp16.npz", **luts)
    publish(out / "centroids_fp16.npz", (root / "centroids_fp16.npz").read_bytes())
    size = sum(2 * (1 << v) for _, v in plan["bits"])
    shared = sum(2 * (1 << v) for v in {v for _, v in plan["bits"]})
    timing = capture["timing"]
    cal_s = timing["calibration_s"] + fit["timing"]["fit_s"]
    _freeze_json(
        out / "run.json",
        dict(
            config_hash=plan["config_hash"],
            bits=plan["bits"],
            kv_bytes=plan["allocated_cache_bytes"],
            lut_bytes=dict(baseline=shared, layer=size, head=8 * size),
            capture_timing=timing,
            fit_timing=fit["timing"],
            calibration_s=cal_s,
            calibration_with_setup_s=timing["setup_s"] + cal_s,
            runtime=capture["runtime"],
            windows=windows,
            checks=dict(
                calibration_sse_matches_prior=28 * 3 * 8,
                baseline_codec_max_abs=0,
                historical_test_nll_exact_documents=8,
            ),
            scripts={p.name: digest(p) for p in TOOLS.glob("value_centroid_*.py")},
            measurement_sha256={
                str(f.relative_to(root)): digest(f)
                for f in sorted(
                    [
                        *root.glob("*.json"),
                        *root.glob("attention/*/*.json"),
                        *root.glob("nll/*/*.json"),
                    ]
                )
            },
            moments_sha256=fit["moments_sha256"],
            fp16_sha256=digest(out / "centroids_fp16.npz"),
        ),
    )
    plot(out)
    print("Verified and published", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    publish_results(args.root, args.output)
