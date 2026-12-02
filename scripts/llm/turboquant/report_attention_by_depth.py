# SPDX-License-Identifier: BSD-3-Clause
"""Export Qwen3-1.7B FP16-KV relative attention errors for two matched calibration runs."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from compare_cross_model_budgets import digest, read
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, NullLocator
from report_relative_kv import calibration_table

REPORT = Path(__file__).resolve().parent / "experiments/relative_kv"
STATES = {
    (8, 4): "k8v4",
    (8, 2): "k8v2",
    (4, 2): "k4v2",
    (4, 4): "k4v4",
    (2, 2): "k2v2",
}
STYLES = {  # key, color, marker
    "k8v4": ("K8/V4", "#13726c", "s"),
    "k8v2": ("K8/V2", "#3068af", "D"),
    "k4v4": ("K4/V4", "#8a5294", "^"),
    "k4v2": ("K4/V2", "#ad541a", "o"),
    "k2v2": ("K2/V2", "#91273d", "v"),
}
BOUNDS = [(0, 6), (7, 13), (14, 20), (21, 27)]


def verified_scores(reference: Path, measurements: Path) -> tuple[np.ndarray, dict]:
    base = read(reference / "relative_scores.json")
    docs = read(reference / "data_manifest.json")["windows"]["calibration"]
    rows = calibration_table(reference, docs, base)
    with (REPORT / "layer_scores.csv").open() as f:
        for original, checked in zip(csv.DictReader(f), rows, strict=True):
            if any(float(original[k]) != v for k, v in checked.items()):
                raise ValueError(
                    "Published layer table differs from the original archive"
                )

    extra = read(measurements / "relative_scores.json")
    identity_path = measurements / "scoring_identity.json"
    identity = read(identity_path)
    energy = np.asarray(base["reference_energy"])
    if (
        digest(identity_path) != extra["scoring_identity"]
        or digest(reference / "relative_scores.json")
        != identity["prior_summary_sha256"]
        or digest(reference / "data_manifest.json") != identity["data_manifest_sha256"]
        or extra["states"] != [[2, 2]]
        or extra["reference_passes"] != len(docs)
        or extra["epsilon"] != base["epsilon"]
        or not np.array_equal(extra["reference_energy"], energy)
        or set(extra["documents_sha256"]) != set(base["documents_sha256"])
    ):
        raise ValueError("K2/V2 and reference summaries are incompatible")
    doc_errors = []
    for doc in docs:
        filename = doc["file"]
        path = Path("calibration") / Path(filename).with_suffix(".json")
        current, old = read(measurements / path), read(reference / path)
        if (
            digest(measurements / path) != extra["documents_sha256"][filename]
            or current["file"] != filename
            or current["tokens_sha256"] != doc["tokens_sha256"]
            or current["identity"] != extra["scoring_identity"]
            or current["states"] != extra["states"]
            or current["reference_passes"] != 1
            or current["elements_per_layer"] != old["elements_per_layer"]
            or current["reference_energy"] != old["reference_energy"]
        ):
            raise ValueError(f"Calibration window mismatch: {filename}")
        if filename == docs[0]["file"] and current["k4v4_sse_max_abs_difference"] != 0:
            raise ValueError(
                "K4/V4 control replay differs from the archived measurements"
            )
        doc_errors.append(current["error_sums"])
    sums = np.sum(doc_errors, axis=0, dtype=np.float64)
    if (
        sums.shape != (28, 1)
        or not np.isfinite(sums).all()
        or (sums < 0).any()
        or not np.array_equal(sums, extra["error_sums"])
        or not np.array_equal(
            sums / (energy[:, None] + extra["epsilon"]), extra["relative_errors"]
        )
    ):
        raise ValueError("K2/V2 aggregate differs from its per-document measurements")
    errors = {
        STATES[tuple(s)]: np.asarray(base["error_sums"])[:, j]
        for j, s in enumerate(base["states"])
    }
    errors["k2v2"] = sums[:, 0]
    return energy, errors


def tables(energy: np.ndarray, errors: dict) -> tuple[list[dict], list[dict]]:
    configs = tuple(STATES.values())
    original_configs, added_configs = configs[:3], configs[3:]
    layers = []
    for i, denom in enumerate(energy):
        row = {"layer": i, "fp16_kv_ref_pct": 0.0}
        row.update(
            {f"{c}_pct": float(errors[c][i] / (denom + 1e-12)) * 100 for c in configs}
        )
        layers.append(row)
    groups = []
    for first, last in [*BOUNDS, (0, 27)]:
        idx = range(first, last + 1)
        row = {"first_layer": first, "last_layer": last, "layer_count": len(idx)}
        row["fp16_kv_ref_mean_pct"] = 0.0
        denominator = math.fsum(energy[i] for i in idx) + 1e-12
        means = {
            c: math.fsum(layers[i][f"{c}_pct"] for i in idx) / len(idx) for c in configs
        }
        pooled = {
            c: 100 * math.fsum(errors[c][i] for i in idx) / denominator for c in configs
        }
        row.update((f"{c}_mean_pct", means[c]) for c in original_configs)
        row["k4_to_k8_at_v2_drop_pp"] = row["k4v2_mean_pct"] - row["k8v2_mean_pct"]
        row["v2_to_v4_at_k8_drop_pp"] = row["k8v2_mean_pct"] - row["k8v4_mean_pct"]
        row["fp16_kv_ref_pooled_pct"] = 0.0
        row.update((f"{c}_pooled_pct", pooled[c]) for c in original_configs)
        row.update((f"{c}_mean_pct", means[c]) for c in added_configs)
        row.update((f"{c}_pooled_pct", pooled[c]) for c in added_configs)
        groups.append(row)
    return layers, groups


def plot(path: Path, layers: list[dict], groups: list[dict]) -> None:
    # Prefer a Korean font where the calibration workflow runs; provide a portable English rendering.
    for font in Path("/mnt/c/Windows/Fonts").glob("malgun*.ttf"):
        font_manager.fontManager.addfont(font)
    family = next(
        (
            f
            for f in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic")
            if f in font_manager.get_font_names()
        ),
        None,
    )

    def label(ko: str, en: str) -> str:
        return ko if family else en

    plt.rcParams.update(
        {
            "font.family": family or "DejaVu Sans",
            "font.size": 11,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "text.color": "#192d3c",
            "axes.labelcolor": "#344956",
            "xtick.color": "#475863",
            "ytick.color": "#475863",
        }
    )
    fig = plt.figure(figsize=(13, 9), layout="none")
    fig.subplots_adjust(left=0.095, right=0.98, top=0.77, bottom=0.07, hspace=0.57)
    grid = fig.add_gridspec(2, 1, height_ratios=(1.45, 1))
    ax = fig.add_subplot(grid[0])
    fig.text(
        0.095,
        0.95,
        label(
            "Qwen3-1.7B의 레이어별 Attention 출력 오차",
            "Qwen3-1.7B attention output error by layer",
        ),
        size=23,
        weight="bold",
    )
    fig.text(
        0.095,
        0.906,
        label(
            "W4A16  ·  FP16-KV 기준  ·  WikiText-2 calibration 8문서  ·  CL1024",
            "W4A16  ·  FP16-KV reference  ·  8 WikiText-2 calibration windows  ·  CL1024",
        ),
        color="#506673",
    )
    for start, end in BOUNDS[::2]:
        ax.axvspan(start - 0.5, end + 0.5, color="#f1f5f7", zorder=0)
    for _, end in BOUNDS[:-1]:
        ax.axvline(end + 0.5, color="#ccd5d9", lw=0.7)
    handles = []
    for c, (name, color, marker) in STYLES.items():
        (line,) = ax.plot(
            [r["layer"] for r in layers],
            [r[c + "_pct"] for r in layers],
            color=color,
            lw=2,
            marker=marker,
            ms=4,
            label=name,
        )
        handles.append(line)
    handles.append(
        ax.axhline(0, color="#62727d", lw=1.4, ls="--", label="FP16-KV (0%)")
    )
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.09, 0.866),
        ncol=6,
        frameon=False,
        columnspacing=1.6,
    )
    ax.set_title(
        label(
            "레이어별 상대 제곱오차 (%)  ·  1% 이하 선형, 1% 초과 로그축",
            "Relative squared error (%) by layer  ·  linear to 1%, logarithmic above 1%",
        ),
        fontsize=14,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax.set_yscale("symlog", linthresh=1, linscale=0.55)
    top = max(row[c + "_pct"] for row in layers for c in STYLES) * 1.24
    ticks = [0, 0.5, 1] + [
        n * 10**j
        for j in range(int(math.log10(top)) + 1)
        for n in (1, 2, 5)
        if 1 < n * 10**j <= top
    ]
    ax.set(
        yticks=ticks,
        yticklabels=[f"{v:g}" for v in ticks],
        ylim=(-0.14, top),
        xlim=(-0.5, 27.5),
        xticks=[0, 2, 4, 6, 7, 9, 11, 13, 14, 16, 18, 20, 21, 23, 25, 27],
    )
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#dbe3e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(label("레이어 번호", "Layer index"))

    bottom = grid[1].subgridspec(1, 4, wspace=0.12)
    bar_names = ["fp16_kv_ref", *STYLES]
    peak = max(g[c + "_mean_pct"] for g in groups[:-1] for c in STYLES)
    for j, group in enumerate(groups[:-1]):
        panel = fig.add_subplot(bottom[0, j])
        for y, c in enumerate(bar_names):
            value = group[c + "_mean_pct"]
            color = STYLES[c][1] if c in STYLES else "#62727d"
            panel.barh(y, value, color=color, height=0.47)
            panel.annotate(
                f"{value:.2f}",
                (value, y),
                xytext=(3, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                size=10,
                color=color,
                weight="bold",
            )
        panel.set(
            xlim=(0, peak * 1.38),
            ylim=(len(bar_names) - 0.4, -0.65),
            yticks=range(len(bar_names)),
            yticklabels=[
                h.get_label().replace(" (0%)", "") for h in [handles[-1], *handles[:-1]]
            ]
            if j == 0
            else [],
        )
        panel.set_axisbelow(True)
        panel.xaxis.set_major_locator(MaxNLocator(nbins=4))
        panel.tick_params(axis="x", labelsize=9)
        panel.grid(axis="x", color="#e2e7e9", lw=0.7)
        panel.set_title(f"{group['first_layer']}-{group['last_layer']}", fontsize=12)
        if j == 0:
            fig.text(
                0.095,
                panel.get_position().y1 + 0.052,
                label(
                    "7개 레이어씩 묶은 평균 상대 제곱오차 (%)  ·  동일 가중 평균, 공통 선형축",
                    "Mean relative squared error (%) per seven layers  ·  equal layer weights, common linear scale",
                ),
                fontsize=14,
                weight="bold",
            )
    fig.savefig(
        path,
        dpi=170,
        metadata={"Title": "Qwen3-1.7B KV precision and attention output error"},
    )
    plt.close(fig)


def export(reference: Path, measurements: Path, out: Path) -> None:
    ls, gs = tables(*verified_scores(reference, measurements))
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp)
        for name, rows in (("layers.csv", ls), ("groups.csv", gs)):
            with (staging / name).open("w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(rows[0]), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(rows)
        plot(staging / "attention_error.png", ls, gs)
        for p in staging.iterdir():
            p.replace(out / p.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="original four-state archive")
    parser.add_argument(
        "--measurements",
        type=Path,
        required=True,
        help="matched K2/V2 calibration archive",
    )
    parser.add_argument("--out", type=Path, default=REPORT / "attention_by_depth")
    args = parser.parse_args()
    export(
        args.reference or args.measurements.parent / "relative_kv_20261124",
        args.measurements,
        args.out,
    )
