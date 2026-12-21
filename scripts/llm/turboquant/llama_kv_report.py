# SPDX-License-Identifier: BSD-3-Clause
"""Recalculate layer and depth-quartile attention errors from measured Llama windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from compare_cross_model_budgets import digest
from refinement_data import publish
from report_attention_by_depth import STYLES
from report_local_kv_scores import export_csv

REPORT = Path(__file__).parent / "experiments/llama_kv_attention_gpu"
MODELS = {
    "llama_v3_2_3b_instruct": ("Llama 3.2 3B Instruct", 28, 24),
    "llama_v3_1_8b_instruct": ("Llama 3.1 8B Instruct", 32, 32),
}
CONFIGS = ("k8v4", "k8v2", "k4v4", "k4v2")
GAINS = (
    ("k4_to_k8_at_v2", "k4v2", "k8v2"),
    ("k4_to_k8_at_v4", "k4v4", "k8v4"),
    ("v2_to_v4_at_k4", "k4v2", "k4v4"),
    ("v2_to_v4_at_k8", "k8v2", "k8v4"),
)


def verified_percentages(folder: Path, num_layers: int, heads: int) -> np.ndarray:
    summary = json.loads((folder / "relative_scores.json").read_text())
    manifest = json.loads((folder / "data_manifest.json").read_text())
    pilot = json.loads((folder / "pilot.json").read_text())
    identity_path = folder / "relative_scoring_identity.json"
    if (
        digest(identity_path) != summary["scoring_identity"]
        or digest(folder / "pilot.json") != summary["pilot_sha256"]
        or pilot["identity"] != summary["scoring_identity"]
        or {int(i) for i in pilot["layers"]} != {0, num_layers // 2, num_layers - 1}
        or not all(v["passed"] for v in pilot["layers"].values())
    ):
        raise ValueError("Reference graph/replay pilot validation is missing")
    documents = manifest["windows"]["calibration"]
    expected_states = [[4, 2], [4, 4], [8, 2], [8, 4]]
    if (
        summary["model_id"] != folder.name
        or manifest["model_id"] != folder.name
        or summary["states"] != expected_states
        or summary["epsilon"] != 1e-12
        or summary["reference_passes"] != 8
        or len(documents) != 8
        or len({d["tokens_sha256"] for d in documents}) != 8
        or {d["file"] for d in documents} != set(summary["documents_sha256"])
    ):
        raise ValueError("Incomplete calibration or unexpected quantizer order")
    errors, energies = [], []
    for doc in documents:
        name = doc["file"]
        raw = folder / "calibration" / Path(name).with_suffix(".json")
        r = json.loads(raw.read_text())
        if (
            digest(raw) != summary["documents_sha256"][name]
            or digest(folder / "assets" / name) != doc["tokens_sha256"]
            or r["tokens_sha256"] != doc["tokens_sha256"]
            or r["file"] != name
            or r["identity"] != summary["scoring_identity"]
            or r["reference_passes"] != 1
            or r["states"] != expected_states
            or r["elements_per_layer"] != heads * 1024 * 128
        ):
            raise ValueError(f"Document or model identity mismatch at {name}")
        errors.append(r["error_sums"])
        energies.append(r["reference_energy"])
    errs, energy = (
        np.asarray(errors, dtype=np.float64),
        np.asarray(energies, dtype=np.float64),
    )
    if (
        errs.shape != (8, num_layers, 4)
        or energy.shape != (8, num_layers)
        or not np.isfinite(errs).all()
        or not np.isfinite(energy).all()
        or np.any(errs < 0)
        or np.any(energy <= 0)
    ):
        raise ValueError("Invalid input energy or squared error measurements")
    sums = errs.sum(axis=0)
    denom = energy.sum(axis=0)
    ratios = sums / (denom[:, None] + summary["epsilon"])
    for measured, stored in (
        (sums, summary["error_sums"]),
        (denom, summary["reference_energy"]),
        (ratios, summary["relative_errors"]),
    ):
        np.testing.assert_allclose(measured, stored, rtol=1e-12, atol=0)
    columns = [f"k{k}v{v}" for k, v in expected_states]
    return 100 * ratios[:, [columns.index(c) for c in CONFIGS]]


def tables(pct: np.ndarray) -> tuple[list[dict], list[dict]]:
    def metrics(row: np.ndarray) -> dict[str, float]:
        values = dict(zip(CONFIGS, map(float, row), strict=True))
        return {
            **{f"{k}_pct": v for k, v in values.items()},
            **{
                f"{label}_drop_pp": values[old] - values[new]
                for label, old, new in GAINS
            },
        }

    layers = [{"layer": i, **metrics(row)} for i, row in enumerate(pct)]
    bounds = np.array_split(np.arange(len(layers)), 4)
    groups = [
        {
            "first_layer": int(ix[0]),
            "last_layer": int(ix[-1]),
            **metrics(pct[ix].mean(axis=0)),
        }
        for ix in bounds
    ]
    return layers, groups


def report(root: Path, out: Path, model_id: str) -> None:
    name, n, heads = MODELS[model_id]
    pct = verified_percentages(root / model_id, n, heads)
    layers, groups = tables(pct)
    folder = out / model_id
    folder.mkdir(parents=True, exist_ok=True)
    export_csv(folder / "layers.csv", layers)
    export_csv(folder / "depth_groups.csv", groups)
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    for i, group in enumerate(groups):
        start, end = group["first_layer"], group["last_layer"]
        if i % 2 == 0:
            ax.axvspan(start - 0.5, end + 0.5, color="#f1f5f7", zorder=0)
        if i:
            ax.axvline(start - 0.5, color="#adb8c0", ls="--", lw=0.7)
    for j, state in enumerate(CONFIGS):
        label, color, marker = STYLES[state]
        ax.plot(
            range(n), pct[:, j], label=label, color=color, marker=marker, ms=4, lw=1.7
        )
    ax.set(
        xlabel="Layer (zero-based)",
        ylabel="Relative attention output error (%)",
        xlim=(-0.5, n - 0.5),
        ylim=(0, None),
        xticks=sorted(set(range(0, n, 2)) | {n - 1}),
    )
    ax.set_title(f"{name} · W4A16, FP16-KV reference", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncols=4, frameon=False)
    fig.savefig(folder / "attention_output_error.png", dpi=180)
    plt.close(fig)
    archive = root / model_id
    for filename in (
        "relative_scoring_identity.json",
        "relative_scores.json",
        "pilot.json",
        "data_manifest.json",
    ):
        publish(folder / filename, (archive / filename).read_bytes())
    for filename in json.loads((archive / "relative_scores.json").read_text())[
        "documents_sha256"
    ]:
        raw = Path("calibration") / Path(filename).with_suffix(".json")
        publish(folder / raw, (archive / raw).read_bytes())


def write_results(root: Path, out: Path) -> None:
    """Publish a single results page whenever a second verified model becomes available."""
    sections = [
        "# Llama 레이어별 Attention 출력 오차",
        "",
        "RTX 3090에서 같은 W4A16 가중치의 FP16-KV 출력을 참조로 사용했다. 각 문서에서 기준 모델을 한 번 실행하고 같은 레이어 입력에 네 정밀도를 적용했다. %는 참조 출력 에너지 대비 제곱오차, %p는 두 오차의 차이다.",
        "",
    ]
    paired_windows = None
    for model_id, (name, n, heads) in MODELS.items():
        folder = root / model_id
        windows = json.loads((folder / "data_manifest.json").read_text())["windows"][
            "calibration"
        ]
        identity = [
            (
                d["document_sha256"],
                d["source_utf8_byte_start"],
                d["source_utf8_byte_end"],
                d["tokens_sha256"],
            )
            for d in windows
        ]
        if paired_windows is not None and paired_windows != identity:
            raise ValueError(
                "The two Llama models did not use the same eight calibrated windows"
            )
        paired_windows = identity
        pct = verified_percentages(folder, n, heads)
        _, groups = tables(pct)
        pilot = json.loads((folder / "pilot.json").read_text())
        sections.extend(
            [
                f"## {name}",
                "",
                f"![{name} 레이어별 상대오차]({model_id}/attention_output_error.png)",
                "",
                "| 레이어 | K8/V4 (%) | K8/V2 (%) | K4/V4 (%) | K4/V2 (%) | K 승격 · V2 (%p) | K 승격 · V4 (%p) | V 승격 · K4 (%p) | V 승격 · K8 (%p) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for group in groups:
            cells = [f"{group['first_layer']}-{group['last_layer']}"] + [
                f"{group[key]:.3f}"
                for key in [
                    *(f"{c}_pct" for c in CONFIGS),
                    *(f"{g[0]}_drop_pp" for g in GAINS),
                ]
            ]
            sections.append("| " + " | ".join(cells) + " |")
        sections.append("")
        for label, metric in (
            ("V2를 유지하고 K를 4→8비트로 올렸을 때", "k4_to_k8_at_v2_drop_pp"),
            ("K4를 유지하고 V를 2→4비트로 올렸을 때", "v2_to_v4_at_k4_drop_pp"),
        ):
            best = max(groups, key=lambda group: group[metric])
            sections.append(
                f"{label} 평균 오차 감소폭이 가장 큰 구간은 {best['first_layer']}-{best['last_layer']}번이며, 차이는 {best[metric]:+.3f}%p였다."
            )
        sections.extend(
            [
                "",
                "| 기준 검증 레이어 | 최대 절대오차 | 상대 Frobenius 오차 |",
                "| --- | ---: | ---: |",
            ]
        )
        for i in sorted(pilot["layers"], key=int):
            v = pilot["layers"][i]
            sections.append(
                f"| {i} | {v['max_abs']:.8g} | {v['relative_frobenius']:.8g} |"
            )
        sections.extend(
            [
                "",
                f"[레이어별 CSV]({model_id}/layers.csv) · [구간별 CSV]({model_id}/depth_groups.csv) · [데이터]({model_id}/data_manifest.json) · [채점 환경]({model_id}/relative_scoring_identity.json) · [문서별 원시 합계]({model_id}/calibration)",
                "",
            ]
        )
    sections.append(
        "각 구간은 레이어의 상대오차를 동일 가중치로 평균했다. 측정 대상은 주어진 레이어의 Attention 출력이며, 최종 토큰 예측에 대한 영향은 별도의 전체 모델 평가가 필요하다."
    )
    publish(out / "results.md", ("\n".join(sections) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="Parent directory of both model archives",
    )
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--model-id", choices=MODELS)
    args = parser.parse_args()
    for m in [args.model_id] if args.model_id else MODELS:
        report(args.root, args.out, m)
    if all((args.out / m / "layers.csv").is_file() for m in MODELS):
        write_results(args.root, args.out)
