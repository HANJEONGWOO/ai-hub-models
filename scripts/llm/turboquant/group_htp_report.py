# SPDX-License-Identifier: BSD-3-Clause
"""Verify on-device group placement reports and pair them with matching CUDA rows."""

from __future__ import annotations

import argparse
import csv
import math
import time
from datetime import datetime
from pathlib import Path

from compare_cross_model_budgets import digest, read, sources
from cross_model_plans import MODELS
from group_htp_prepare import PROTOCOL
from refinement_data import ARCHIVE
from report_local_kv_scores import export_csv

EARLY = "H1_M2"


def check(condition: bool, path: Path) -> None:
    if not condition:
        raise ValueError(
            f"Unexpected measurement or mismatched evaluation inputs in {path}"
        )


def gpu_scores(model: str, plans: dict) -> dict:
    reports = PROTOCOL.parents[1]
    source = (
        reports / "group_kv_budget"
        if model == MODELS[0]
        else reports / "group_kv_scaling" / model
    )
    with (source / "document_nll.csv").open() as stream:
        docs = list(csv.DictReader(stream))
    with (source / "comparison.csv").open() as stream:
        records = list(csv.DictReader(stream))
    by_document = {}
    for record in records:
        old_name = record["plan_id"]
        name = (
            {"A": EARLY, "B": "H1_M4"}.get(old_name) if model == MODELS[0] else old_name
        )
        if name is None:
            continue
        check(record["config_hash"] == plans[name]["config_hash"], source)
        for d in docs:
            if d["split"] == record["split"] and d["plan_id"] == old_name:
                key = (d["split"], name, d["tokens_sha256"])
                check(
                    int(d["scored_tokens"]) == 1023 and key not in by_document, source
                )
                by_document[key] = float(d["nll_sum"])
    return by_document


def device_report(path: Path, plan: dict, mode: str, tokens_hash: str) -> dict:
    raw = read(path)
    check(
        raw["mode"] == mode
        and raw["config_hash"] == plan["config_hash"]
        and raw["assets"]["tokens_sha256"] == tokens_hash
        and raw["context_length"] == 1024
        and raw["quantize_current_kv"]
        and raw["device"]["soc_model"] == "SM8850"
        and "htp" in raw["backend_api"].lower()
        and raw["kv_store_bytes"] == plan["allocated_cache_bytes"]
        and raw["io_buffer_bytes"] > 0
        and len(raw["sessions"]) == 1,
        path,
    )
    return raw


def report(root: Path, model: str, output: Path, archive: Path) -> None:
    run = root / model
    plans = read(run / "plans.json")
    groups = read(run / "data_manifest.json")["windows"]
    previous = gpu_scores(model, plans)
    assets = sources(archive, model)[1]
    prompt = digest(assets / read(assets / "assets.json")["boundary_prompt"])
    rawdir = run / "htp_runs"
    documents, scores, timings = [], [], []
    for name, plan in plans.items():
        f = rawdir / name / "performance.json"
        raw = device_report(f, plan, "generate", prompt)
        check(
            len(raw["generated"]) == 128
            and raw["prompt_tokens"] == 897
            and len(raw["decode_step_s"]) == 127
            and raw["sessions"][0]["cached_tokens_at_end"] == 1024
            and not raw.get("diagnostic_only")
            and not raw["op_profiles"]
            and all(
                math.isfinite(raw[k]) and raw[k] > 0
                for k in ("ttft_s", "prefill_tok_per_s", "decode_tok_per_s")
            ),
            f,
        )
        timings.append(
            dict(
                plan=name,
                ttft_ms=raw["ttft_s"] * 1000,
                prefill_tok_s=raw["prefill_tok_per_s"],
                decode_tok_s=raw["decode_tok_per_s"],
                kv_store_bytes=raw["kv_store_bytes"],
                io_buffer_bytes=raw["io_buffer_bytes"],
                burst_power=raw["burst_power"],
                runs=1,
                raw_sha256=digest(f),
            )
        )
    names = sorted(plans)
    for split in ("validation", "test"):
        stage = {}
        for name in names:
            values, cuda = [], []
            for doc in groups[split]:
                f = rawdir / name / Path(doc["file"]).with_suffix(".json")
                r = device_report(f, plans[name], "score", doc["tokens_sha256"])
                loss = r["nll_sum"]
                check(
                    r["scored_tokens"] == 1023 and math.isfinite(loss) and loss >= 0, f
                )
                values.append(loss)
                old = previous.get((split, name, doc["tokens_sha256"]))
                if old is not None:
                    cuda.append(old)
                documents.append(
                    dict(
                        split=split,
                        plan=name,
                        title=doc["title"],
                        file=doc["file"],
                        tokens_sha256=doc["tokens_sha256"],
                        scored_tokens=1023,
                        nll_sum=loss,
                        cuda_nll_sum=old,
                        raw_sha256=digest(f),
                    )
                )
            check(len(values) == 8 and len(cuda) in (0, 8), run / "data_manifest.json")
            stage[name] = (
                math.fsum(values) / 8184,
                math.fsum(cuda) / 8184 if cuda else None,
            )
        for name, (nll, gpu) in stage.items():
            scores.append(
                dict(
                    split=split,
                    plan=name,
                    scored_tokens=8184,
                    nll=nll,
                    ppl=math.exp(nll),
                    nll_minus_early=nll - stage[EARLY][0],
                    cuda_nll=gpu,
                    htp_minus_cuda_nll=nll - gpu if gpu is not None else None,
                    config_hash=plans[name]["config_hash"],
                )
            )
        if split == "validation":
            winner = min(stage, key=lambda n: (stage[n][0], n != EARLY, n))
            gpu_winner = min(
                (n for n in stage if stage[n][1] is not None),
                key=lambda n: (stage[n][1], n != EARLY, n),
            )
            common = [n for n in stage if stage[n][1] is not None]
            gap = stage[gpu_winner][0] - stage[winner][0]
            matched_gap = stage[gpu_winner][0] - min(stage[n][0] for n in common)
            names = sorted({EARLY, winner, gpu_winner})
            selection = run / "htp_validation_selection.json"
            decision = read(selection)
            check(
                winner == decision["winner"]
                and names == sorted(decision["selected_test_plans"]),
                selection,
            )
    out = output / model
    export_csv(out / "quality.csv", scores)
    export_csv(out / "document_nll.csv", documents)
    export_csv(out / "performance.csv", timings)
    timing = {r["plan"]: r for r in timings}
    lines = [
        f"# {model} K5/V3 · Galaxy S26 Ultra",
        "",
        "| 배치 | Validation NLL | PPL | Early 대비 NLL | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | KV (MiB) | I/O (MiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in (r for r in scores if r["split"] == "validation"):
        t = timing[row["plan"]]
        lines.append(
            f"| {row['plan']} | {row['nll']:.6f} | {row['ppl']:.4f} | {row['nll_minus_early']:+.6f} | {t['ttft_ms']:.2f} | {t['prefill_tok_s']:.2f} | {t['decode_tok_s']:.2f} | {t['kv_store_bytes'] / 2**20:.3f} | {t['io_buffer_bytes'] / 2**20:.3f} |"
        )
    lines.extend(
        [
            "",
            f"8개 validation 문서에서 HTP NLL이 가장 낮은 배치는 **{winner}**였다. 기존 CUDA 측정 범위에서 가장 낮은 배치는 **{gpu_winner}**였다.",
            f"CUDA 선택 배치와 HTP 최저 배치의 HTP NLL 차이는 12개 후보 기준 **{gap:+.6f} nats/token**이었다. 두 장치에서 공통으로 측정한 {len(common)}개 후보 내의 차이는 {matched_gap:+.6f}였다.",
            "",
            "## 선택 후 test",
            "",
            "| 배치 | HTP NLL | PPL | Early 대비 NLL |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in (r for r in scores if r["split"] == "test"):
        lines.append(
            f"| {row['plan']} | {row['nll']:.6f} | {row['ppl']:.4f} | {row['nll_minus_early']:+.6f} |"
        )
    lines.extend(
        [
            "",
            "품질은 각 8문서의 총 8,184개 정답 토큰으로 집계했다. 속도는 배치별 897+128 한 번씩 측정했다.",
            "",
            "[문서별 원시 점수와 해시](document_nll.csv) · [동일 배치의 GPU 측정과 비교](quality.csv) · [속도와 메모리](performance.csv)",
            "",
        ]
    )
    (out / "results.md").write_text("\n".join(lines))
    print(
        model,
        "HTP validation winner",
        winner,
        "GPU winner among measured masks",
        gpu_winner,
    )


def plot_measured_attention(root: Path, paths: list[Path]) -> None:
    """Display measured layers only. Empty spans retain their actual depth."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    order = ("K4/V2", "K4/V4", "K8/V2", "K8/V4")
    colors = ("#a33827", "#d08720", "#305797", "#25816c")
    peak = 0.0
    for model, label, layers, ax in zip(
        MODELS, ("1.7B", "4B", "8B"), (28, 36, 36), axes, strict=True
    ):
        values = {}
        for p in paths:
            d = read(p)
            if d["model_id"] != model:
                continue
            rows = d["rows"]
            check(
                tuple(d["states"]) == order
                and len(rows) == 8
                and len({r["tokens_sha256"] for r in rows}) == 8,
                p,
            )
            energy = math.fsum(r["reference_energy"] for r in rows)
            check(
                energy > 0
                and p.parent.parent.parent.name == model
                and d["layer"] not in values,
                p,
            )
            values[d["layer"]] = [
                100 * math.fsum(r["error_sums"][s] for r in rows) / energy
                for s in range(4)
            ]
            peak = max(peak, *values[d["layer"]])
        for s, (name, color) in enumerate(zip(order, colors, strict=True)):
            ax.plot(
                range(layers),
                [values[i][s] if i in values else math.nan for i in range(layers)],
                color=color,
                marker="o",
                markersize=3,
                linewidth=1.15,
                label=name,
            )
        ax.set(
            xlim=(-0.8, layers - 0.2),
            ylim=(0, None),
            xlabel="Layer (0-based)",
            title=f"Qwen3-{label}   ·   {len(values)}/{layers} layers",
        )
        ax.grid(axis="y", alpha=0.22)
    axes[0].set(
        ylabel="Squared error / FP16-KV output energy (%)",
        ylim=(0, max(1.0, peak * 1.10)),
    )
    axes[-1].legend(loc="upper right", frameon=False)
    fig.suptitle(
        "Attention outputs on Galaxy S26 Ultra HTP · 8 matched documents per measured layer"
    )
    tmp = root / "attention_progress.tmp.png"
    fig.savefig(tmp, dpi=155)
    plt.close(fig)
    tmp.replace(root / "attention_progress.png")


def update(root: Path, out: Path, archive: Path) -> bool:
    lines = [
        "# Galaxy S26 Ultra K5/V3 실험 진행 현황",
        "",
        "| 모델 | Attention 실측 레이어 | 검증된 빌드 / 12 | 897+128 실측 / 12 | Validation 문서 실측 / 96 | Test 문서 실측 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    finished = 0
    measured = []
    for model in MODELS:
        run = root / model
        built = len(list(run.glob("bundles/*/convert_report.json")))
        actual = run / "htp_runs"
        perf = len(list(actual.glob("*/performance.json")))
        val = len(list(actual.glob("*/validation_??.json")))
        test = len(list(actual.glob("*/test_??.json")))
        decision = run / "htp_validation_selection.json"
        target = (
            8 * len(read(decision)["selected_test_plans"])
            if decision.exists()
            else None
        )
        layers = list((run / "attention" / "results").glob("layer_??_0_8.json"))
        measured.extend(layers)
        lines.append(
            f"| {model} | {len(layers)}/{28 if model == MODELS[0] else 36} | {built}/12 | {perf}/12 | {val}/96 | {test}/{target or '선발 후 확정'} |"
        )
        if target is not None and (built, perf, val, test) == (12, 12, 96, target):
            if not (out / model / "results.md").exists():
                report(root, model, out, archive)
            finished += 1
    lines.extend(
        [
            "",
            "검증을 통과해 저장된 기기 실행만 집계한다. Test는 각 모델의 validation 선발 결과가 확정된 뒤 진행한다.",
            "",
        ]
    )
    path = root / "status.md"
    content = "\n".join(lines)
    if not path.exists() or path.read_text().partition("\n\n")[2] != content:
        if measured:
            plot_measured_attention(root, measured)
        tmp = path.with_suffix(".md.tmp")
        tmp.write_text(
            datetime.now().astimezone().isoformat(timespec="seconds") + "\n\n" + content
        )
        tmp.replace(path)
    return finished == len(MODELS) and len(measured) == 100


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", choices=MODELS)
    mode.add_argument(
        "--watch",
        action="store_true",
        help="Publish device progress and audited per-model tables as measurements finish.",
    )
    parser.add_argument("--output", type=Path, default=PROTOCOL.parent)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.watch:
        while not update(args.root, args.output, args.archive):
            time.sleep(60)
    else:
        report(args.root, args.model, args.output, args.archive)
