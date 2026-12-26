# SPDX-License-Identifier: BSD-3-Clause
"""Export DP layer assignments and their validation-selected budgets."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import xlsxwriter
from dp_sweep_figures import GOLD, GREEN, INK, MODELS, REPORT, load
from dp_sweep_search import run_search
from kv_plot_utils import COLORS, LABELS, rows

TIERS = ("high", "medium", "low")
GAINS = (("low", "medium"), ("medium", "high"))


def inputs(report: Path, model: str, n: int) -> tuple:
    folder = report / model
    ids = [f"h{h:02d}" for h in range(n // 3 + 1)]
    layers = sorted(rows(folder / "layers.csv"), key=lambda r: int(r["layer"]))
    if [int(r["layer"]) for r in layers] != list(range(n)):
        raise ValueError(f"Incomplete layer table for {model}")
    for layer in layers:
        for source, target in GAINS:
            delta = float(layer[f"{source}_error_pct"]) - float(
                layer[f"{target}_error_pct"]
            )
            gain = float(layer[f"gain_{source}_to_{target}_pp"])
            if not math.isclose(delta, gain, abs_tol=1e-12):
                raise ValueError(
                    f"Inconsistent gain for {model} layer {layer['layer']}"
                )

    plans, metrics = load(folder, ids)
    for key in ids:
        total = math.fsum(
            float(layer[t + "_error_pct"])
            for layer, t in zip(layers, plans[key]["tiers"], strict=True)
        )
        if not math.isclose(total / n, plans[key]["local_error_pct"], abs_tol=1e-12):
            raise ValueError(f"Inconsistent layer error in {folder}/{key}")
    search = run_search({k: float(metrics["validation", k]["mean_nll"]) for k in ids})
    if search != json.loads((folder / "search.json").read_text()):
        raise ValueError(f"Validation search mismatch in {folder}")
    return ids, layers, plans, metrics, search


def write_workbook(report: Path) -> None:
    data = {m: inputs(report, m, n) for m, (_, n) in MODELS.items()}
    with xlsxwriter.Workbook(report / "dp_sweep.xlsx") as book:
        title = book.add_format({"bold": True, "font_size": 15, "font_color": INK})
        note = book.add_format({"font_color": INK})

        def fill(color: str, number: str = "General") -> xlsxwriter.format.Format:
            return book.add_format(
                {
                    "bg_color": color,
                    "font_color": INK
                    if color in (COLORS["low"], COLORS["medium"])
                    else "white",
                    "align": "center",
                    "valign": "vcenter",
                    "bold": True,
                    "num_format": number,
                }
            )

        header, selected, full = fill(INK), fill(GREEN), fill(GOLD)
        colors = {t: fill(c) for t, c in COLORS.items()}
        errors = {t: fill(c, "0.0000") for t, c in COLORS.items()}
        bits, decimal, nll = (
            book.add_format({"num_format": fmt})
            for fmt in ("0.000", "0.0000", "0.000000")
        )

        def table(
            name: str, heading: str, context: str, cols: list[str], count: int
        ) -> xlsxwriter.worksheet.Worksheet:
            sheet = book.add_worksheet(name)
            sheet.hide_gridlines(2)
            sheet.freeze_panes(4, 2)
            sheet.set_zoom(85)
            sheet.set_landscape()
            sheet.fit_to_pages(1, 1)
            sheet.set_row(0, 26)
            sheet.merge_range(0, 0, 0, len(cols) - 1, heading, title)
            sheet.merge_range(1, 0, 1, len(cols) - 1, context, note)
            sheet.set_row(3, 23)
            sheet.write_row(3, 0, cols, header)
            sheet.set_column(0, len(cols) - 1, 17)
            sheet.autofilter(3, 0, 3 + count, len(cols) - 1)
            return sheet

        measures = [
            "H",
            "M",
            "L",
            "평균 K",
            "평균 V",
            "출력 오차 (%)",
            "검증 NLL",
            "검증 PPL",
            "Test NLL",
            "Test PPL",
        ]

        def write_measures(
            sheet: xlsxwriter.worksheet.Worksheet,
            row: int,
            col: int,
            plan: dict,
            metrics: dict,
        ) -> None:
            sheet.write_row(row, col, [plan[t + "_count"] for t in TIERS])
            sheet.write_row(
                row,
                col + 3,
                [plan["key_average_bits"], plan["value_average_bits"]],
                bits,
            )
            sheet.write(row, col + 5, plan["local_error_pct"], decimal)
            for offset, split in ((6, "validation"), (8, "test")):
                item = metrics[split, plan["plan_id"]]
                sheet.write(row, col + offset, float(item["mean_nll"]), nll)
                sheet.write(row, col + offset + 1, float(item["ppl"]), decimal)

        selection = table(
            "탐색 결과",
            "Qwen3  ·  DP 배정 후 검증 NLL로 선택한 예산과 Test 품질",
            "W4A16  ·  CL1024  ·  CTF = Coarse-to-Fine  ·  전수는 가능한 모든 H를 평가  ·  모델명을 누르면 레이어별 배치를 확인할 수 있습니다.",
            ["모델", "예산 탐색", "조회 수", *measures, "H 조회 순서"],
            2 * len(data),
        )
        selection.set_column(2, 5, 9)
        selection.set_column(6, 7, 11)
        selection.set_column(13, 13, 48)
        summary = table(
            "예산 비교",
            "Qwen3  ·  평균 4비트 예산별 동적 계획법 배치와 품질",
            "오차는 FP16-KV 대비 레이어별 Attention 출력 상대 제곱오차의 평균  ·  CTF 차수는 해당 예산을 조회한 단계이며 빈칸은 미조회입니다.",
            ["모델", *measures, "KV (MiB)", "탐색 선택", "CTF 차수"],
            sum(len(v[0]) for v in data.values()),
        )
        summary.set_column(1, 3, 6)
        summary.set_column(4, 5, 11)
        row = result = 4
        for mid, (name, n) in MODELS.items():
            ids, layers, plans, metrics, search = data[mid]
            ctf, exhaustive = search["coarse_to_fine"], search["exhaustive"]
            winner, best = ctf["winner"], exhaustive["winner"]
            rounds = {p: i for i, step in enumerate(ctf["rounds"], 1) for p in step}
            link = f"internal:'{name}'!A1"

            for key in ids:
                plan = plans[key]
                summary.write_url(row, 0, link, string=name)
                write_measures(summary, row, 1, plan, metrics)
                summary.write(row, 11, plan["allocated_cache_bytes"] / 2**20, bits)
                if key in (winner, best):
                    label = (
                        "CTF + 전수"
                        if winner == best
                        else ("CTF" if key == winner else "전수")
                    )
                    summary.write(row, 12, label, selected if key == winner else full)
                if key in rounds:
                    summary.write(row, 13, rounds[key])
                row += 1

            for label, trial, style in (
                ("CTF", ctf, selected),
                ("전수", exhaustive, full),
            ):
                selection.write_url(result, 0, link, string=name)
                selection.write(result, 1, label, style)
                selection.write(result, 2, trial["count"])
                write_measures(selection, result, 3, plans[trial["winner"]], metrics)
                selection.write(
                    result,
                    13,
                    " → ".join(
                        ", ".join(str(int(p[1:])) for p in step)
                        for step in trial["rounds"]
                    ),
                )
                result += 1

            sheet = table(
                name,
                f"{name}  ·  DP 배정    /    CTF {winner}    /    전수 {best}",
                "    ".join(LABELS[t] for t in TIERS)
                + "    ·    오차 열의 셀 색상은 CTF 배정  ·  초록색 헤더는 CTF, 갈색은 전수 탐색에서만 선택한 예산입니다.",
                [
                    "레이어",
                    "DP CTF",
                    "DP 전수",
                    "L 오차 (%)",
                    "M 오차 (%)",
                    "H 오차 (%)",
                    "L→M 이득 (%p)",
                    "M→H 이득 (%p)",
                    *ids,
                ],
                n,
            )
            sheet.set_column(0, 0, 11)
            sheet.set_column(8, 7 + len(ids), 7)
            sheet.write(3, 8 + ids.index(best), best, full)
            sheet.write(3, 8 + ids.index(winner), winner, selected)
            for i, layer in enumerate(layers):
                sheet.write(i + 4, 0, i)
                for col, key in enumerate((winner, best), 1):
                    tier = plans[key]["tiers"][i]
                    sheet.write(i + 4, col, tier.title(), colors[tier])
                for j, tier in enumerate(reversed(TIERS), 3):
                    style = (
                        errors[tier] if tier == plans[winner]["tiers"][i] else decimal
                    )
                    sheet.write(i + 4, j, float(layer[f"{tier}_error_pct"]), style)
                for j, (source, target) in enumerate(GAINS, 6):
                    sheet.write(
                        i + 4, j, float(layer[f"gain_{source}_to_{target}_pp"]), decimal
                    )
                for j, key in enumerate(ids, 8):
                    t = plans[key]["tiers"][i]
                    sheet.write(i + 4, j, t[0].upper(), colors[t])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    write_workbook(parser.parse_args().report_dir)
