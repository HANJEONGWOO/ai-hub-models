# SPDX-License-Identifier: BSD-3-Clause
"""Export Qwen3 KV-head precision assignments and paired validation/test losses."""

from __future__ import annotations

import argparse
from pathlib import Path

import xlsxwriter
from head_kv_figures import (
    ERRORS,
    GAINS,
    INK,
    METHODS,
    MODELS,
    PLANS,
    REPORT,
    TIERS,
    matrices,
    scores,
)
from ranked_kv_figures import COLORS, LABELS


def write_workbook(report: Path) -> None:
    # Check all three model exports before opening the workbook for writing.
    data = {
        name: (matrices(report / model, layers), scores(report / model))
        for model, (name, layers) in MODELS.items()
    }
    with xlsxwriter.Workbook(report / "head_allocation.xlsx") as book:
        title = book.add_format({"font_size": 15, "bold": True, "font_color": INK})
        note = book.add_format({"font_color": INK, "valign": "vcenter"})
        header = book.add_format(
            {"bg_color": INK, "font_color": "white", "bold": True, "valign": "vcenter"}
        )
        tier_formats = [
            book.add_format(
                {
                    "bg_color": COLORS[t],
                    "font_color": "white" if t == "high" else "#152631",
                    "bold": True,
                    "align": "center",
                }
            )
            for t in TIERS
        ]
        error = book.add_format({"num_format": '0.000"%"'})
        gain = book.add_format({"num_format": "0.000;[Red]-0.000;0.000"})
        nll = book.add_format({"num_format": "0.000000"})
        ppl = book.add_format({"num_format": "0.0000"})
        delta = book.add_format({"num_format": "+0.00%;-0.00%;0.00%"})

        def table(
            name: str,
            heading: str,
            notes: list[str],
            columns: list[str],
            widths: list[int],
            count: int,
        ) -> xlsxwriter.worksheet.Worksheet:
            sheet = book.add_worksheet(name)
            sheet.hide_gridlines(2)
            sheet.set_zoom(90)
            sheet.set_row(0, 26)
            sheet.merge_range(0, 0, 0, len(columns) - 1, heading, title)
            for i, text in enumerate(notes, 1):
                sheet.set_row(i, 20)
                sheet.merge_range(i, 0, i, len(columns) - 1, text, note)
            for i, width in enumerate(widths):
                sheet.set_column(i, i, width)
            sheet.set_row(4, 24)
            sheet.write_row(4, 0, columns, header)
            sheet.freeze_panes(5, 2)
            sheet.autofilter(4, 0, 4 + count, len(columns) - 1)
            return sheet

        summary = table(
            "Summary",
            "Qwen3  ·  평균 K5/V3 예산에서 KV 배치별 전체 모델 품질",
            [
                "W4A16 · GPU · CL1024 · Validation과 Test 각 8문서, 8,184토큰 채점 · 기존 실험의 평가 문서를 재사용함",
                "Head는 각 KV 헤드의 상대오차를 동일하게 반영하고, Head weighted는 같은 레이어에서 참조 출력 에너지에 비례해 가중함",
                "NLL과 PPL은 낮을수록 좋음 · PPL 변화율은 같은 모델의 Layer Fixed 대비 증감률 · 레이어 및 헤드 오차는 calibration 기준",
            ],
            [
                "모델",
                "배치",
                "레이어 오차",
                "헤드 오차",
                "Val NLL",
                "Val PPL",
                "Val PPL 변화율",
                "Test NLL",
                "Test PPL",
                "Test PPL 변화율",
            ],
            [18, 21, 16, 16, 14, 14, 19, 14, 14, 20],
            len(data) * len(METHODS),
        )
        row = 5
        for name, (values, results) in data.items():
            for plan, label in METHODS.items():
                summary.set_row(row, 20)
                summary.write_url(row, 0, f"internal:'{name}'!A1", string=name)
                summary.write_string(row, 1, label)
                local = results["validation", plan]
                summary.write_number(row, 2, local["local_error_pct"], error)
                summary.write_number(row, 3, local["mean_head_error_pct"], error)
                for split, col in (("validation", 4), ("test", 7)):
                    result = results[split, plan]
                    reference = results[split, "fixed"]["ppl"]
                    summary.write_number(row, col, result["mean_nll"], nll)
                    summary.write_number(row, col + 1, result["ppl"], ppl)
                    summary.write_number(
                        row, col + 2, result["ppl"] / reference - 1, delta
                    )
                row += 1

            layers, heads = values["fixed"].shape
            sheet = table(
                name,
                f"{name}  ·  {layers}개 레이어의 KV 헤드 {layers * heads}개 정밀도 배치",
                [
                    "레이어와 KV 헤드 번호는 0부터 시작 · 각 KV 헤드를 공유하는 Query 헤드의 출력을 함께 집계함",
                    "GPU calibration 8문서 · FP16-KV 참조 출력 에너지 대비 제곱오차 · 승격 이득은 이전 오차에서 승격 후 오차를 뺀 값 (%p)",
                    "    ·    ".join(LABELS[t] for t in TIERS)
                    + f"    ·    배치마다 Low {4 * layers}개, Medium {2 * layers}개, High {2 * layers}개",
                ],
                [
                    "레이어",
                    "KV 헤드",
                    "저→중 (%p)",
                    "중→고 (%p)",
                    "Low 오차",
                    "Medium 오차",
                    "High 오차",
                    *METHODS.values(),
                ],
                [12, 12, 17, 17, 15, 18, 15, 13, 17, 13, 21],
                layers * heads,
            )
            for index in range(layers * heads):
                cell = divmod(index, heads)
                row_id = index + 5
                sheet.write_row(row_id, 0, cell)
                for col, key in enumerate((*GAINS, *ERRORS), 2):
                    sheet.write_number(
                        row_id, col, values[key][cell], gain if key in GAINS else error
                    )
                for col, key in enumerate(("early", *PLANS), 7):
                    tier = values[key][cell]
                    sheet.write_string(
                        row_id, col, TIERS[tier].title(), tier_formats[tier]
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    write_workbook(parser.parse_args().report_dir)
