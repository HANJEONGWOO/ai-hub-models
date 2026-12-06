# SPDX-License-Identifier: BSD-3-Clause
"""Write per-layer reductions in local attention error for each Qwen model."""

from __future__ import annotations

import argparse
from pathlib import Path

import xlsxwriter
from gain_kv_figures import MODELS, REPORT, selected_gain_labels
from ranked_kv_figures import COLORS, rows


def write_workbook(report: Path) -> None:
    with xlsxwriter.Workbook(report / "relative_attention_output_error.xlsx") as book:
        title = book.add_format({"font_size": 15, "bold": True})
        header = book.add_format({"bold": True, "bottom": 1})
        number_format = {"num_format": "0.00"}
        normal = book.add_format(number_format)
        selected = {
            tier: book.add_format(
                {
                    **number_format,
                    "bg_color": COLORS[tier],
                    "font_color": "white" if tier == "high" else "#152631",
                    "bold": True,
                }
            )
            for tier in ("medium", "high")
        }
        for model, name in MODELS.items():
            records = sorted(
                rows(report / model / "layers.csv"), key=lambda r: int(r["layer"])
            )
            ranked_labels = selected_gain_labels(records)
            sheet = book.add_worksheet(name)
            sheet.set_column("A:A", 15)
            sheet.set_column("B:C", 30)
            sheet.set_column("D:D", 20)
            sheet.merge_range(
                "A1:D1",
                f"{name} · 정밀도 승격에 따른 Attention 출력 오차 감소량",
                title,
            )
            sheet.set_row(0, 24)
            sheet.merge_range(
                "A2:D2",
                "W4A16 · CL1024 · GPU calibration 8문서 · FP16-KV 기준 상대 제곱오차의 감소량 (%p)",
            )
            sheet.merge_range(
                "A3:D3",
                "Low = K4/V2   ·   Medium = K4/V4   ·   High = K8/V4   ·   중→고는 저→중 이후의 추가 이득",
            )
            sheet.merge_range(
                "A4:D4",
                f"#순위는 전체 {len(records)}개 레이어 중 색칠한 단계의 오차 감소량이 큰 순서다.",
            )
            sheet.write_row(
                4,
                0,
                [
                    "레이어 (0부터)",
                    "저→중 · V2→V4 (%p)",
                    "중→고 · K4→K8 (%p)",
                    "선택 배치 및 순위",
                ],
                header,
            )
            sheet.freeze_panes(5, 1)
            sheet.autofilter(4, 0, 4 + len(records), 3)
            for i, row in enumerate(records, start=5):
                choice = row["dp_tier"]
                sheet.write_number(i, 0, int(row["layer"]))
                sheet.write_number(
                    i,
                    1,
                    float(row["gain_low_to_medium_pp"]),
                    selected["medium"] if choice == "medium" else normal,
                )
                sheet.write_number(
                    i,
                    2,
                    float(row["gain_medium_to_high_pp"]),
                    selected["high"] if choice == "high" else normal,
                )
                sheet.write_string(i, 3, ranked_labels[row["layer"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    write_workbook(parser.parse_args().report_dir)
