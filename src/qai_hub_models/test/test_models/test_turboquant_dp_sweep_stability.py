# SPDX-License-Identifier: BSD-3-Clause
"""Verify selection-only validation subsampling on synthetic NLL curves."""

import csv
import importlib
import json
import math
from pathlib import Path
from types import ModuleType

import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def stability(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("dp_sweep_stability")


def synthetic(n: int = 10) -> list[dict]:
    # h04 beats h00 only if at least three of the first four files are chosen.
    rows = []
    for i in range(8):
        for h in range(n):
            mean = 2 + h / 10
            if h == 4:
                mean = 1.5 if i < 4 else 2.5
            rows.append(
                dict(
                    split="validation",
                    plan=f"h{h:02d}",
                    file=f"v{i}",
                    tokens_sha256=f"doc{i}",
                    config_hash=f"cfg{h}",
                    scored_tokens=1023,
                    nll_sum=1023 * mean,
                    mean_nll=mean,
                )
            )
    return rows


@pytest.mark.parametrize(
    ("model", "size"), [("qwen3_1_7b", 10), ("qwen3_4b", 13), ("qwen3_8b", 13)]
)
def test_validation_halves(stability: ModuleType, model: str, size: int) -> None:
    rows = synthetic(size)
    summary, details = stability.analyze(model, rows)
    # None of these rows may be used, even their score fields are absent.
    rows.extend(
        [
            {"split": "test"},
            {"split": "validation", "plan": "fixed"},
            {"split": "validation", "plan": "early"},
        ]
    )
    assert stability.analyze(model, reversed(rows)) == (summary, details)
    assert len(details) == 70 * len(stability.METHODS)
    assert len({r["selection_files"] for r in details}) == 70
    for r in details:
        s, h = r["selection_files"].split(), r["held_files"].split()
        assert len(s) == len(h) == 4 and len(set(s + h)) == 8
        assert s == sorted(s) and h == sorted(h)
    methods = {r["method"]: r for r in summary}
    ex = methods["exhaustive"]
    assert ex["hits"] == ex["subsets"] == 70
    assert ex["mean_probes"] == size
    assert ex["mean_held_delta_nll"] == ex["max_regret_ppl_pct"] == 0
    assert ex["full_winner"] == "h00" and ex["full_winner_hits"] == 53
    wins = json.loads(ex["winner_counts"])
    assert wins["h00"] == 53 and wins["h04"] == 17 and sum(wins.values()) == 70
    local = methods["local"]
    assert local["mean_probes"] == 4
    assert local["hits"] == 53 and local["full_winner_hits"] == 70
    assert local["max_regret_ppl_pct"] == pytest.approx(100 * math.expm1(0.5))
    assert local["mean_regret_ppl_pct"] == pytest.approx(
        100 * (16 * math.expm1(0.25) + math.expm1(0.5)) / 70
    )
    assert local["mean_held_delta_nll"] == pytest.approx(-(16 * 0.25 + 0.5) / 70)


def test_incomplete_or_unpaired_grid(stability: ModuleType) -> None:
    rows = synthetic()
    for bad in (rows[1:], [*rows, rows[0]]):
        with pytest.raises(ValueError, match=r"distinct paired|duplicate"):
            stability.analyze("qwen3_1_7b", bad)
    for name, value in (
        ("scored_tokens", 1022),
        ("tokens_sha256", "different"),
        ("config_hash", "different"),
        ("mean_nll", math.nan),
        ("nll_sum", 1.0),
    ):
        bad = [{**rows[0], name: value}, *rows[1:]]
        with pytest.raises(ValueError, match="validation"):
            stability.analyze("qwen3_1_7b", bad)


def test_stability_exports(stability: ModuleType, tmp_path: Path) -> None:
    for model in stability.MODELS:
        rows = synthetic(10 if model == "qwen3_1_7b" else 13)
        folder = tmp_path / model
        folder.mkdir()
        with (folder / "document_nll.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            writer.writerow({"split": "test", "plan": "h00", "nll_sum": "not read"})
    stability.report(tmp_path, details=True)
    for file, n in (("stability", 15), ("stability_subsets", 1050)):
        with (tmp_path / f"{file}.csv").open(newline="") as stream:
            assert len(list(csv.DictReader(stream))) == n
