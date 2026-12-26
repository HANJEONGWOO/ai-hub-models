# SPDX-License-Identifier: BSD-3-Clause
"""Exercise layer-budget reports with different validation and test optima."""

import csv
import importlib
import json
import math
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(reversed(rows))


@pytest.mark.parametrize("model", ["qwen3_1_7b", "qwen3_4b", "qwen3_8b"])
def test_validation_only_sweep(
    model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    report = importlib.import_module("dp_sweep_summary")
    folder = tmp_path / model
    folder.mkdir()
    source = report.REPORT / model / "plans.json"
    (folder / "plans.json").write_bytes(source.read_bytes())
    plans = json.loads(source.read_text())
    documents, comparisons = [], []
    scores = {}
    for split in ("validation", "test"):
        for name in (*plans, "fixed", "early"):
            # h02 wins on validation, but h00 is better on test.
            h = int(name[1:]) if name in plans else 0
            loss = 2 + abs(h - (2 if split == "validation" else 0)) / 32
            if split == "validation" and name in plans:
                scores[name] = loss
            key = dict(
                split=split,
                plan=name,
                mean_nll=loss,
                config_hash=plans.get(name, {}).get("config_hash", name),
            )
            documents.extend(
                dict(
                    **key,
                    file=str(i),
                    tokens_sha256=f"{split}_{i}",
                    scored_tokens=1023,
                    nll_sum=loss * 1023,
                )
                for i in range(8)
            )
            comparisons.append(
                dict(
                    **key,
                    scored_tokens=8184,
                    nll_sum=loss * 8184,
                    ppl=math.exp(loss),
                    local_error_pct=plans.get(name, {}).get("local_error_pct", 0),
                )
            )
    _write(folder / "document_nll.csv", documents)
    _write(folder / "comparison.csv", comparisons)
    (folder / "search.json").write_text(json.dumps(report.run_search(scores)))
    masks, means, test, search = report.validated(folder)
    assert masks == plans
    assert search[report.PRIMARY]["winner"] == "h02"
    assert search["exhaustive"]["winner"] == "h02"
    assert means["test", "h02"] == 2 + 2 / 32
    assert all(test["h02"] > test["h00"])
    documents[0]["tokens_sha256"] = "wrong"
    _write(folder / "document_nll.csv", documents)
    with pytest.raises(ValueError, match="Unpaired"):
        report.validated(folder)
    documents[0]["tokens_sha256"] = "validation_0"
    _write(folder / "document_nll.csv", documents)
    # Reject a saved search based on the test optimum.
    wrong = report.run_search({p: means["test", p] for p in plans})
    (folder / "search.json").write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="Search decisions"):
        report.validated(folder)
