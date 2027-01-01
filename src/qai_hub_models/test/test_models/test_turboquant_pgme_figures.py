# SPDX-License-Identifier: BSD-3-Clause
"""Regression checks for PGME plots with tied scores and empty position bins."""

from __future__ import annotations

import importlib
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def charts(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("pgme_figures")


@pytest.fixture
def example(charts: ModuleType) -> dict:
    out = defaultdict(list)
    for model in charts.MODELS:
        for n in charts.SIZES:
            for i, method in enumerate(charts.METHODS):
                nll = 2.7 + i / (100 * n)
                out["summary"].append(
                    dict(
                        model=model,
                        n=n,
                        method=method,
                        test_nll=nll,
                        test_ppl=np.exp(nll),
                    )
                )
            for probes in range(6):
                active = 0 if model == "qwen3_1_7b" and n == 64 else probes
                nll = 2.7 - active / (100 * n)
                out["probe_count"].append(
                    dict(
                        model=model,
                        n=n,
                        probes=probes,
                        test_nll=nll,
                        test_ppl=np.exp(nll),
                        evaluations=n * (9 + 3 * active),
                    )
                )
        for split in ("cv", "test"):
            for method, probes in charts.PREDICTORS:
                out["transfer"].append(
                    dict(
                        model=model,
                        split=split,
                        method=method,
                        probes=probes,
                        accuracy=0.7 + 0.03 * probes,
                        rmse=0.01 - 0.001 * probes,
                        regret=0.003 - 0.0001 * probes,
                    )
                )
        for split in ("calibration", "test"):
            meta = dict(model=model, split=split)
            for i, j in charts.PAIRS:
                for p in range(8):
                    if p not in (i, j):
                        out["redundancy"].append(
                            dict(
                                **meta,
                                i=i + 1,
                                j=j + 1,
                                probe=p + 1,
                                position="mixed",
                                pearson=(i - j) / 8,
                            )
                        )
            for position in charts.POSITIONS:
                points = [
                    row["pearson"]
                    for row in out["redundancy"]
                    if row["model"] == model
                    and row["split"] == split
                    and row["position"] == position
                ]
                out["redundancy_summary"].append(
                    dict(
                        **meta,
                        position=position,
                        count=len(points),
                        valid=len(points),
                        mean=np.mean(points) if points else None,
                        se=0.01 if points else None,
                    )
                )
    return out


def test_pgme_figures(charts: ModuleType, example: dict, tmp_path: Path) -> None:
    files = charts.plot(tmp_path, example)
    assert set(files) == {
        "nll.png",
        "ppl.png",
        "probe_count.png",
        "redundancy.png",
        "transfer.png",
    }
    for file in files:
        payload = (tmp_path / file).read_bytes()
        assert payload.startswith(b"\x89PNG") and len(payload) < 2**20
    # The order of triples must not change the vertical offsets or the means.
    example["redundancy"].reverse()
    target = tmp_path / "reversed.png"
    charts._redundancy(target, example)
    assert target.read_bytes() == (tmp_path / "redundancy.png").read_bytes()


def test_pgme_plot_inputs(charts: ModuleType, example: dict, tmp_path: Path) -> None:
    path = tmp_path / "invalid.png"
    rows = example["transfer"]
    rows[-1] = rows[-2]
    with pytest.raises(ValueError, match="duplicate"):
        charts._transfer(path, rows)
    example["probe_count"].pop()
    with pytest.raises(ValueError, match="Missing"):
        charts._probe_count(path, example["probe_count"])
    example["redundancy"][0]["pearson"] = None
    with pytest.raises(ValueError, match="counts differ"):
        charts._redundancy(path, example)
    assert not path.exists()
