# SPDX-License-Identifier: BSD-3-Clause
"""Plot only nested runs and preserve the single full-pool result."""

from __future__ import annotations

import importlib
from collections import Counter, defaultdict
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def charts(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("kvcal_figures")


def _example(charts: ModuleType) -> dict:
    out = defaultdict(list)
    rng = np.random.default_rng(123)
    for model, base in zip(charts.MODELS, [20, 16], strict=True):
        for n in charts.SIZES:
            args = dict(model=model, cohort="nested", n=n)
            for table, methods in (
                ("summary", charts.METHODS),
                ("adaptive_calibration", charts.ADAPTIVE),
            ):
                for i, method in enumerate(methods):
                    row = dict(**args, method=method)
                    gap = (1.7 + rng.random() + 0.2 * i) / np.sqrt(n)
                    out[table].append(
                        dict(
                            **row,
                            test_ppl=base - 0.3 + gap / 3,
                            dp_ppl=base,
                            oracle_ppl=base - 0.3,
                            ppl_improvement_pct=0.5 - gap,
                            regret=gap / 100,
                            optimal_rate=0 if n == 64 else 0.04 * i,
                        )
                    )
                    out["ranking"].append(
                        dict(
                            **row,
                            family="predict" if table == "summary" else "allocate",
                            spearman=1 - gap / 4,
                        )
                    )
            for s in range(100 if n < 64 else 1):
                out["seed_results"].append(
                    dict(
                        **args,
                        method="mean",
                        seed=s,
                        selected=int(rng.choice(charts.CODES[: max(2, 64 // n)])),
                    )
                )
        depths = Counter()
        for code in charts.CODES[1:]:
            h = (code & -code).bit_length()
            depths[h] += 1
            out["depth_candidates"].append(
                dict(
                    model=model,
                    code=code,
                    depth=h,
                    n=64,
                    group_count=code.bit_count(),
                    cal_sd=0.03 / h,
                    test_sd=0.025 / h,
                )
            )
        for h, count in depths.items():
            for n in charts.SIZES:
                se = 0.03 / (h * np.sqrt(n))
                out["depth_analysis"].append(
                    dict(
                        model=model,
                        depth=h,
                        placements=count,
                        n=n,
                        se=se,
                        test_rmse=se + 0.003,
                        cal_rmse=se * np.sqrt(1 - n / 64),
                    )
                )
    return out


def test_calibration_plot_scope(charts: ModuleType) -> None:
    out = _example(charts)
    model = next(iter(charts.MODELS))
    spec = charts.CURVES["spearman"]
    rows = out["ranking"]
    rows.append({**rows[0], "cohort": "legacy", "spearman": -2})
    values, inputs = charts._series(out, spec, model, charts.METHODS)
    assert len(inputs) == 36
    assert all(r["family"] == "predict" and r["cohort"] == "nested" for r in inputs)
    assert values["mean"][0] == rows[0]["spearman"]
    rows.append(rows[0])
    with pytest.raises(ValueError, match="duplicate"):
        charts._series(out, spec, model, charts.METHODS)


def test_calibration_figures(charts: ModuleType, tmp_path: Path) -> None:
    out = _example(charts)
    for table in ("summary", "seed_results", "adaptive_calibration"):
        out[table].append({**out[table][-1], "cohort": "legacy"})
    files = charts.plot(tmp_path, out)
    assert len(set(files)) == 8
    assert all((tmp_path / f).read_bytes().startswith(b"\x89PNG") for f in files)
    path = tmp_path / "selection.png"
    before = path.read_bytes()
    out["seed_results"].reverse()
    charts._selection(path, out)
    assert path.read_bytes() == before
    out["seed_results"].append(out["seed_results"][1])
    with pytest.raises(ValueError, match="one mean selection"):
        charts._selection(path, out)
    assert path.read_bytes() == before
