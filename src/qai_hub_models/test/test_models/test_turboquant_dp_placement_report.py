# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for document pairing, PPL pooling and paired bootstrap outputs."""

import csv
import importlib
import json
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def report(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("dp_placement_report")


def _write(folder: Path, rows: list[dict]) -> None:
    with (folder / "document_nll.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture
def docs(report: ModuleType) -> list[dict]:
    rows = []
    for i, model in enumerate(report.MODELS):
        for j, method in enumerate(report.METHODS):
            # Configuration and token identities may repeat across models.
            k = (6, 6, 5, 4)[j]
            for f in range(8):
                nll = 2 + i + f / 8 + (0, 0.25, 0.125, (f - 4) / 16)[j]
                rows.append(
                    dict(
                        model=model,
                        method=method,
                        file=f"test_{f:02}.bin",
                        title=f"Article {f}",
                        tokens_sha256=f"token{f}",
                        scored_tokens=1023,
                        nll_sum=nll * 1023,
                        mean_nll=nll,
                        ppl=math.exp(nll),
                        config_hash=f"mask{j}",
                        k_mean=k,
                        v_mean=8 - k,
                        cache_bytes=30277632,
                        source="gpu",
                        raw_sha256=f"raw{i}{j}{f}",
                    )
                )
    return rows


def test_pooled_ppl_and_paired_bootstrap(
    report: ModuleType, tmp_path: Path, docs: list[dict]
) -> None:
    np.random.default_rng(17).shuffle(docs)
    _write(tmp_path, docs)
    report.publish(tmp_path)
    summary = _read(tmp_path / "summary.csv")
    pairs = _read(tmp_path / "paired.csv")
    assert len(summary) == 20 and len(pairs) == 25
    delta = (np.arange(8) - 4) / 16
    resamples = np.random.default_rng(42).choice(delta, (20_000, 8))
    interval = np.quantile(resamples.mean(1), [0.025, 0.975])
    for i, model in enumerate(report.MODELS):
        controls = {p["method"]: p for p in summary if p["model"] == model}
        expected = 2 + i + 3.5 / 8
        assert int(controls["odd"]["scored_tokens"]) == 8184
        assert float(controls["odd"]["ppl"]) == pytest.approx(math.exp(expected))
        paired = {(p["method"], p["control"]): p for p in pairs if p["model"] == model}
        assert set(paired) == {
            ("fixed", "odd"),
            ("fixed", "boundary"),
            ("ctf", "odd"),
            ("ctf", "boundary"),
            ("ctf", "fixed"),
        }
        row = paired["ctf", "odd"]
        assert [int(row[k]) for k in ("better_docs", "worse_docs", "equal_docs")] == [
            4,
            3,
            1,
        ]
        assert float(row["delta_nll"]) == pytest.approx(delta.mean())
        assert [float(row["lower_95"]), float(row["upper_95"])] == pytest.approx(
            interval
        )
        assert float(row["ppl_reduction_pct"]) == pytest.approx(
            100 * (1 - math.exp(delta.mean()))
        )
    _write(tmp_path, docs[::-1])
    report.publish(tmp_path)
    (tmp_path / "paired.csv").write_text("preserve")
    with pytest.raises(ValueError, match="Existing results differ"):
        report.publish(tmp_path)
    assert (tmp_path / "paired.csv").read_text() == "preserve"


@pytest.mark.parametrize(
    ("column", "bad_value", "message"),
    [
        ("model", "unknown", "Unexpected"),
        ("method", "extra", "Unexpected"),
        ("file", "test_01.bin", "duplicate"),
        ("tokens_sha256", "different", "Unpaired"),
        ("scored_tokens", 1024, "Invalid document"),
        ("nll_sum", math.nan, "Invalid document"),
        ("mean_nll", 0.5, "Invalid document"),
        ("ppl", 1.0, "Invalid document"),
        ("config_hash", "different", "Inconsistent plan"),
        ("k_mean", 5, "Inconsistent plan"),
        ("cache_bytes", 123, "Inconsistent plan"),
    ],
)
def test_reject_invalid_records(
    report: ModuleType,
    tmp_path: Path,
    docs: list[dict],
    column: str,
    bad_value: object,
    message: str,
) -> None:
    docs[0][column] = bad_value
    _write(tmp_path, docs)
    with pytest.raises(ValueError, match=message):
        report.publish(tmp_path)
    assert not (tmp_path / "summary.csv").exists()


def test_reject_missing_and_repeated_tokens(
    report: ModuleType, tmp_path: Path, docs: list[dict]
) -> None:
    _write(tmp_path, docs[:-1])
    with pytest.raises(ValueError, match="Incomplete"):
        report.publish(tmp_path)
    for row in docs:
        if row["file"] == "test_01.bin":
            row["tokens_sha256"] = "token0"
    _write(tmp_path, docs)
    with pytest.raises(ValueError, match="repeated"):
        report.publish(tmp_path)


def test_published_gpu_comparison(report: ModuleType, tmp_path: Path) -> None:
    """Verify the real paired windows and static masks without model weights."""
    folder = TOOLS / "experiments" / "dp_placement_gpu"
    docs = _read(folder / "document_nll.csv")
    _write(tmp_path, docs)
    report.publish(tmp_path)
    for filename in ("summary.csv", "paired.csv"):
        actual = _read(tmp_path / filename)
        archived = _read(folder / filename)
        for a, b in zip(actual, archived, strict=True):
            for key, value in a.items():
                if key in {"model", "method", "control", "config_hash"}:
                    assert b[key] == value
                else:
                    assert float(b[key]) == pytest.approx(float(value), abs=1e-12)
    manifest = json.loads((folder / "manifest.json").read_text())
    for model in report.MODELS:
        data = manifest[model]
        plans = data["plans"]
        n = len(plans["fixed"]["bits"])
        for method in report.METHODS:
            p = plans[method]
            bits = p["bits"]
            assert len(bits) == n
            assert p["cache_bytes"] == 1024 * 8 * 132 * n
            assert all(
                r["config_hash"] == p["config_hash"]
                for r in docs
                if (r["model"], r["method"]) == (model, method)
            )
            if method in ("odd", "boundary"):
                for i, pair in enumerate(bits):
                    k8 = i % 2 == 1 if method == "odd" else min(i, n - 1 - i) < n // 4
                    assert pair == [8 if k8 else 4, 2]
            else:
                h = n // 4 if method == "fixed" else int(data["search"]["winner"][1:])
                assert (
                    sorted(bits)
                    == [[4, 2]] * (2 * h) + [[4, 4]] * (n - 3 * h) + [[8, 4]] * h
                )
