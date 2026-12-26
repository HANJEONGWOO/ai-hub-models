# SPDX-License-Identifier: BSD-3-Clause
"""Check the Qwen DP sweep using archived CPU-readable inputs and results."""

import csv
import hashlib
import importlib
import json
import math
from collections import Counter
from pathlib import Path

import pytest
from scipy.optimize import linear_sum_assignment

from qai_hub_models.models.templates.llm.turboquant.config import (
    mixed_kv_allocation_plan,
)

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"
REPORT = TOOLS / "experiments/dp_sweep_gpu"
MODELS = {"qwen3_1_7b": 28, "qwen3_4b": 36, "qwen3_8b": 36}
BITS = {"high": [8, 4], "medium": [4, 4], "low": [4, 2]}


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_dp_excludes_k8v2_and_breaks_ties(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    allocator = importlib.import_module("dp_sweep_plans")
    # Make the forbidden K8/V2 option strictly cheaper than all permitted tiers.
    row = [0.0 if pair == (8, 2) else 0.25 for pair in allocator.OPTIONS]
    plans, _ = allocator.make_plans("qwen3_1_7b", [row] * 28)
    for plan in plans.values():
        h = plan["h"]
        assert (
            plan["tiers"]
            == ["low"] * (2 * h) + ["medium"] * (28 - 3 * h) + ["high"] * h
        )


@pytest.mark.parametrize("model", MODELS)
def test_dp_budget_optimality(model: str) -> None:
    """Assign layers to individual H/M/L slots independently of the DP."""
    folder = REPORT / model
    n = MODELS[model]
    layers = _rows(folder / "layers.csv")
    assert [int(row["layer"]) for row in layers] == list(range(n))
    costs = [{t: float(r[t + "_error_pct"]) for t in BITS} for r in layers]
    for layer, cost in zip(layers, costs, strict=True):
        assert all(math.isfinite(e) and e >= 0 for e in cost.values())
        for start, end in (("low", "medium"), ("medium", "high")):
            assert float(layer[f"gain_{start}_to_{end}_pp"]) == pytest.approx(
                cost[start] - cost[end], abs=1e-12
            )
    plans = json.loads((folder / "plans.json").read_text())
    assert sorted(plans) == [f"h{h:02d}" for h in range(n // 3 + 1)]
    for name, plan in plans.items():
        h = int(name[1:])
        quotas = {"high": h, "medium": n - 3 * h, "low": 2 * h}
        tiers = plan["tiers"]
        assert len(tiers) == n
        for tier, count in quotas.items():
            ids = [i for i, t in enumerate(tiers) if t == tier]
            assert ids == plan[tier + "_layers"]
            assert len(ids) == plan[tier + "_count"] == count
        bits = [BITS[t] for t in tiers]
        assert plan["k8_layers"] == plan["high_layers"]
        assert plan["v4_layers"] == [i for i, (_, v) in enumerate(bits) if v == 4]
        assert sum(k + v for k, v in bits) == 8 * n
        assert plan["key_average_bits"] == pytest.approx(4 + 4 * h / n)
        assert plan["value_average_bits"] == pytest.approx(4 - 4 * h / n)
        for key, value in mixed_kv_allocation_plan(bits).items():
            assert plan[key] == value
        vectors = n * 8 * 1024
        assert plan["packed_payload_bytes"] == vectors * 128
        assert plan["norm_bytes"] == vectors * 4
        assert plan["allocated_cache_bytes"] == vectors * (128 + 4)

        # Equal-cost optima can use different masks, so compare the actual loss.
        slots = list(Counter(quotas).elements())
        matrix = [[layer[t] for t in slots] for layer in costs]
        rows, cols = linear_sum_assignment(matrix)
        optimum = math.fsum(matrix[i][j] for i, j in zip(rows, cols, strict=True))
        actual = math.fsum(costs[i][t] for i, t in enumerate(tiers))
        assert actual == pytest.approx(optimum, abs=1e-10)
        assert plan["local_error_pct"] == pytest.approx(actual / n, abs=1e-12)


@pytest.mark.parametrize("model", MODELS)
def test_dp_score_identity(model: str) -> None:
    folder = REPORT / model
    windows = json.loads((folder / "windows.json").read_text())
    evaluation = json.loads((folder / "evaluation_identity.json").read_text())
    assert evaluation["model_id"] == model
    for path, field in (
        (REPORT / "protocol.json", "protocol_sha256"),
        (folder / "windows.json", "windows_sha256"),
        (folder / "plans.json", "plans_sha256"),
        (folder / "calibration_identity.json", "calibration_sha256"),
    ):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == evaluation[field]
    tokens = {
        (split, doc["file"]): doc["tokens_sha256"]
        for split, docs in windows.items()
        for doc in docs
    }
    assert len(tokens) == len(set(tokens.values())) == 24
    assert len({d["document_sha256"] for docs in windows.values() for d in docs}) == 24

    calibration = json.loads((folder / "calibration_identity.json").read_text())
    assert calibration["calibration_token_hashes"] == [
        d["tokens_sha256"] for d in windows["calibration"]
    ]
    for field in ("layers", "budgets"):
        assert (
            calibration[field + "_sha256"]
            == hashlib.sha256((folder / (field + ".csv")).read_bytes()).hexdigest()
        )

    counts = Counter()
    for row in _rows(folder / "document_nll.csv"):
        assert row["tokens_sha256"] == tokens[row["split"], row["file"]]
        assert row["source_kind"] in ("new", "reused")
        assert int(row["scored_tokens"]) == 1023
        assert float(row["ppl"]) == pytest.approx(
            math.exp(float(row["nll_sum"]) / 1023), rel=1e-12
        )
        counts[row["split"], row["plan"], row["source_kind"]] += 1
    for result in _rows(folder / "comparison.csv"):
        for kind in ("new", "reused"):
            assert int(result[kind]) == counts[result["split"], result["plan"], kind]
    if any(kind == "new" for _, _, kind in counts):
        parity = json.loads((folder / "parity.json").read_text())
        assert parity["source_nll_sum"] == parity["replay_nll_sum"]


@pytest.mark.parametrize("model", MODELS)
def test_dp_validation_selection(model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    folder = REPORT / model
    plans = json.loads((folder / "plans.json").read_text())
    # Check pooled NLL and PPL for both splits against the per-document records.
    means, _ = importlib.import_module("dp_sweep_summary")._scores(folder, plans)
    validation = {name: means["validation", name] for name in plans}
    search = importlib.import_module("dp_sweep_search").run_search(validation)
    assert json.loads((folder / "search.json").read_text()) == search
    for method, filename in (
        ("coarse_to_fine", "selected_plan.json"),
        ("exhaustive", "exhaustive_plan.json"),
    ):
        visited = search[method]["visited"]
        if method == "exhaustive":
            assert sorted(visited) == sorted(plans)
        best = min(visited, key=lambda name: (validation[name], name))
        assert search[method]["winner"] == best
        assert json.loads((folder / filename).read_text()) == plans[best]


@pytest.mark.parametrize("model", MODELS)
def test_dp_pooled_quality(model: str) -> None:
    """Check each DP mask on the same eight documents in each evaluation split."""
    folder = REPORT / model
    plans = json.loads((folder / "plans.json").read_text())
    windows = json.loads((folder / "windows.json").read_text())
    scores = _rows(folder / "document_nll.csv")
    comparison = _rows(folder / "comparison.csv")
    for split in ("validation", "test"):
        files = sorted(d["file"] for d in windows[split])
        assert len(files) == 8
        pooled = {r["plan"]: r for r in comparison if r["split"] == split}
        for name, plan in plans.items():
            docs = [r for r in scores if r["split"] == split and r["plan"] == name]
            assert sorted(r["file"] for r in docs) == files
            assert all(r["config_hash"] == plan["config_hash"] for r in docs)
            row = pooled[name]
            total = math.fsum(float(r["nll_sum"]) for r in docs)
            count = sum(int(r["scored_tokens"]) for r in docs)
            assert count == int(row["scored_tokens"]) == 8184
            assert float(row["nll_sum"]) == pytest.approx(total, rel=1e-12)
            assert float(row["mean_nll"]) == pytest.approx(total / count, rel=1e-12)
            assert float(row["ppl"]) == pytest.approx(
                math.exp(total / count), rel=1e-12
            )
