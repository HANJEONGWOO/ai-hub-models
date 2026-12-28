# SPDX-License-Identifier: BSD-3-Clause
"""Check static PU-K8/V2 controls and joint Llama DP quotas independently."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.mark.parametrize("n", [28, 32, 36])
def test_static_controls(monkeypatch: pytest.MonkeyPatch, n: int) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    common = importlib.import_module("dp_placement_common")
    masks = common.controls(n)
    assert set(masks) == {"odd", "boundary"}
    for name, bits in masks.items():
        result = common.plan(name, bits)
        k8 = (
            list(range(1, n, 2))
            if name == "odd"
            else [*range(n // 4), *range(3 * n // 4, n)]
        )
        assert result["k8_layers"] == k8
        assert result["v4_layers"] == []
        assert result["bits"].count([8, 2]) == result["bits"].count([4, 2]) == n // 2
        assert result["cache_bytes"] == n * 1024 * 8 * 132
        assert (result["k_mean"], result["v_mean"]) == (6, 2)
        with pytest.raises(ValueError, match="DP precision"):
            common.plan("ctf", bits)
        with pytest.raises(ValueError, match="Odd/Boundary"):
            common.plan(
                name, [[8, 4]] * (n // 4) + [[4, 4]] * (n // 4) + [[4, 2]] * (n // 2)
            )


@pytest.mark.parametrize(
    ("model", "n"), [("llama_v3_2_3b_instruct", 28), ("llama_v3_1_8b_instruct", 32)]
)
def test_llama_dp_matches_assignment(
    monkeypatch: pytest.MonkeyPatch, model: str, n: int
) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    llama = importlib.import_module("dp_placement_llama")
    data = json.loads((llama.PRIOR / model / "relative_scores.json").read_text())
    old = json.loads((llama.REPORT / model / "plans.json").read_text())["plans"]
    costs = np.asarray(data["relative_errors"])
    grid = llama.dp_grid(costs.tolist())
    assert len(grid) == n // 3 + 1
    assert grid[f"h{n // 4:02d}"]["bits"] == old["fixed"]["bits"]
    for name, p in grid.items():
        h = int(name[1:])
        slots = [[8, 4]] * h + [[4, 4]] * (n - 3 * h) + [[4, 2]] * (2 * h)
        assert sorted(slots) == sorted(p["bits"])
        slot_costs = costs[:, [data["states"].index(pair) for pair in slots]]
        rows, cols = linear_sum_assignment(slot_costs)
        actual = sum(
            costs[i, data["states"].index(pair)] for i, pair in enumerate(p["bits"])
        )
        assert actual == pytest.approx(slot_costs[rows, cols].sum(), abs=1e-12)
    if n == 32:
        # Identical H counts alone cannot justify reusing a radius-neighbor NLL.
        assert grid["h10"]["config_hash"] != old["plus2"]["config_hash"]
