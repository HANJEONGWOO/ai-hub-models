# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only checks for projected DP scoring, cache identities and split isolation."""

from __future__ import annotations

import copy
import importlib
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.fixture
def scoring(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("projection_scoring")


def test_grid_and_deduplication(scoring: ModuleType) -> None:
    plan = importlib.import_module("dp_placement_common").plan
    n = 28
    reference = {
        f"h{h:02d}": plan(
            "ctf", [[8, 4]] * h + [[4, 4]] * (n - 3 * h) + [[4, 2]] * (2 * h)
        )
        for h in range(10)
    }
    alt = copy.deepcopy(reference)
    grids = {"attention": reference, "projection": alt}
    assert len(scoring.check_grid(grids, reference)) == 10
    alt["h04"] = plan("ctf", list(reversed(alt["h04"]["bits"])))
    assert len(scoring.check_grid(grids, reference)) == 11
    alt["h04"]["config_hash"] = "wrong"
    with pytest.raises(ValueError, match="mask or budget"):
        scoring.check_grid(grids, reference)
    alt["h04"] = alt["h05"]
    with pytest.raises(ValueError, match="mask or budget"):
        scoring.check_grid(grids, reference)
    del alt["h04"]
    with pytest.raises(ValueError, match="Incomplete"):
        scoring.check_grid(grids, reference)


def test_plan_scores_and_resume(
    scoring: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Score only the different mask, interrupt after two test rows, then resume."""
    module = importlib.import_module("projection_score_inputs")
    mid = "qwen3_1_7b"
    dest = tmp_path / mid
    old = module.DP / mid
    ref = {
        k: module.plan("ctf", v["bits"])
        for k, v in scoring.read(old / "plans.json").items()
    }
    grids = {"attention": ref, "projection": ref.copy()}
    alternative = module.plan("ctf", list(reversed(ref["h03"]["bits"])))
    grids["projection"]["h03"] = alternative
    scoring._freeze_json(dest / "plans.json", grids)
    windows = scoring.read(old / "windows.json")
    ids = {split: {d["file"]: None for d in windows[split]} for split in scoring.SPLITS}
    cache = {}
    for row in module._rows(old / "document_nll.csv"):
        if row["plan"] in ref:
            module.remember(
                cache, (row["split"], row["config_hash"], row["file"]), row, "archived"
            )
    monkeypatch.setattr(
        scoring, "historical", lambda m: (ref, windows, ids, cache.copy(), {})
    )
    monkeypatch.setattr(scoring, "authenticate", lambda m: {})
    for func in (
        "empty_cache",
        "synchronize",
        "reset_peak_memory_stats",
        "max_memory_allocated",
        "max_memory_reserved",
    ):
        monkeypatch.setattr(scoring.torch.cuda, func, lambda: 0)
    macros = {
        i: SimpleNamespace(inputs=[f"tq_attn_{i}_head0_q0_rotated"]) for i in range(28)
    }
    model = SimpleNamespace(
        parts=[SimpleNamespace(macros=macros)], device="cuda", stream_parts=False
    )
    counts = {"validation": 0, "test": 0, "witness": 0}

    def replay(model: object, unique: dict, inputs: dict, keys: list) -> object:
        for sha, f in keys:
            if sha == ref["h00"]["config_hash"]:
                counts["witness"] += 1
                value = cache["validation", sha, f]["nll_sum"]
            else:
                assert sha == alternative["config_hash"]
                split = "validation" if inputs is ids["validation"] else "test"
                counts[split] += 1
                if split == "test":
                    assert (dest / "selection.json").exists()
                    if counts[split] == 3:
                        raise RuntimeError("interrupted")
                value = 2700.0 if split == "validation" else 3500.0
            yield (
                (sha, f),
                dict(nll_sum=value, mean_nll=value / 1023, scored_tokens=1023),
            )

    monkeypatch.setattr(scoring, "replay", replay)
    with pytest.raises(RuntimeError, match="interrupted"):
        scoring.evaluate(mid, tmp_path, model, batch_docs=4)
    frozen = scoring.digest(dest / "selection.json")
    scoring.evaluate(mid, tmp_path, model, batch_docs=2)
    assert frozen == scoring.digest(dest / "selection.json")
    assert counts == {"validation": 8, "test": 9, "witness": 2}
    assert len(module._rows(dest / "document_nll.csv")) == 320
    for split, fresh, resumed in (("validation", 0, 8), ("test", 6, 2)):
        metrics = scoring.read(dest / "scoring.json")[split]
        assert (metrics["reused"], metrics["fresh"], metrics["resumed"]) == (
            80,
            fresh,
            resumed,
        )
    scoring.evaluate(mid, tmp_path, model)
    assert counts["witness"] == 2
    (dest / "document_nll.csv").write_text("changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        scoring.evaluate(mid, tmp_path, model)


def test_ctf_llama_32_layers(scoring: ModuleType) -> None:
    """Existing CTF logic also handles the 11 feasible counts of a 32-layer model."""
    grid = {f"h{i:02d}": {"config_hash": str(i)} for i in range(11)}
    docs = {f"doc{i}": None for i in range(8)}
    cache = {
        ("validation", str(i), f): {"nll_sum": 1023 * (3 + abs(i - 7))}
        for i in range(11)
        for f in docs
    }
    result = scoring.choose(dict.fromkeys(scoring.METHODS, grid), cache, docs)
    for d in result.values():
        assert d["coarse_to_fine"]["winner"] == d["exhaustive"]["winner"] == "h07"
        assert d["coarse_to_fine"]["rounds"][0] == ["h00", "h05", "h10"]
        assert d["exhaustive"]["count"] == 11


def test_restore_calibration_macros(scoring: ModuleType) -> None:
    """An interrupted Llama evaluation must leave the reusable reference graph intact."""
    attention = importlib.import_module("llama_kv_attention").LlamaAttention
    selected = importlib.import_module("llama_radius_model").SelectedAttention
    # No weights or CUDA tensors are needed to inspect macro lifetimes.
    bases = {i: object.__new__(attention) for i in range(28)}
    for i, base in bases.items():
        base.layer = i
    part = SimpleNamespace(macros=bases.copy())
    model = SimpleNamespace(parts=[part], device="cuda", stream_parts=False)

    def interrupt() -> None:
        with scoring.scoring_model("llama_v3_2_3b_instruct", model, 28):
            assert all(
                isinstance(m, selected) and m.base is bases[i]
                for i, m in part.macros.items()
            )
            assert [i for i, m in part.macros.items() if m.check] == [0, 14, 27]
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        interrupt()
    assert part.macros == bases
