# SPDX-License-Identifier: BSD-3-Clause
"""Check mask pairing and tree statistics without GPU or model weights."""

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
    return importlib.import_module("tree_report")


def _replay_fixture(report: ModuleType, mid: str, root: Path) -> None:
    """Use a previous two-objective sweep as a known paired result.

    The projection costs here stand in for the unary objective. Zero matrices
    ensure B, C and D have the same scores and winners, distinct from A.
    """
    src, dst = report.PRIOR / mid, root / mid
    dst.mkdir()
    prior = dict(A="attention", B="projection", C="projection", D="projection")
    for name in ("plans.json", "selection.json"):
        data = report.read(src / name)
        (dst / name).write_text(json.dumps({m: data[k] for m, k in prior.items()}))
    docs = [
        dict(row, method=m)
        for row in report.rows(src / "document_nll.csv")
        for m, key in prior.items()
        if row["method"] == key
    ]
    report._export(dst / "document_nll.csv", docs)
    errors = report.rows(src / "errors.csv")
    n = len(errors) // 3
    table = np.zeros((n, 3))
    for row in errors:
        j = list(report.TIERS).index((int(row["k"]), int(row["v"])))
        table[int(row["layer"]), j] = float(row["projection_error"])
    matrix = np.zeros((3, 3)).tolist()
    costs = dict(
        f0=4.0,
        unary=(table - table[:, 1, None]).tolist(),
        adjacent=[dict(i=i - 1, j=i, matrix=matrix) for i in range(1, n)],
        tree=[dict(i=0, j=i, matrix=matrix) for i in range(1, n)],
    )
    (dst / "costs.json").write_text(json.dumps(costs))


def test_tree_replay_tables(report: ModuleType, tmp_path: Path) -> None:
    for mid in report.MODELS:
        _replay_fixture(report, mid, tmp_path)
    report.publish(tmp_path, tmp_path)

    def read(name: str) -> list[dict]:
        return report.rows(tmp_path / (name + ".csv"))

    assert len(read("budgets")) == 4 * 57
    assert len(read("paired")) == (57 + 5) * 2 * 5
    assert len(read("document_delta")) == len(read("paired")) * 8
    assert len(read("search")) == 5 * 4
    assert len(read("spearman")) == 5 * 4 * 2 * 2
    prior = {r["model"]: r for r in report.rows(report.PRIOR / "summary.csv")}
    for row in read("summary"):
        old = prior[row["model"]]
        assert row["A_test_ppl"] == old["attention_ppl"]
        for method in "BCD":
            assert row[method + "_test_ppl"] == old["projection_ppl"]
            assert row[method + "_h"] == old["projection_h"]
        for key in ("ppl_reduction_pct", "delta_nll", "lower_95", "upper_95"):
            assert row["D_vs_A_" + key] == old[key]
    for row in read("paired"):
        if row["baseline"] in ("B", "C"):
            assert float(row["delta_nll"]) == 0
            assert int(row["equal_docs"]) == 8
            assert int(row["changed_layers"]) == 0
    union = read("union")
    assert len(union) == len(report.rows(report.PRIOR / "union.csv"))
    assert sum(x["origin"] == "ABCD" for x in union) == 5
    assert all(x["B_cost"] == x["C_cost"] == x["D_cost"] for x in union)
    old_spearman = {
        (r["model"], r["cohort"], r["split"]): r
        for r in report.rows(report.PRIOR / "spearman.csv")
    }
    for row in read("spearman"):
        metric = "attention" if row["method"] == "A" else "projection"
        group = metric if row["cohort"] == "own" else "union"
        expected = old_spearman[row["model"], group, row["split"]]
        assert row["candidates"] == expected["candidates"]
        assert float(row["rho"]) == pytest.approx(float(expected[metric + "_rho"]))


def test_selection_ignores_test_losses(report: ModuleType, tmp_path: Path) -> None:
    mid = report.MODELS[0]
    _replay_fixture(report, mid, tmp_path)
    src = tmp_path / mid
    grids = report.read(src / "plans.json")
    saved = report.read(src / "selection.json")
    scores = report._losses(
        mid, grids, report._windows(mid), report.rows(src / "document_nll.csv")
    )
    only_validation = {k: v for k, v in scores.items() if k[2] == "validation"}
    assert report._selection(mid, grids, only_validation, saved) == saved
    saved["D"][report.CTF]["count"] = -1
    with pytest.raises(ValueError, match="validation"):
        report._selection(mid, grids, scores, saved)
    docs = report.rows(src / "document_nll.csv")
    windows = report._windows(mid)
    with pytest.raises(ValueError, match="duplicate"):
        report._losses(mid, grids, windows, [*docs, docs[0]])
    docs[0]["tokens_sha256"] = "wrong split"
    with pytest.raises(ValueError, match="unmatched window"):
        report._losses(mid, grids, windows, docs)
    grids["D"]["h01"]["cache_bytes"] += 1
    with pytest.raises(ValueError, match="budget"):
        report._check_plans(grids, grids["A"])


def test_tree_interaction_direction_and_sign(report: ModuleType) -> None:
    matrix = [[1, 0, 2], [0, 0, 0], [-4, 0, -3]]
    chain = [dict(i=0, j=1, matrix=matrix), dict(i=1, j=2, matrix=matrix)]
    tree = [chain[0], dict(i=0, j=2, matrix=matrix)]
    bits = [(8, 4), (4, 2), (4, 2)]
    costs = dict(
        adjacent=report._edges(chain, 3),
        tree=report._edges(tree, 3),
        unary=np.array([[1, 0, -2]] * 3),
        attention=dict.fromkeys(enumerate(bits), 1),
    )
    assert report._scores(costs, bits) == dict(A=3, B=0, C=-3, D=-8)
    stats = {r["group"]: r for r in report._interaction_stats("fixture", costs)}
    assert stats["tree"]["cells"] == 8
    assert stats["tree_non_adjacent"]["negative"] == 2
    assert stats["tree_adjacent"]["mean_abs"] == 2.5
    assert stats["tree"]["mean"] == -1
    with pytest.raises(ValueError, match="spanning"):
        report._edges([*chain, tree[1]], 4)
    with pytest.raises(ValueError, match="matrix"):
        report._edges([tree[0], tree[0]], 3)
    matrix[2][1] = 1
    with pytest.raises(ValueError, match="matrix"):
        report._edges(chain, 3)


def test_tree_paired_change(report: ModuleType) -> None:
    docs = {str(i): dict(title=str(i), tokens_sha256=str(i)) for i in range(8)}
    values = {i: 1023 * (1 + int(i)) for i in docs}
    scores = {
        ("C", "h01", "test"): values,
        ("D", "h00", "test"): {i: v + int(i) - 4 for i, v in reversed(values.items())},
    }
    data = dict(paired=[], document_delta=[])
    left = dict(method="C", h=1, mask="LHLM")
    right = dict(method="D", h=0, mask="MMMM")
    item = report._pair(data, "fixture", "ctf", "test", docs, left, right, scores)
    assert item["layer_ids"] == "0 1 2"
    assert (item["better_docs"], item["equal_docs"], item["worse_docs"]) == (4, 1, 3)
    delta = (np.arange(8) - 4) / 1023
    sample = np.random.default_rng(42).choice(delta, size=(20_000, 8))
    np.testing.assert_allclose(
        [item["lower_95"], item["upper_95"]],
        np.percentile(sample.mean(axis=1), [2.5, 97.5]),
    )
    assert item["ppl_reduction_pct"] == pytest.approx(-100 * math.expm1(delta.mean()))
