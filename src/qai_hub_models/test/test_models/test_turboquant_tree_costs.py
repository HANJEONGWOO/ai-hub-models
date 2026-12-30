# SPDX-License-Identifier: BSD-3-Clause
"""Probe schedules, pooling, signs and raw checkpoint authentication."""

from __future__ import annotations

import importlib
import io
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


def test_calibration_design(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    api = importlib.import_module("tree_costs")
    n = 28
    vectors = {k: np.full((8, 1023), 3.0, dtype=np.float32) for k in api.singles(n)}
    vectors[api.mask(n, (0, "L"))][0, 0] += 1
    vectors[api.mask(n, (10, "H"))][0, 0] -= 2
    vectors[api.mask(n, (9, "L"))][1, 0] += 3
    f0, u, s, tree, chain, groups = api.design(n, vectors)
    assert f0 == 3 and u[10, 2] == pytest.approx(-2 / 8184)
    assert u[0, 0] == pytest.approx(1 / 8184)
    assert s[0, 10] == pytest.approx(2 / 8184) and s[0, 9] == 0
    assert tree[0] == (0, 10) and len(chain) == len(tree) == 27
    assert set(groups["shared"]) == set(chain) & set(tree)
    assert not set(groups["tree"]) & set(chain)
    assert len(api.pairs(n, tree)) == len(api.pairs(n, chain)) == 108
    assert len(vectors) == 57
    assert len(vectors) + len(api.pairs(n, tree)) == 165
    assert len(set(api.pairs(n, chain)) | set(api.pairs(n, tree))) == 4 * (
        54 - len(groups["shared"])
    )
    sample = {(0, 10)}
    joint = dict.fromkeys(api.pairs(n, list(sample)), 3)
    joint[api.mask(n, (0, "L"), (10, "H"))] = 2.5
    costs = api.matrices(u, f0, list(sample), joint)[0, 10]
    assert costs[0, 2] == pytest.approx(-0.5 + 1 / 8184)
    assert costs[2, 0] == 0
    assert not costs[1].any() and not costs[:, 1].any()
    with pytest.raises(ValueError, match="non-M"):
        api.mask(n, (1, "L"), (1, "H"))
    vectors["M" * n][0, 0] = np.nan
    with pytest.raises(ValueError, match="Incomplete"):
        api.design(n, vectors)


def test_batch_record(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    api = importlib.import_module("tree_archive")
    raw = tmp_path / "raw" / "first.npz"
    raw.parent.mkdir()
    buf = io.BytesIO()
    np.savez_compressed(
        buf, keys=np.array([["MM", "doc"]]), losses=np.ones((1, 1023)), identity="abc"
    )
    raw.write_bytes(buf.getvalue())
    record = dict(
        phase="single",
        identity="abc",
        file=raw.name,
        sha256=api.digest(raw),
        requests=1,
    )
    assert api.read_batches(tmp_path, [record], "abc")["single", "MM", "doc"][
        0
    ].shape == (1023,)
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        api.read_batches(tmp_path, [record], "xyz")
    with pytest.raises(ValueError, match="Duplicate"):
        api.read_batches(tmp_path, [record, record], "abc")
    raw.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        api.read_batches(tmp_path, [record], "abc")
