# SPDX-License-Identifier: BSD-3-Clause
"""Check the DC-KV plot inputs independently of model evaluation."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


def test_dc_kv_duplicate_exchange(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    plots = importlib.import_module("dc_kv_figures")
    rows = [
        dict(model="q", exchange=i, size=i.bit_count(), groups=str(i))
        for i in range(256)
        if i.bit_count() in (1, 2)
    ]
    assert len(plots._grid({"rows": rows}, "rows", "q")) == 36
    rows[-1] = rows[0]
    with pytest.raises(ValueError, match="28 group pairs"):
        plots._grid({"rows": rows}, "rows", "q")


def test_dc_kv_document_intervals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A reversed contrast must not be drawn against its original interval."""
    monkeypatch.syspath_prepend(str(TOOLS))
    plots = importlib.import_module("dc_kv_figures")
    docs = []
    intervals = []
    for mid in plots.MODELS:
        for split, (_, n) in plots.SPLITS.items():
            if split == "combined":
                continue
            item = dict(model=mid, split=split, delta_base=0.25, delta_other=-0.25)
            docs.extend([item] * n)
            intervals.append(
                dict(
                    **item,
                    delta_base_lo=0.1,
                    delta_base_hi=0.4,
                    delta_other_lo=-0.4,
                    delta_other_hi=-0.1,
                )
            )

    data = dict(interaction_documents=docs, interaction_effects=intervals)
    path = tmp_path / "deltas.png"
    plots._deltas(path, data)
    snapshot = path.read_bytes()
    assert snapshot.startswith(b"\x89PNG")
    docs[0] = dict(docs[0], delta_base=-0.25)
    with pytest.raises(ValueError, match="document mean"):
        plots._deltas(path, data)
    assert path.read_bytes() == snapshot
