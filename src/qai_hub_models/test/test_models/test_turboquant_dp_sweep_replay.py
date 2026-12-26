# SPDX-License-Identifier: BSD-3-Clause
"""Check that DP model replay only shares identical document and K/V prefixes."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


class Part:
    def __init__(self, layer: int, source: str, output: str) -> None:
        self.calls = 0
        self.macros = {layer: True} if layer >= 0 else {}
        self.layer = layer
        self.inputs = [source]
        self.outputs = [output]
        self.streamed_weights = set()
        self.constants = {}

    def __call__(self, state: dict, high: set, v4: set) -> dict:
        self.calls += 1
        x = state[self.inputs[0]].float().reshape(-1)
        if self.layer >= 0:
            x = x * 2 + int(self.layer in high) + int(self.layer in v4)
        if self.layer == 1:
            x = torch.stack((x, -x), dim=1)
        return {self.outputs[0]: x}


def test_distinct_prefixes_and_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    runner = importlib.import_module("dp_sweep_replay")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, 0))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    parts = [Part(-1, "input_ids", "emb"), Part(0, "emb", "x"), Part(1, "x", "out")]
    model = SimpleNamespace(
        device="cpu", parts=parts, stream_parts=False, rope=torch.zeros(2, 1024, 64)
    )
    plans = {}
    for name, pairs in {
        "a": [[4, 4], [4, 2]],
        "b": [[4, 4], [8, 4]],
        "c": [[8, 4], [4, 2]],
    }.items():
        plans[name] = dict(
            bits=pairs,
            k8_layers=[i for i, (k, _) in enumerate(pairs) if k == 8],
            v4_layers=[i for i, (_, v) in enumerate(pairs) if v == 4],
        )
    tokens = {"first": np.arange(1024) % 2, "second": np.ones(1024, dtype=np.int64)}
    keys = [(n, f) for n in plans for f in tokens]
    results = dict(runner.replay(model, plans, tokens, keys))
    assert [p.calls for p in parts] == [2, 4, 6]
    assert set(results) == set(keys)
    for (name, file), row in results.items():
        x = torch.tensor(tokens[file])
        values = {"input_ids": x}
        plan = plans[name]
        for part in parts:
            values = part(values, set(plan["k8_layers"]), set(plan["v4_layers"]))
        expected = torch.nn.functional.cross_entropy(
            values["out"][:-1], x[1:], reduction="none"
        )
        assert row["nll_sum"] == float(expected.double().sum())
        assert row["scored_tokens"] == 1023
