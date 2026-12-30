# SPDX-License-Identifier: BSD-3-Clause
"""Small independent controls for the last-block history intervention."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch


@pytest.fixture
def rq(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[4] / "scripts/llm/turboquant")
    )
    return importlib.import_module("rqcal_replay")


def test_full_forward_kl(rq: ModuleType) -> None:
    teacher = torch.tensor([[8.0, -999.0, 0.0, 2.0], [-1.0, 3.0, 2.0, 0.0]])
    student = torch.tensor([[-9.0, -500.0, 1.0, 6.0], [3.0, -3.0, 1.0, 0.0]])
    target = torch.tensor([0, 3])
    ref = teacher.log_softmax(-1)
    kl, nll = rq.predictions(student, (ref, ref.exp()), target)
    expected = torch.distributions.kl_divergence(
        torch.distributions.Categorical(logits=teacher.double()),
        torch.distributions.Categorical(logits=student.double()),
    )
    torch.testing.assert_close(kl.double(), expected, rtol=1e-6, atol=2e-6)
    torch.testing.assert_close(
        nll,
        torch.nn.functional.cross_entropy(student, target, reduction="none"),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("path", ["d0f", "d1f", "d0q", "d1q"])
def test_history_vs_single_query(rq: ModuleType, path: str) -> None:
    """Literal KV replacement at one time per forward, using a different AV path."""
    from types import SimpleNamespace

    generator = torch.Generator().manual_seed(934)

    def tensor() -> torch.Tensor:
        return torch.randn((8, 1024, 128), generator=generator).half().float()

    def frame() -> SimpleNamespace:
        return SimpleNamespace(
            key_fp=tensor(),
            value_fp=tensor(),
            key=tensor(),
            values={-4: tensor(), 0: tensor()},
        )

    old, own = frame(), frame()
    q = tensor().repeat_interleave(2, 0) * 0.05
    base = SimpleNamespace(affine=lambda x, i: x, device="cpu")
    k, v = rq.history(path, old, own, -4)
    y = torch.cat(rq.cross(base, q, k, v, own.key, own.values[-4]), 0).squeeze(1)
    src = old if path in {"d0f", "d0q"} else own
    for t in (0, 127, 128, 255, 256, 1022):
        hk, hv = (
            x.clone()
            for x in (
                (src.key, src.values[-4])
                if path.endswith("q")
                else (src.key_fp, src.value_fp)
            )
        )
        hk[:, t] = own.key[:, t]
        hv[:, t] = own.values[-4][:, t]
        direct = torch.cat(rq.attention(base, q, hk, hv, None, 0), 0).squeeze(1)
        # The CPU BLAS reduction of a full dot product can cross one FP16
        # rounding boundary when the last term is accumulated separately.
        torch.testing.assert_close(y[:, t], direct[:, t], atol=1e-6, rtol=0)


def test_order_and_attention(rq: ModuleType) -> None:
    mk = importlib.import_module("rqcal_measure")
    x = np.arange(25 * 4 * 2).reshape(1, 5, 5, 4, 2)
    local = np.array([[[2, 1, 2, 3, 4, 5], [4, 1, 3, 5, 7, 9]]])
    rows = mk.rows("q", "test", ["a"], {"means": x}, local)
    assert len(rows) == 25
    entry = rows[15]
    assert (entry["alpha"], entry["beta"]) == (2, -4)
    assert entry["attention"] == (4 / 2 + 1 / 4) / 2
    assert entry["nll"] == 127 and [entry[k] for k in rq.PATHS] == [120, 122, 124, 126]
