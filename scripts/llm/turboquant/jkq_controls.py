# SPDX-License-Identifier: BSD-3-Clause
"""Supplementary packed cost, FP32 invariance and no-shift ordering controls."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from adjacent_kv_inputs import checked
from allocation_offline_model import codec, tables
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_sweep_replay import replay
from jkq_codec import encode, k4, prefix_size, rotate
from jkq_inputs import ROOT, inputs, validate_runtime
from jkq_measure import restore
from jkq_packing import benchmark
from jkq_replay import attention
from jkq_solver import solve
from projection_scoring import authenticate, scoring_model
from tree_replay import stage_weights

TARGETS = ("qwen3_1_7b", "qwen3_4b")


def sweep_check(samples: dict, params: dict, m: int) -> dict:
    """Compare all coordinates on the captured validation request, including ties."""
    deltas, index_diff, shift_diff = [], [], []
    for i, k in samples.items():
        key = rotate(k)[:, :m]
        scale = k4(k)[2][:, :m]
        weights = params[i]["weights"]
        penalty = params[i]["kappa"] * weights[:, m:].sum(1)
        w = weights[:, :m]
        lut = tables(4, str(k.device))[0]
        results = []
        losses = []
        for algorithm in ("brute", "sweep"):
            idx, shift = solve(key, scale, w, penalty, lut, algorithm=algorithm)
            results.append((idx, shift))
            decoded = (scale[..., None] * lut[idx]).half().double()
            error = key.double() - decoded - shift.double()[:, None]
            losses.append(
                (error.square() * w.double()[..., None]).sum(1)
                + penalty.double()[:, None] * shift.double().square()
            )
        deltas.append((losses[0] - losses[1]).abs())
        index_diff.append((results[0][0] != results[1][0]).sum())
        shift_diff.append((results[0][1] != results[1][1]).sum())
    delta = torch.stack(deltas)
    if not torch.isfinite(delta).all() or delta.max() > 1e-12:
        raise ValueError("Sweep objective differs from exhaustive search")
    return dict(
        coordinates=delta.numel(),
        max_abs_cost=float(delta.max()),
        different_indices=int(torch.stack(index_diff).sum()),
        different_shifts=int(torch.stack(shift_diff).sum()),
    )


def invariance(q: torch.Tensor, k: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Qwen supplies the scaled, rotated Q. Use FP32 logits without grid or FP16 casts."""
    q = q.float()
    r = rotate(k).float()
    groups = q.shape[0] // r.shape[0]
    original = r.repeat_interleave(groups, 0)
    shifted = (r - s.float()[:, None]).repeat_interleave(groups, 0)
    indices = torch.arange(1024, device=q.device)
    maxima = []
    for end in range(128, 1025, 128):
        query = q[:, end - 128 : end]
        mask = indices[None, :end] > indices[end - 128 : end, None]
        a = (query @ original[:, :end].mT).masked_fill(mask, -torch.inf).softmax(-1)
        b = (query @ shifted[:, :end].mT).masked_fill(mask, -torch.inf).softmax(-1)
        maxima.append((a - b).abs().amax())
    return torch.stack(maxima).max()


class OrderControl:
    """Keep the exact original prefix and set s=0, recomputing only suffix codes."""

    def __init__(self, base: Any, name: str, params: dict) -> None:
        self.base = base
        self.layer = base.layer
        self.name = name
        self.params = params
        self.sample = None
        self.max_error = None
        self.collect = True

    def __call__(self, values: list, k8: set, v4: set | None = None) -> list:
        q = torch.cat(values[:-2], 0).squeeze(1).float()
        k = values[-2].squeeze(1).float()
        if self.collect:
            self.sample = k.clone()
            s = encode(k, self.name, self.params, diagnostics=False).shift
            self.max_error = invariance(q, k, s)
            return self.base(values, k8, v4)
        v = codec(
            values[-1].squeeze(1).float(), 4 if v4 and self.layer in v4 else 2, 542
        )
        m = prefix_size(self.name)
        old = codec(k, 4, 42)
        # The exact zero-control and this arithmetic-order control ask different questions.
        suffix = k4(rotate(k)[:, m:], rotated=True)[0]
        new = torch.cat((old[:, :m], suffix), 1)
        return attention(self.base, q, new, v, old[:, :128], m)


@torch.inference_mode()
def measure(mid: str, root: Path) -> None:
    folder = root / mid
    full = read(folder / "complete.json")
    for f, sha in full["hashes"].items():
        checked(folder / f, sha)
    sha = digest(folder / "identity.json")
    plan, ids, _ = inputs(mid)
    auth = authenticate(mid)
    validate_runtime(mid, auth)
    sel = read(folder / "selection.json")["winner"]
    cal, _ = restore(folder, "calibration", sha)
    params = {
        i: {
            field: torch.as_tensor(cal[f"{i}_{field}"], device="cuda")
            for field in ("kappa", "weights", "mean")
        }
        for i, (k, _) in enumerate(plan["bits"])
        if k == 4
    }
    n = len(plan["bits"])
    with scoring_model(mid, None, n) as model:
        stage_weights(model)
        taps = {}
        for part in model.parts:
            for i, base in part.macros.items():
                if i in params:
                    taps[i] = OrderControl(base, sel, params[i])
                    part.macros[i] = taps[i]
        if set(taps) != set(params) or torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("Incomplete Qwen grid or TF32 enabled")
        first = next(iter(ids["validation"]))
        ((_, result),) = replay(
            model, {"ctf": plan}, ids["validation"], [("ctf", first)]
        )
        valid, _ = restore(folder, "validation", sha)
        np.testing.assert_allclose(
            result["nll_sum"], valid["baseline"][0].sum(dtype=np.float64), rtol=1e-12
        )
        samples = {i: w.sample for i, w in taps.items()}
        maxima = {str(i): float(w.max_error) for i, w in taps.items()}
        if not np.isfinite(list(maxima.values())).all():
            raise ValueError("Nonfinite FP32 shift control")
        timings = benchmark(samples, params)
        print("Packed control", timings, "FP32 shift", max(maxima.values()), flush=True)
        sweep = {str(m): sweep_check(samples, params, m) for m in (2, 3)}
        print("Sweep verification", sweep, flush=True)
        for wrapper in taps.values():
            wrapper.collect = False
            wrapper.sample = None
        del samples
        test = ids["test"]
        scores = {
            f: s["nll_sum"]
            for (_, f), s in replay(
                model, {"ctf": plan}, test, [("ctf", f) for f in test]
            )
        }
    _freeze_json(
        folder / "controls.json",
        dict(
            model=mid,
            selected=sel,
            identity=sha,
            complete_sha256=digest(folder / "complete.json"),
            scripts={
                s: digest(Path(__file__).with_name(s + ".py"))
                for s in ("jkq_controls", "jkq_packing")
            },
            timings=timings,
            sweep=sweep,
            fp32_shift_max=maxima,
            sample=first,
            order_nll_sums=scores,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=TARGETS)
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    measure(args.model, args.root)
