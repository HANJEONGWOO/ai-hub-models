# SPDX-License-Identifier: BSD-3-Clause
"""Fit V LUTs from FP16-KV calibration trajectories, with every encoder frozen."""

from __future__ import annotations

import argparse
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from adjacent_kv_inputs import checked
from allocation_offline_model import codec, rotation, rounded, tables
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from local_kv_attention_scores import ReferenceAttention
from value_centroid_codec import encode
from value_centroid_inputs import REPORT, RUN, STATES, TOOLS, inputs
from value_centroid_solver import solve


def label(pair: tuple[int, int]) -> str:
    return f"K{pair[0]}/V{pair[1]}"


class FrozenAttention(ReferenceAttention):
    def __init__(self, layer: int, grids: torch.Tensor) -> None:
        self.layer = layer
        self.device = str(grids.device)
        self.grids = [(scale, offset) for scale, offset in grids]


def trajectories(
    root: Path, cache: Path, split: str
) -> Iterator[
    tuple[dict, FrozenAttention, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
]:
    plan, windows = inputs()
    meta = read(root / "capture.json")
    if meta["windows"] != windows or meta["config_hash"] != plan["config_hash"]:
        raise ValueError("Stale reference trajectory")
    checked(REPORT / "protocol.json", meta["protocol_sha256"])
    checked(TOOLS / "value_centroid_inputs.py", meta["capture_sha256"])
    checked(cache / "grids.npy", meta["cache_sha256"]["grids.npy"])
    grids = torch.from_numpy(np.load(cache / "grids.npy")).cuda()
    if grids.shape != (28, 3, 2, 16, 1, 1):
        raise ValueError("Unexpected W4A16 probability grids")
    for doc in windows[split]:
        path = cache / Path(doc["file"]).with_suffix(".npy")
        checked(path, meta["cache_sha256"][path.name])
        frame = np.load(path, mmap_mode="c")
        if frame.shape != (28, 48, 1024, 128):
            raise ValueError("Unexpected reference trajectory dimensions")
        for layer, array in enumerate(frame):
            q, k, v, ref = torch.from_numpy(array).cuda().split((16, 8, 8, 16))
            # Capture concatenated Q/K/V along the head axis. Restore the
            # exported [head, dim, token] storage before transposing K, just
            # like FourStateAttention. CUDA norm reductions depend on stride.
            k = k.transpose(1, 2).contiguous().transpose(1, 2)
            # The graph already scales Q. Its layer inputs are pre-rotation.
            yield (
                doc,
                FrozenAttention(layer, grids[layer]),
                rounded(q @ rotation(42, "cuda").T),
                k,
                v,
                ref,
            )


def weights(macro: FrozenAttention, q: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """Recover the 16 aligned weight matrices, excluding the left KV padding."""
    key = key.repeat_interleave(2, 0)
    prob = q.new_zeros((16, 1024, 1024))
    for end in range(128, 1025, 128):
        block = macro.probabilities(q, key, end - 128, end)
        prob[:, end - 128 : end, :end] = block[:, :, 1024 - end :]
    return prob


def moments(
    prob: torch.Tensor,
    index: torch.Tensor,
    scale: torch.Tensor,
    ref: torch.Tensor,
    inverse: torch.Tensor,
    n: int,
) -> torch.Tensor:
    """Per KV head, return [X,y]^T [X,y] with n positive V magnitudes.

    A column is the decoded AV obtained with one symmetric magnitude set
    to 1 and all others zero. Keep the actual rounded rotation matrix.
    Only the linear fit omits product, partial-sum and final AV rounding.
    """
    heads, length, dim = index.shape
    positive = index >= n
    columns = torch.where(positive, index - n, n - 1 - index)
    basis = prob.new_zeros((heads, length, dim, n), dtype=torch.float64)
    signs = torch.where(positive, scale, -scale)
    basis.scatter_(-1, columns.unsqueeze(-1), signs.double().unsqueeze(-1))
    target = ref.reshape(heads, -1, 1).double()
    # Consecutive query heads share one KV head and therefore one basis.
    mix = prob.reshape(heads, -1, length).double() @ basis.flatten(2)
    design = mix.reshape(-1, dim, n).transpose(1, 2) @ inverse.double()
    x = design.transpose(1, 2).reshape(heads, -1, n)
    both = torch.cat((x, target), dim=2)
    return both.transpose(1, 2) @ both


def fitted_luts(stats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    def one(a: np.ndarray) -> np.ndarray:
        gram = a[:-1, :-1]
        return solve((gram + gram.T) * 0.5, a[:-1, -1])

    return one(stats.sum(axis=0)), np.stack([one(h) for h in stats])


def elapsed(start: float) -> float:
    torch.cuda.synchronize()
    return time.monotonic() - start


@torch.inference_mode()
def fit(root: Path, cache: Path) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    plan, windows = inputs()
    torch.cuda.synchronize()
    start = time.monotonic()
    stats = {}
    for doc, macro, q, k, v, ref in trajectories(root, cache, "calibration"):
        inverse = rotation(542, macro.device)
        enc = {b: encode(v, b) for b in (2, 4)}
        for kb in (4, 8):
            prob = weights(macro, q, codec(k, kb, 42, structured=kb == 8))
            for pair in STATES:
                if pair[0] != kb:
                    continue
                vb = pair[1]
                a = moments(prob, *enc[vb], ref, inverse, 1 << (vb - 1))
                key = macro.layer, pair
                if key not in stats:
                    stats[key] = a
                else:
                    stats[key] += a
        if macro.layer == 27:
            print(doc["file"], round(elapsed(start), 2), flush=True)
    stats_cpu = {k: a.cpu().numpy() for k, a in stats.items()}
    seconds = {"moments_s": elapsed(start)}
    if len(stats) != 84:
        raise ValueError("Missing layer or precision statistics")
    data = {
        label(pair): {
            "baseline": tables(pair[1], "cpu")[0].tolist(),
            "layer": [],
            "head": [],
        }
        for pair in STATES
    }
    begin = time.monotonic()
    for layer in range(28):
        for pair in STATES:
            layer_lut, head_lut = fitted_luts(stats_cpu[layer, pair])
            data[label(pair)]["layer"].append(layer_lut.tolist())
            data[label(pair)]["head"].append(head_lut.tolist())
    seconds["solve_s"] = time.monotonic() - begin
    record = {
        "dtype": "float16",
        "layout": "state -> baseline [levels], layer [28, levels], head [28, 8, levels]",
        "config_hash": plan["config_hash"],
        "calibration_tokens": [d["tokens_sha256"] for d in windows["calibration"]],
        "tables": data,
    }
    sha = _freeze_json(root / "centroids.json", record)
    np.savez(
        root / "moments.npz",
        **{
            f"k{k}v{v}": np.stack([stats_cpu[i, (k, v)] for i in range(28)])
            for k, v in STATES
        },
    )
    seconds["fit_s"] = elapsed(start)
    info = dict(
        centroids_sha256=sha,
        moments_sha256=digest(root / "moments.npz"),
        capture_sha256=digest(root / "capture.json"),
        timing=seconds,
        scripts={
            f.name: digest(f)
            for f in (
                Path(__file__),
                TOOLS / "value_centroid_codec.py",
                TOOLS / "value_centroid_solver.py",
            )
        },
    )
    _freeze_json(root / "fit.json", info)
    print(sha, seconds, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=RUN)
    args = parser.parse_args()
    fit(args.root, args.cache)
