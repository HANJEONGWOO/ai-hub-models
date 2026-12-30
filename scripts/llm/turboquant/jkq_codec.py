# SPDX-License-Identifier: BSD-3-Clause
"""Opt-in shifted K4 cache simulation. The decoder never sees the shift."""

from __future__ import annotations

from typing import NamedTuple

import torch
from allocation_offline_model import codec, rotation, rounded, tables
from jkq_solver import solve

PRIMARY = ("jkq2", "jkq4", "jkq8")
JOINT = (*PRIMARY, "uniform2", "uniform4", "uniform8", "joint_only")
METHODS = (
    "baseline",
    "oracle1",
    "oracle2",
    "oracle4",
    "oracle8",
    "mean",
    "first",
    "fixed",
    *JOINT,
    "pu8_2",
    "pu8_4",
)


class Encoded(NamedTuple):
    key: torch.Tensor
    shift: torch.Tensor
    prefix: int
    norm_delta: torch.Tensor
    index_change: torch.Tensor
    initial: torch.Tensor | None = None


def prefix_size(method: str) -> int:
    if method in ("baseline", "zero", "mean"):
        return 0
    if method == "first":
        return 1
    if method in ("fixed", "joint_only"):
        return 2
    if method not in METHODS:
        raise ValueError(f"Unknown JKQ method {method}")
    return int(method[-1])


def rotate(k: torch.Tensor) -> torch.Tensor:
    return rounded(rounded(k) @ rotation(42, str(k.device)).T)


def correction(x: torch.Tensor) -> torch.Tensor:
    return rounded(torch.sqrt(rounded(rounded(x * x).sum(-1, keepdim=True))))


def k4(x: torch.Tensor, *, rotated: bool = False) -> tuple:
    """Expose K4 indices/scales, retaining every original codec rounding boundary."""
    x = rounded(x)
    maximum = x.abs().amax(-1, keepdim=True)
    pre = torch.where(maximum > 256, 1 / 256, 1.0)
    post = torch.where(maximum > 256, 256.0, 1.0)
    maxpre = rounded(maximum * pre)
    scaled = rounded(rounded(x * pre) / torch.where(maxpre > 0, maxpre, 1.0))
    length = correction(scaled)
    unit = rounded(scaled / torch.where(length > 0, length, 1.0))
    norm = rounded(rounded(maxpre * length) * post)
    y = unit if rotated else rounded(unit @ rotation(42, str(x.device)).T)
    lut, enc, bounds = tables(4, str(x.device))
    idx = torch.bucketize(y.contiguous(), bounds, right=False)
    c = correction(enc[idx])
    scale = rounded(norm / torch.where(c > 0, c, 1.0))
    return rounded(lut[idx] * scale), idx, scale.squeeze(-1)


def joint_inputs(k: torch.Tensor, method: str, params: dict) -> tuple:
    m = prefix_size(method)
    # Keep the baseline GEMM and reduction shapes. A shortened GEMM can change
    # a boundary index and with it the original FP16 scale. Only the first m
    # independent rows enter the solver.
    key = rotate(k)
    initial, idx, scales = k4(k)
    weights = params["weights"]
    penalty = params["kappa"] * weights[:, m:].sum(1)
    w = weights[:, :m]
    if method.startswith("uniform"):
        w = torch.ones_like(w)
    return (
        (key[:, :m], scales[:, :m], w, penalty, tables(4, str(k.device))[0]),
        idx[:, :m],
        initial,
        key,
    )


def encode(
    k: torch.Tensor, method: str, params: dict, *, diagnostics: bool = True
) -> Encoded:
    """Return the post-prefix cache and number of queries to replay with unmodified K4.

    Every shift is local to this invocation and one per KV head. No per-token
    state or correction is supplied to QK or the decoder.
    """
    m = prefix_size(method)
    zeros = k.new_zeros(k.shape[0])
    shift = k.new_zeros((k.shape[0], k.shape[2]), dtype=torch.float16)
    norm_delta = index_change = zeros
    if method in ("baseline", "zero"):
        # Zero-shift control independently exposes and decodes the original indices.
        result = codec(k, 4, 42) if method == "baseline" else k4(k)[0]
        return Encoded(result, shift, 0, zeros, zeros)
    if method.startswith(("pu8_", "oracle")):
        prefix = (
            rotate(k)[:, :m]
            if method.startswith("oracle")
            else codec(k[:, :m], 8, 42, structured=True)
        )
        return Encoded(
            torch.cat((prefix, codec(k, 4, 42)[:, m:]), 1), shift, 0, zeros, zeros
        )
    if method == "mean":
        shift = params["mean"].half()
        result = k4(rounded(rotate(k) - shift.float()[:, None]), rotated=True)[0]
        return Encoded(result, shift, 0, zeros, zeros)
    args, old, original, rotated = joint_inputs(k, method, params)
    key, scales, w, penalty, lut = args
    if method in JOINT:
        idx, shift = solve(*args)
        if diagnostics:
            enc = tables(4, str(k.device))[1]
            initial = correction(enc[old])
            final = correction(enc[idx])
            norm_delta = ((final - initial).abs() / initial.clamp_min(1e-12)).mean(
                (1, 2)
            )
            index_change = (idx != old).float().mean((1, 2))
        if method == "joint_only":
            shift = torch.zeros_like(shift)
    else:
        idx = old
        residual = key - rounded(lut[old] * scales[..., None])
        if method == "first":
            shift = residual[:, 0].half()
        else:
            denom = w.sum(1) + penalty
            shift = (
                (residual * w[..., None]).sum(1) / denom.clamp_min(1e-30)[:, None]
            ).half()
    prefix = rounded(lut[idx] * scales[..., None])
    tail = rotated[:, m:]
    if method == "joint_only":
        suffix = original[:, m:]
    else:
        # Already in the common rotated frame. Re-normalize here without rotating twice.
        suffix = k4(rounded(tail - shift.float()[:, None]), rotated=True)[0]
        suffix = torch.where(
            shift.ne(0).any(-1)[:, None, None], suffix, original[:, m:]
        )
    return Encoded(
        torch.cat((prefix, suffix), 1),
        shift,
        m,
        norm_delta,
        index_change,
        original[:, :128],
    )
