# SPDX-License-Identifier: BSD-3-Clause
"""Batched joint K4 prefix optimization in the rotated key coordinates."""

from __future__ import annotations

import torch
import torch.nn.functional as F

_MAX_SHIFT = torch.finfo(torch.float16).max


def _nearest_shift(center: torch.Tensor) -> torch.Tensor:
    """Round the quadratic minimum directly to a finite FP16 shift."""
    nearest = center.clamp(-_MAX_SHIFT, _MAX_SHIFT).half()
    # Some torch conversions pass through FP32. At a midpoint, that can
    # round away from the true optimum. Check the neighbor towards center.
    target = torch.where(center > nearest, _MAX_SHIFT, -_MAX_SHIFT).half()
    neighbor = torch.nextafter(nearest, target)
    return torch.where(
        (center - neighbor).abs() < (center - nearest).abs(), neighbor, nearest
    )


def _sweep(
    residuals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the active residuals and FP16 shift bounds for each interval."""
    _, m, _, codes = residuals.shape
    # At +infinity each token uses code 0. As s decreases through the
    # midpoint of adjacent residuals k - decode(i), its code increases by 1.
    midpoints = (residuals[..., 1:] + residuals[..., :-1]) * 0.5
    edges, order = (
        midpoints.transpose(1, 2).flatten(2).sort(descending=True, stable=True)
    )
    token = torch.arange(m, device=residuals.device)[None, :, None, None]
    changes = token == (order[:, None] // (codes - 1))
    indices = F.pad(changes.cumsum(-1), (1, 0))

    # Round each bound *into* its interval. Coincident edges or narrow
    # intervals can leave no representable shift (lower > upper).
    boundary = edges.half()
    up = torch.nextafter(boundary, torch.full_like(boundary, torch.inf))
    down = torch.nextafter(boundary, torch.full_like(boundary, -torch.inf))
    lower = F.pad(
        torch.where(boundary < edges, up, boundary), (0, 1), value=-_MAX_SHIFT
    )
    upper = F.pad(
        torch.where(boundary > edges, down, boundary), (1, 0), value=_MAX_SHIFT
    )
    return residuals.gather(-1, indices), lower, upper


def _brute(residuals: torch.Tensor) -> torch.Tensor:
    """Enumerate all 16**m K4 index tuples in lexicographic order."""
    heads, m, dim, _ = residuals.shape
    packed = torch.arange(16**m, device=residuals.device)
    offset = torch.arange(m - 1, -1, -1, device=residuals.device) * 4
    indices = (packed >> offset[:, None]) & 15
    return residuals.gather(-1, indices[None, :, None].expand(heads, m, dim, -1))


def solve(
    keys: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    penalty: torch.Tensor,
    codebook: torch.Tensor,
    *,
    algorithm: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Minimize weighted squared residuals plus a per-head shift penalty.

    Rotated keys are [heads, m, dim]. Frozen effective scales and weights are
    [heads, m], penalty is [heads], and codebook is the ascending 16-entry
    decoder LUT. Inputs are finite and on one device. Scales, weights and
    penalties are nonnegative. Return long K4 indices in keys' layout and
    one FP16 shift [heads, dim]. No statistics from later keys are needed.

    Auto enumerates all 256 pairs for m=2. The sweep minimizes one quadratic
    in each of 15*m+1 intervals. Both are available for m=2,3 verification.
    """
    if keys.ndim != 3 or keys.shape[1] not in (2, 3, 4, 8):
        raise ValueError("Expected keys [heads, m, dim] with m=2,3,4,8")
    if scales.shape != keys.shape[:2] or weights.shape != keys.shape[:2]:
        raise ValueError("Expected scales and weights [heads, m]")
    if penalty.shape != keys.shape[:1] or codebook.shape != (16,):
        raise ValueError("Expected penalty [heads] and K4 codebook [16]")
    m = keys.shape[1]
    if algorithm == "auto":
        algorithm = "brute" if m == 2 else "sweep"
    if algorithm not in ("brute", "sweep") or (algorithm == "brute" and m > 3):
        raise ValueError("Use sweep for m=2,3,4,8 or brute for m=2,3")

    # Match the actual FP16 decoder before forming FP64 residuals. Keep
    # candidates on the last axis, independently for every head and channel.
    decoded = (scales.float()[..., None] * codebook.float()).half()
    residuals = keys.double()[..., None] - decoded[:, :, None]
    if algorithm == "brute":
        candidates = _brute(residuals)
    else:
        candidates, lower, upper = _sweep(residuals)

    w = weights.double()[..., None, None]
    lam = penalty.double()[:, None, None]
    total = w.sum(1) + lam
    center = (w * candidates).sum(1) / torch.where(total > 0, total, 1.0)
    shifts = _nearest_shift(center)
    if algorithm == "sweep":
        shifts = shifts.clamp(min=lower, max=upper)
    # Score the stored shift directly. Subtracting quadratic moments loses
    # precision when nearly all the error is a common translation.
    costs = (w * (candidates - shifts[:, None]).square()).sum(1)
    costs += lam * shifts.double().square()
    if algorithm == "sweep":
        costs.masked_fill_(lower > upper, torch.inf)
    best = shifts.gather(-1, costs.argmin(-1, keepdim=True))
    best = torch.where(total > 0, best, 0.0).squeeze(-1)
    # Canonicalize ties, collapsed FP16 codes and zero-weight tokens by
    # choosing the first nearest reconstruction at the winning shift.
    indices = (residuals - best[:, None, :, None]).abs().argmin(-1)
    return indices, best
