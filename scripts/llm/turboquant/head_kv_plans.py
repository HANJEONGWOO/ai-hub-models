# SPDX-License-Identifier: BSD-3-Clause
"""Assign fixed K5/V3 quotas to KV heads using calibrated attention errors."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from model_identity import QWEN_SHAPES
from scipy.optimize import linear_sum_assignment

from qai_hub_models.models.templates.llm.turboquant.config import (
    mixed_kv_allocation_plan,
)
from qai_hub_models.models.templates.llm.turboquant.packing import packed_nbytes

# Axis 2 of sse is always ordered L/M/H.
PAIRS = ((4, 2), (4, 4), (8, 4))
TIERS = ("low", "medium", "high")
CONTEXT = 1024
EPSILON = 1e-12


def _assign(cost: np.ndarray) -> np.ndarray:
    """Assign heads to L/M/H slots, independently checking the optimum by DP."""
    flat = cost.reshape(-1, 3)
    n = len(flat)
    if not n or n % 4 or not np.isfinite(flat).all():
        raise ValueError("Expected finite costs and K5/V3 head quotas")
    q = n // 4
    slots = np.repeat([0, 1, 2], [2 * q, q, q])
    _, columns = linear_sum_assignment(flat[:, slots])
    tiers = slots[columns]

    # After each head, dp[m,h] is the least cost using m Medium and h High.
    dp = np.full((q + 1, q + 1), np.inf)
    dp[0, 0] = 0
    for low, medium, high in flat:
        next_dp = dp + low
        next_dp[1:, :] = np.minimum(next_dp[1:, :], dp[:-1, :] + medium)
        next_dp[:, 1:] = np.minimum(next_dp[:, 1:], dp[:, :-1] + high)
        dp = next_dp
    if not math.isclose(math.fsum(flat[np.arange(n), tiers]), dp[q, q], rel_tol=1e-12):
        raise ValueError("Assignment cost disagrees with quota DP")
    return tiers.reshape(cost.shape[:-1])


def build_plans(
    model_id: str, energy: np.ndarray, sse: np.ndarray, baseline: dict
) -> dict[str, dict]:
    """Expand historical controls and optimize two objectives on the same heads.

    Inputs pool all calibration documents and all queries sharing one KV head.
    The weighted objective divides each head's SSE by its layer energy so the
    sum within a layer exactly reproduces the original relative error metric.
    """
    n, _, _, kv, dim = QWEN_SHAPES[model_id]
    energy = np.asarray(energy, dtype=np.float64)
    sse = np.asarray(sse, dtype=np.float64)
    if (
        energy.shape != (n, kv)
        or sse.shape != (n, kv, 3)
        or not np.isfinite(energy).all()
        or not np.isfinite(sse).all()
        or (energy < 0).any()
        or (sse < 0).any()
        or (energy.sum(axis=1) <= 0).any()
    ):
        raise ValueError(f"Invalid per-head calibration inputs for {model_id}")
    head_cost = sse / (energy[..., None] + EPSILON)
    layer_cost = sse / (energy.sum(axis=1)[:, None, None] + EPSILON)
    masks = {}
    for name, previous in (("early", "early"), ("fixed", "dp")):
        prior = baseline[previous]
        bits = prior["bits"]
        if (
            prior["model_id"] != model_id
            or len(bits) != n
            or mixed_kv_allocation_plan(bits)["config_hash"] != prior["config_hash"]
        ):
            raise ValueError(f"Invalid historical plan {model_id}/{previous}")
        layer_ids = [PAIRS.index(tuple(pair)) for pair in bits]
        masks[name] = np.repeat(np.asarray(layer_ids)[:, None], kv, axis=1)
    masks["head"] = _assign(head_cost)
    masks["head_weighted"] = _assign(layer_cost)

    # Derive codec and codebook identities without including a layer mask in the
    # head hash. Equal runtime assignments have equal hashes across objectives.
    codec = mixed_kv_allocation_plan(baseline["early"]["bits"])["config"]
    codec["layer_plan"].pop("bits")
    plans = {}
    q = n * kv // 4
    for name, mask in masks.items():
        counts = np.bincount(mask.ravel(), minlength=3).tolist()
        if counts != [2 * q, q, q]:
            raise ValueError(f"Incorrect K5/V3 quotas in {model_id}/{name}")
        bits = np.asarray(PAIRS)[mask]
        # Format-exact packed capacity for unpadded independent head vectors,
        # including a separate FP16 effective scale for every K and V vector.
        payload = CONTEXT * sum(packed_nbytes(dim, int(b)) for b in bits.ravel())
        norms = CONTEXT * bits.size * np.dtype(np.float16).itemsize
        storage = dict(
            packed_payload_bytes=payload,
            norm_bytes=norms,
            allocated_cache_bytes=payload + norms,
        )
        if any(
            baseline[ref][k] != b for k, b in storage.items() for ref in ("early", "dp")
        ):
            raise ValueError(f"Unexpected CL1024 storage for {model_id}/{name}")
        pairs = bits.tolist()
        config = dict(
            model_id=model_id,
            context=CONTEXT,
            codec=codec,
            kv_head_bits=pairs,
            head_order="layer_then_kv_head",
        )
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
        selected = (np.arange(n)[:, None], np.arange(kv)[None, :], mask)
        plan = {
            "model_id": model_id,
            "plan_id": name,
            "config_hash": hashlib.sha256(canonical.encode()).hexdigest(),
            "bits": pairs,
            "tiers": np.asarray(TIERS)[mask].tolist(),
            "key_average_bits": float(bits[:, :, 0].mean()),
            "value_average_bits": float(bits[:, :, 1].mean()),
            **{f"{t}_heads": counts[i] for i, t in enumerate(TIERS)},
            **storage,
            "local_error_pct": 100 * math.fsum(layer_cost[selected].flat) / n,
            "mean_head_error_pct": 100 * math.fsum(head_cost[selected].flat) / (n * kv),
        }
        if name in ("early", "fixed"):
            previous = "dp" if name == "fixed" else "early"
            plan["baseline_config_hash"] = baseline[previous]["config_hash"]
        plans[name] = plan
    return plans


def head_rows(energy: np.ndarray, sse: np.ndarray, plans: dict) -> list[dict]:
    """One row per KV head. Gains are percentage-point reductions."""
    rows = []
    for layer, head in np.ndindex(energy.shape):
        e = float(energy[layer, head])
        low, medium, high = (
            100 * np.asarray(sse[layer, head], dtype=np.float64) / (e + EPSILON)
        )
        rows.append(
            dict(
                layer=layer,
                head=head,
                reference_energy=e,
                low_pct=float(low),
                medium_pct=float(medium),
                high_pct=float(high),
                low_to_medium_pp=float(low - medium),
                medium_to_high_pp=float(medium - high),
                **{
                    ("head_plan" if name == "head" else name): p["tiers"][layer][head]
                    for name, p in plans.items()
                },
            )
        )
    return rows
