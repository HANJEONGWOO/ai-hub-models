# SPDX-License-Identifier: BSD-3-Clause
"""Measure actual rounded attention outputs and end-to-end W4A16 test NLL."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from adjacent_kv_inputs import checked, verify_inputs
from allocation_offline_model import Model, codec, tables
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from evaluate_adjacent_kv import load_model
from kv_plot_utils import rows
from select_mixed_layers import OPTIONS
from value_centroid_codec import apply_lut, decode, encode, wrap_model
from value_centroid_fit import label, trajectories
from value_centroid_inputs import (
    ARCHIVE,
    BASE,
    DATA,
    METHODS,
    RUN,
    STATES,
    TOOLS,
    inputs,
    tokens,
)


def load_luts(root: Path, device: str) -> dict:
    plan, windows = inputs()
    meta = read(root / "fit.json")
    checked(root / "capture.json", meta["capture_sha256"])
    checked(root / "centroids.json", meta["centroids_sha256"])
    for filename, sha in meta["scripts"].items():
        checked(TOOLS / filename, sha)
    frozen = read(root / "centroids.json")
    if (
        frozen["calibration_tokens"]
        != [d["tokens_sha256"] for d in windows["calibration"]]
        or frozen["config_hash"] != plan["config_hash"]
        or frozen["dtype"] != "float16"
    ):
        raise ValueError("Centroids do not match frozen calibration and bit mask")
    luts = {}
    for pair in STATES:
        levels = 1 << pair[1]
        for method, shape in zip(
            METHODS, [(levels,), (28, levels), (28, 8, levels)], strict=True
        ):
            a = np.asarray(frozen["tables"][label(pair)][method])
            if (
                a.shape != shape
                or not np.all(np.isfinite(a))
                or not np.array_equal(a, a.astype(np.float16))
                or not np.array_equal(a, -a[..., ::-1])
                or not np.all(np.diff(a) > 0)
            ):
                raise ValueError(f"Invalid LUT {pair} {method}")
            if method == "baseline":
                np.testing.assert_array_equal(a, tables(pair[1], "cpu")[0].numpy())
            lut = torch.tensor(a, dtype=torch.float16, device=device)
            luts[pair, method] = lut.expand(28, -1) if method == "baseline" else lut
    return luts


def identity(root: Path) -> str:
    return _freeze_json(
        root / "evaluation.json",
        dict(
            fit_sha256=digest(root / "fit.json"),
            evaluator_sha256=digest(Path(__file__)),
            protocol_sha256=digest(root / "protocol.json"),
        ),
    )


@torch.inference_mode()
def local(root: Path, cache: Path) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    luts = load_luts(root, "cuda")
    sha = identity(root)
    prior = ARCHIVE / DATA["calibration"]
    history = read(prior / "relative_scores.json")
    checked(
        prior / "relative_scores.json",
        read(BASE / "calibration_identity.json")["calibration_scores_sha256"],
    )
    if history["states"] != [list(p) for p in OPTIONS]:
        raise ValueError("Changed calibration column order")
    for split in DATA:
        start = time.monotonic()
        for doc, m, q, k, v, target in trajectories(root, cache, split):
            out = root / "attention" / split / Path(doc["file"]).with_suffix(".json")
            if m.layer == 0:
                stats = []
                parity = []
            # Freeze both the indices and the effective scale for all three decoders.
            enc = {vb: encode(v, vb) for vb in (2, 4)}
            keys = {kb: codec(k, kb, 42, structured=kb == 8) for kb in (4, 8)}
            ref = target.double().reshape(8, -1)
            layer = [ref.square().sum(1)]
            for pair in STATES:
                kb, vb = pair
                for method in METHODS:
                    val = decode(*enc[vb], luts[pair, method][m.layer])
                    if method == "baseline" and kb == 4:
                        parity.append((val - codec(v, vb, 542)).abs().max())
                    result = apply_lut(m, q, keys[kb], val)
                    layer.append((result.double().reshape(8, -1) - ref).square().sum(1))
            stats.append(torch.stack(layer, 1))
            if m.layer == 27:
                data = torch.stack(stats).cpu().numpy()
                if (
                    data.shape != (28, 8, 10)
                    or not np.isfinite(data).all()
                    or np.any(data[:, :, 0] <= 0)
                    or float(torch.stack(parity).max()) != 0
                ):
                    raise ValueError("V reconstruction or attention validation failed")
                sums = data.sum(1)
                if split == "calibration":
                    path = prior / "calibration" / out.name
                    checked(path, history["documents_sha256"][doc["file"]])
                    old = read(path)
                    np.testing.assert_allclose(
                        sums[:, 0], old["reference_energy"], rtol=1e-12, atol=0
                    )
                    np.testing.assert_allclose(
                        sums[:, 1::3],
                        np.asarray(old["error_sums"])[
                            :, [OPTIONS.index(p) for p in STATES]
                        ],
                        rtol=1e-12,
                        atol=0,
                    )
                _freeze_json(
                    out,
                    dict(
                        evaluation=sha,
                        file=doc["file"],
                        tokens_sha256=doc["tokens_sha256"],
                        baseline_codec_max_abs=0,
                        columns=[
                            "reference_energy",
                            *[
                                label(p) + " " + method
                                for p in STATES
                                for method in METHODS
                            ],
                        ],
                        sums_by_layer_and_kv_head=data.tolist(),
                    ),
                )
                print(
                    split, doc["file"], round(time.monotonic() - start, 2), flush=True
                )


@torch.inference_mode()
def score(root: Path, model: Model | None = None) -> None:
    plan, windows = inputs()
    meta = read(root / "capture.json")
    if verify_inputs(ARCHIVE / DATA["calibration"])[1] != meta["runtime"]:
        raise ValueError("Different W4A16 graph or evaluator")
    luts = load_luts(root, "cuda")
    sha = identity(root)
    prior = {
        r["file"]: r
        for r in rows(BASE / "document_nll.csv")
        if r["plan"] == plan["plan_id"] and r["split"] == "test"
    }
    if len(prior) != 8:
        raise ValueError("Incomplete baseline")
    macros = None
    for doc in windows["test"]:
        name = doc["file"]
        data = tokens("test", doc)
        old = prior[name]
        if (
            old["tokens_sha256"] != doc["tokens_sha256"]
            or old["config_hash"] != plan["config_hash"]
        ):
            raise ValueError("Historical NLL input mismatch")
        for method in METHODS:
            path = root / "nll" / method / Path(name).with_suffix(".json")
            key = dict(
                method=method,
                file=name,
                config_hash=plan["config_hash"],
                tokens_sha256=doc["tokens_sha256"],
                evaluation=sha,
            )
            if not path.exists():
                if model is None:
                    model = load_model(ARCHIVE)
                if macros is None:
                    macros = wrap_model(model)
                for i, (m, pair) in enumerate(zip(macros, plan["bits"], strict=True)):
                    m.configure(luts[tuple(pair), method][i])
                    m.calls = 0
                result, logits = model.score(
                    data, plan["k8_layers"], v4_layers=plan["v4_layers"]
                )
                del logits
                if any(m.calls != 1 for m in macros):
                    raise ValueError("Incomplete model traversal")
                _freeze_json(path, {**key, **result})
            raw = read(path)
            if (
                any(raw[k] != v for k, v in key.items())
                or raw["scored_tokens"] != 1023
                or not math.isfinite(raw["nll_sum"])
                or not math.isclose(
                    raw["mean_nll"], raw["nll_sum"] / 1023, rel_tol=1e-13
                )
            ):
                raise ValueError(f"Invalid score {path}")
            if method == "baseline" and raw["nll_sum"] != float(old["nll_sum"]):
                raise ValueError(
                    f"Baseline differs from canonical replay {name} {raw['nll_sum']} vs {old['nll_sum']}"
                )
            print(name, method, raw["mean_nll"], round(raw["elapsed_s"], 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("attention", "nll"))
    parser.add_argument("--root", type=Path, default=RUN)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.stage == "attention":
        if not args.cache:
            parser.error("attention requires --cache")
        local(args.root, args.cache)
    else:
        score(args.root)
