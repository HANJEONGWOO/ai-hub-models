# SPDX-License-Identifier: BSD-3-Clause
"""Extend the Qwen3-1.7B CL1024 four-state local attention study with K2/V2."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from allocation_offline_model import codec, rotation, rounded, tables
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from relative_kv_attention import (
    ARCHIVE,
    ELEMENTS_PER_LAYER,
    EPSILON,
    NUM_LAYERS,
    FourStateAttention,
    load_reference,
)

PRIOR_SUMMARY_SHA256 = (
    "f8d5334ff79c4322a6c9e859c1e8bc5d9a607b37441780d89e0bfdd9c5cb91c3"
)


def require_hash(path: Path, expected: str) -> str:
    measured = digest(path)
    if measured != expected:
        raise ValueError(f"SHA-256 mismatch at {path}: {measured} vs {expected}")
    return measured


class LocalMeasurement:
    def __init__(self, reference: FourStateAttention) -> None:
        self.reference = reference
        self.calls = 0
        self.measure_control = False

    def tiled_av(
        self, q_rot: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kb: int, vb: int
    ) -> torch.Tensor:
        # The canonical replay dispatches K4/K8 by layer membership. Pass the
        # two Lloyd-Max bit widths directly to the shared codec to support K2.
        groups = q_rot.shape[0] // k.shape[0]
        keys = codec(k, kb, 42).repeat_interleave(groups, 0)
        values = codec(v, vb, 542).repeat_interleave(groups, 0)
        chunks = []
        for start in range(0, 1024, 128):
            end = start + 128
            pad = 1024 - end
            prob = self.reference.probabilities(q_rot, keys, start, end)
            parts = []
            for off in range(0, 1024, 256):
                first, last = max(0, off - pad), max(0, off + 256 - pad)
                parts.append(
                    rounded(
                        prob[:, :, pad + first : pad + last] @ values[:, first:last]
                    )
                    if first < last
                    else torch.zeros_like(q_rot[:, start:end])
                )
            total = parts[0]
            for partial in parts[1:]:
                total = rounded(total + partial)
            chunks.append(rounded(total @ rotation(542, self.reference.device)))
        return torch.cat(chunks, 1)

    def __call__(
        self, tensors: list[torch.Tensor], _layers: set[int]
    ) -> list[torch.Tensor]:
        q = torch.cat(tensors[:-2], 0).squeeze(1).float()
        k = tensors[-2].squeeze(1).transpose(1, 2).float()
        v = tensors[-1].squeeze(1).float()
        if (
            q.shape != (16, 1024, 128)
            or k.shape != (8, 1024, 128)
            or v.shape != k.shape
        ):
            raise ValueError(f"Invalid QKV at layer {self.reference.layer}")
        target = self.reference.reference_av(
            q, k.repeat_interleave(2, 0), v.repeat_interleave(2, 0)
        )
        q_rot = rounded(q @ rotation(42, self.reference.device).T)
        target64 = target.double()
        states = [(2, 2), (4, 4)] if self.measure_control else [(2, 2)]
        self.statistics = torch.stack(
            [
                target64.square().sum(),
                *(
                    (self.tiled_av(q_rot, k, v, kb, vb).double() - target64)
                    .square()
                    .sum()
                    for kb, vb in states
                ),
            ]
        )
        self.calls += 1
        return list(target.unsqueeze(1).split(1, 0))


@torch.inference_mode()
def collect(root: Path, archive: Path) -> None:
    prior = archive / "relative_kv_20261124"
    summary_path = prior / "relative_scores.json"
    require_hash(summary_path, PRIOR_SUMMARY_SHA256)
    old = read(summary_path)
    require_hash(prior / "relative_scoring_identity.json", old["scoring_identity"])
    prior_identity = read(prior / "relative_scoring_identity.json")
    require_hash(
        Path(__file__).with_name("relative_kv_attention.py"),
        prior_identity["source_sha256"],
    )
    model_identity = archive / "local_kv_scores_20261123/local_scoring_identity.json"
    require_hash(model_identity, prior_identity["prior_calibration_identity_sha256"])
    require_hash(prior / "data_manifest.json", prior_identity["data_manifest_sha256"])
    docs = read(prior / "data_manifest.json")["windows"]["calibration"]
    if len(docs) != 8 or len({d["tokens_sha256"] for d in docs}) != 8:
        raise ValueError("Eight distinct archived windows required")
    runtime = {
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
    }
    if any(prior_identity[k] != v for k, v in runtime.items()):
        raise ValueError(f"Runtime differs from the archived study: {runtime}")
    print("Verifying archived model, replay graph, and calibration hashes", flush=True)
    for path, expected in read(model_identity)["source_sha256"].items():
        require_hash(Path(path), expected)
    for doc in docs:
        require_hash(prior / "assets" / doc["file"], doc["tokens_sha256"])
        require_hash(
            prior / "calibration" / Path(doc["file"]).with_suffix(".json"),
            old["documents_sha256"][doc["file"]],
        )
    decode_lut, encode_lut, boundaries = tables(2, "cpu")
    if decode_lut.numel() != 4 or encode_lut.numel() != 4 or boundaries.numel() != 3:
        raise ValueError("Unexpected 2-bit Lloyd-Max codebook")
    identity = _freeze_json(
        root / "scoring_identity.json",
        {
            **runtime,
            "source_sha256": digest(Path(__file__)),
            "prior_summary_sha256": PRIOR_SUMMARY_SHA256,
            "prior_scoring_identity_sha256": old["scoring_identity"],
            "data_manifest_sha256": prior_identity["data_manifest_sha256"],
            "codec": "K2 and V2 Lloyd-Max; Dense QR K seed 42, V seed 542; original FP16 effective scale",
            "two_bit_decode_lut": decode_lut.tolist(),
            "two_bit_norm_lut": encode_lut.tolist(),
            "two_bit_boundaries": boundaries.tolist(),
            "states": [[2, 2]],
            "k4v4_control_document": docs[0]["file"],
        },
    )
    raw = []
    with TemporaryDirectory(prefix="k2v2-attention-") as scratch:
        print("Loading W4A16 FP16-KV reference graph", flush=True)
        model, macros = load_reference(archive, Path(scratch), "cuda")
        probes = [LocalMeasurement(m) for m in macros]
        for part in model.parts:
            for layer in part.macros:
                part.macros[layer] = probes[layer]
        for i, doc in enumerate(docs):
            name = doc["file"]
            out = root / "calibration" / Path(name).with_suffix(".json")
            original = read(prior / "calibration" / out.name)
            if (
                original["tokens_sha256"] != doc["tokens_sha256"]
                or original["identity"] != old["scoring_identity"]
            ):
                raise ValueError(f"Archived trajectory mismatch: {name}")
            if not out.exists():
                start = time.monotonic()
                before = [p.calls for p in probes]
                for p in probes:
                    p.measure_control = i == 0
                tokens = np.fromfile(prior / "assets" / name, dtype="<i4")
                logits = model.logits(tokens, [])
                if (
                    logits.shape[0] != 1024
                    or not torch.isfinite(logits).all().item()
                    or any(
                        p.calls != n + 1 for p, n in zip(probes, before, strict=True)
                    )
                ):
                    raise ValueError(f"Incomplete reference replay: {name}")
                del logits
                stats = torch.stack([p.statistics for p in probes]).cpu().numpy()
                if not np.isfinite(stats).all() or (stats[:, 1:] < 0).any():
                    raise ValueError(f"Invalid local squared error: {name}")
                np.testing.assert_array_equal(stats[:, 0], original["reference_energy"])
                controls = {}
                if i == 0:
                    control = np.asarray(original["error_sums"])[
                        :, original["states"].index([4, 4])
                    ]
                    np.testing.assert_array_equal(stats[:, 2], control)
                    controls["k4v4_sse_max_abs_difference"] = float(
                        np.max(np.abs(stats[:, 2] - control))
                    )
                _freeze_json(
                    out,
                    {
                        "file": name,
                        "identity": identity,
                        "tokens_sha256": doc["tokens_sha256"],
                        "states": [[2, 2]],
                        "reference_passes": 1,
                        "elements_per_layer": ELEMENTS_PER_LAYER,
                        "error_sums": stats[:, 1:2].tolist(),
                        "reference_energy": stats[:, 0].tolist(),
                        "elapsed_s": time.monotonic() - start,
                        **controls,
                    },
                )
            saved = read(out)
            if (
                saved["identity"] != identity
                or saved["tokens_sha256"] != doc["tokens_sha256"]
                or saved["states"] != [[2, 2]]
            ):
                raise ValueError(f"Stale cached measurement: {out}")
            np.testing.assert_array_equal(
                saved["reference_energy"], original["reference_energy"]
            )
            if i == 0 and saved["k4v4_sse_max_abs_difference"] != 0:
                raise ValueError("Saved K4/V4 control mismatch")
            raw.append(saved)
            print(f"{i + 1}/{len(docs)} {name}, {saved['elapsed_s']:.2f}s", flush=True)
    energy = np.sum([d["reference_energy"] for d in raw], axis=0, dtype=np.float64)
    sums = np.sum([d["error_sums"] for d in raw], axis=0, dtype=np.float64)
    np.testing.assert_array_equal(energy, old["reference_energy"])
    if sums.shape != (NUM_LAYERS, 1) or not np.isfinite(sums).all() or (sums < 0).any():
        raise ValueError("Invalid aggregate K2/V2 squared errors")
    _freeze_json(
        root / "relative_scores.json",
        {
            "states": [[2, 2]],
            "reference_passes": len(raw),
            "scoring_identity": identity,
            "elements_per_layer": len(raw) * ELEMENTS_PER_LAYER,
            "epsilon": EPSILON,
            "relative_errors": (sums / (energy[:, None] + EPSILON)).tolist(),
            "error_sums": sums.tolist(),
            "reference_energy": energy.tolist(),
            "documents_sha256": {
                d["file"]: digest(
                    root / "calibration" / Path(d["file"]).with_suffix(".json")
                )
                for d in raw
            },
            "control": {
                "reference_energy_matches_original": True,
                "k4v4_document": docs[0]["file"],
                "k4v4_sse_max_abs_difference": raw[0]["k4v4_sse_max_abs_difference"],
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    collect(args.root, args.archive)
