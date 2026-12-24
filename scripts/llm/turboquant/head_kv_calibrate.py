# SPDX-License-Identifier: BSD-3-Clause
"""Collect GQA-group error on the archived Qwen FP16-KV trajectories."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from allocation_offline_model import Model, rounded
from compare_cross_model_budgets import digest, read, sources
from cross_model_plans import _freeze_json
from gain_kv_evaluate import REPORTS, SMALL, TOOLS
from gain_kv_plans import calibration_costs
from head_kv_plans import PAIRS, build_plans, head_rows
from model_identity import QWEN_SHAPES
from refinement_data import ARCHIVE
from relative_kv_attention import FourStateAttention, load_reference
from report_local_kv_scores import export_csv
from scaling_kv_attention import ScaledAttention, graph_specs
from select_mixed_layers import OPTIONS

PREVIOUS = REPORTS / "gain_kv_gpu"
OUTPUT = REPORTS / "head_kv_gpu"
STUDY = "head_kv_20261224"
MODELS = ("qwen3_1_7b", "qwen3_4b", "qwen3_8b")


class MeasureHeads:
    """Propagate only reference AV. Pool all query heads sharing each KV head."""

    def __init__(self, macro: FourStateAttention, query_heads: int) -> None:
        self.macro = macro
        self.query_heads = query_heads
        self.calls = 0

    def __call__(
        self,
        tensors: list[torch.Tensor],
        _layers: set[int],
        _v4_layers: set[int] | None = None,
    ) -> list[torch.Tensor]:
        m = self.macro
        q = torch.cat(tensors[:-2], 0).squeeze(1).float()
        k = tensors[-2].squeeze(1).transpose(1, 2).float()
        v = tensors[-1].squeeze(1).float()
        if (
            q.shape != (self.query_heads, 1024, 128)
            or k.shape != (8, 1024, 128)
            or k.shape != v.shape
        ):
            raise ValueError(f"Unexpected QKV layout at layer {m.layer}")
        groups = self.query_heads // 8
        # Match the divisor placement of each archived FP16 and TQ graph.
        if isinstance(m, ScaledAttention):
            k_ref = rounded(k / float(np.float16(m.divisor)))
            q_ref, q_local = rounded(q), rounded(q / m.divisor)
        else:
            k_ref, q_ref, q_local = k, q, q
        ref = m.reference_av(
            q_ref, k_ref.repeat_interleave(groups, 0), v.repeat_interleave(groups, 0)
        )
        local = m.local_av(q_local, k, v)
        target = ref.double().reshape(8, -1)
        self.stats = torch.stack(
            [
                target.square().sum(1),
                *(
                    (local[p].double().reshape(8, -1) - target).square().sum(1)
                    for p in PAIRS
                ),
            ],
            dim=1,
        )
        self.calls += 1
        return list(ref.unsqueeze(1).split(1, 0))


def reference_model(
    archive: Path, tmp: Path, mid: str, prior: Path
) -> tuple[Model, list[MeasureHeads]]:
    layers, _, heads, kv_heads, dim = QWEN_SHAPES[mid]
    if mid == SMALL:
        model, _ = load_reference(archive, tmp, "cuda")
    else:
        graphs, assets, split = sources(archive, mid)
        arch = read(prior / "relative_scoring_identity.json")["architecture"]
        if (
            arch["num_hidden_layers"],
            arch["num_attention_heads"],
            arch["num_key_value_heads"],
            arch["head_dim"],
        ) != (layers, heads, kv_heads, dim):
            raise ValueError("Incorrect architecture")
        n = len(read(split / "split_manifest.json")["parts"])
        names = [f"prompt_ar128_cl1024_{i}_of_{n}.onnx" for i in range(2, n + 1)]
        specs = [
            graph_specs(split.parent / "fp16" / name, graphs / name, tmp / name, arch)
            for name in names
        ]
        model = Model(
            tmp, assets, "cuda", split_dir=split, stream_parts=True, stream_weights=True
        )
        for part, group in zip(model.parts[1:], specs, strict=True):
            for layer, ins, outs, grids, divisor in group:
                m = ScaledAttention(layer, ins, outs, grids, "cpu")
                m.divisor = divisor
                part.macros[layer] = m
        for part in model.parts:
            part.to("cuda")
        model.stream_parts = False
    measures = []
    for part in model.parts:
        for i, macro in sorted(part.macros.items()):
            if i != len(measures) or macro.layer != i:
                raise ValueError("Unordered attention layers")
            part.macros[i] = MeasureHeads(macro, heads)
            measures.append(part.macros[i])
    if len(measures) != layers:
        raise ValueError("Incomplete attention coverage")
    return model, measures


@torch.inference_mode()
def collect(mid: str, archive: Path, root: Path, output: Path) -> None:
    started = time.monotonic()
    protocol = read(PREVIOUS / "protocol.json")
    details = protocol["models"][mid]
    shared = archive / protocol["calibration_data_study"]
    prior = archive / details["calibration_score_study"]
    manifest = shared / "data_manifest.json"
    docs = read(manifest)["windows"]["calibration"]
    n, _, heads, kv, _ = QWEN_SHAPES[mid]
    if digest(manifest) != protocol["calibration_manifest_sha256"] or len(docs) != 8:
        raise ValueError("Changed calibration windows")
    calibration_costs(prior, shared, docs, details, n)
    identity = {
        "model_id": mid,
        "states": PAIRS,
        "cl": 1024,
        "gqa_group_size": heads // kv,
        "calibration_manifest_sha256": digest(manifest),
        "source_scores_sha256": details["relative_scores_sha256"],
        "source_plans_sha256": digest(PREVIOUS / mid / "plans.json"),
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
        "scripts": {
            name: digest(TOOLS / name)
            for name in (
                "head_kv_calibrate.py",
                "head_kv_plans.py",
                "allocation_offline_model.py",
                "relative_kv_attention.py",
                "scaling_kv_attention.py",
                "local_kv_attention_scores.py",
            )
        },
    }
    sha = _freeze_json(root / "calibration_identity.json", identity)
    _freeze_json(output / "calibration_identity.json", identity)
    scores = []
    hashes = {}
    errors = []
    with TemporaryDirectory(prefix="head-kv-fp16-") as folder:
        model = None
        for doc in docs:
            file = doc["file"]
            dest = root / "calibration" / Path(file).with_suffix(".json")
            raw = read(prior / "calibration" / dest.name)
            expected = np.column_stack(
                [
                    raw["reference_energy"],
                    np.asarray(raw["error_sums"])[:, [OPTIONS.index(p) for p in PAIRS]],
                ]
            )
            if not dest.exists():
                if model is None:
                    print(mid, "loading FP16-KV reference", flush=True)
                    model, measures = reference_model(archive, Path(folder), mid, prior)
                    print(
                        mid, "ready", round(time.monotonic() - started, 2), flush=True
                    )
                begin = time.monotonic()
                before = [m.calls for m in measures]
                tokens = np.fromfile(shared / "assets" / file, dtype="<i4")
                logits = model.logits(tokens, [])
                if (
                    logits.shape != (1024, 151936)
                    or not torch.isfinite(logits).all().item()
                ):
                    raise ValueError("Invalid reference logits")
                del logits
                if any(m.calls - b != 1 for m, b in zip(measures, before, strict=True)):
                    raise ValueError("Expected exactly one pass per layer")
                arr = torch.stack([m.stats for m in measures]).cpu().numpy()
                np.testing.assert_allclose(arr.sum(1), expected, rtol=1e-8, atol=1e-12)
                _freeze_json(
                    dest,
                    {
                        "file": file,
                        "identity": sha,
                        "tokens_sha256": doc["tokens_sha256"],
                        "elapsed_s": time.monotonic() - begin,
                        "reference_passes": 1,
                        "energy_and_sse": arr.tolist(),
                    },
                )
            row = read(dest)
            if (
                row["identity"] != sha
                or row["tokens_sha256"] != doc["tokens_sha256"]
                or row["file"] != file
                or row["reference_passes"] != 1
            ):
                raise ValueError("Stale document")
            arr = np.asarray(row["energy_and_sse"], dtype=np.float64)
            if (
                arr.shape != (n, 8, 4)
                or not np.isfinite(arr).all()
                or np.any(arr < 0)
                or np.any(arr[:, :, 0] <= 0)
            ):
                raise ValueError("Invalid head statistics")
            np.testing.assert_allclose(arr.sum(1), expected, rtol=1e-8, atol=1e-12)
            errors.append(
                float(
                    np.max(np.abs(arr.sum(1) - expected) / np.maximum(expected, 1e-12))
                )
            )
            hashes[file] = digest(dest)
            scores.append(arr)
            print(
                mid,
                file,
                round(row["elapsed_s"], 2),
                "s, layer parity",
                errors[-1],
                flush=True,
            )
    pooled = np.sum(scores, axis=0, dtype=np.float64)
    energy, sse = pooled[:, :, 0], pooled[:, :, 1:]
    summary = {
        "identity": sha,
        "reference_energy": energy.tolist(),
        "error_sums": sse.tolist(),
        "states": PAIRS,
        "documents_sha256": hashes,
        "max_layer_sum_relative_difference": max(errors),
    }
    start = time.monotonic()
    plans = build_plans(mid, energy, sse, read(PREVIOUS / mid / "plans.json"))
    solve_s = time.monotonic() - start
    for folder in (root, output):
        _freeze_json(folder / "head_scores.json", summary)
        _freeze_json(folder / "plans.json", plans)
    export_csv(output / "heads.csv", head_rows(energy, sse, plans))
    if not (root / "calibration_timing.json").exists():
        _freeze_json(
            root / "calibration_timing.json",
            {"elapsed_s": time.monotonic() - started, "plan_s": solve_s},
        )
    print(
        mid, "complete", {k: p["local_error_pct"] for k, p in plans.items()}, flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    collect(
        args.model, args.archive, args.archive / STUDY / args.model, OUTPUT / args.model
    )
