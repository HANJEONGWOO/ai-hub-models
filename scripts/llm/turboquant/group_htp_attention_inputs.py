# SPDX-License-Identifier: BSD-3-Clause
"""Freeze identical W4A16 reference-trajectory Q/K/V inputs to on-device local AV probes."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from allocation_offline_model import Model, rounded
from compare_cross_model_budgets import digest, read, sources
from cross_model_plans import _freeze_json
from local_kv_attention_scores import ARCHIVE, ReferenceAttention, attention_specs
from scaling_kv_attention import graph_specs


class Capture(ReferenceAttention):
    def __init__(self, spec: tuple, folder: Path, model_id: str) -> None:
        layer, inputs, outputs, grids, *rest = spec
        super().__init__(layer, inputs, outputs, grids, "cpu")
        self.divisor = rest[0] if rest else None
        self.folder = folder
        self.file = ""
        _freeze_json(
            folder / f"layer_{layer:02d}" / "graph.json",
            {
                "model_id": model_id,
                "layer": layer,
                "query_heads": len(grids),
                "divisor": self.divisor,
                "query_source": "already scaled FP16"
                if not rest
                else "unscaled affine-grid Q",
                "grids": grids,
            },
        )

    def __call__(
        self,
        tensors: list[torch.Tensor],
        _layers: set[int],
        _v4: set[int] | None = None,
    ) -> list[torch.Tensor]:
        q = torch.cat(tensors[:-2], 0).squeeze(1).float()
        k = tensors[-2].squeeze(1).transpose(1, 2).float()
        v = tensors[-1].squeeze(1).float()
        if not self.file or q.shape[1:] != (1024, 128) or k.shape != v.shape:
            raise ValueError("Unexpected canonical QKV input")
        path = self.folder / f"layer_{self.layer:02d}" / self.file
        p = path.with_suffix(".npz")
        # Preserve Q prior to the large-model scale and K/V at their FP16 ABI.
        arrays = dict(
            q=q.float().cpu().numpy(),
            k=k.half().cpu().numpy(),
            v=v.half().cpu().numpy(),
        )
        temp = p.with_suffix(".tmp")
        with temp.open("wb") as out:
            np.savez(out, **arrays)
        temp.replace(p)
        heads = q.shape[0] // k.shape[0]
        key = (
            rounded(k / float(np.float16(self.divisor)))
            if self.divisor is not None
            else k
        )
        ref = self.reference_av(
            rounded(q), key.repeat_interleave(heads, 0), v.repeat_interleave(heads, 0)
        )
        self.reference_energy = float(ref.double().square().sum())
        return list(ref.unsqueeze(1).split(1, 0))


def verify_trajectory_sources(
    archive: Path, model: str, fp: Path, tq: Path, split: Path, folder: Path
) -> None:
    """Verify the exact prior graph / encoding digests and all shared external weights."""
    small = model == "qwen3_1_7b"
    source = (
        archive / "local_kv_scores_20261123/local_scoring_identity.json"
        if small
        else archive
        / "adjacent_kv_scaling_20261124"
        / model
        / "relative_scoring_identity.json"
    )
    prior = read(source)
    graph_files = prior["source_sha256" if small else "graph_files_sha256"]
    for filename, expected in graph_files.items():
        if digest(Path(filename)) != expected:
            raise ValueError(f"Changed reference graph, data or code: {filename}")
    source_sha = digest(source)
    previous = {}
    if not small:
        weight_manifest = source.with_name("weight_identity.json")
        if digest(weight_manifest) != prior["weights_identity_sha256"]:
            raise ValueError("Archived weight audit changed")
        cached = read(weight_manifest)
        previous = {
            name: {"sha256": sha, "stat": cached["file_stats"][name]}
            for name, sha in cached["files_sha256"].items()
        }
    dest = folder / "trajectory_identity.json"
    if dest.exists():
        previous.update(read(dest)["weights"])
    manifest = read(split / "split_manifest.json")
    used = {}
    for part, info in manifest["parts"].items():
        bundle = Path(info["bundle_dir"])
        blobs = list(bundle.glob("*.data"))
        if len(blobs) != 1:
            raise ValueError(f"Expected one shared external weight blob in {bundle}")
        blob = blobs[0].resolve(strict=True)
        if not part.startswith("part1_") and not (
            blob.samefile(fp / blob.name) and blob.samefile(tq / blob.name)
        ):
            raise ValueError(f"Original and local replay weights differ for {blob}")
        stat = blob.stat()
        facts = [stat.st_size, stat.st_mtime_ns]
        row = previous.get(str(blob))
        sha = row["sha256"] if row and row["stat"] == facts else digest(blob)
        if row and sha != row["sha256"]:
            raise ValueError(f"W4A16 checkpoint changed for {blob}")
        used[str(blob)] = {"sha256": sha, "stat": facts}
    _freeze_json(
        dest,
        {
            "model_id": model,
            "historical_graph_identity_sha256": source_sha,
            "graph_files_sha256": graph_files,
            "split_manifest_sha256": digest(split / "split_manifest.json"),
            "weights": used,
        },
    )


@torch.inference_mode()
def capture(archive: Path, experiment: Path, model_id: str) -> None:
    prior = archive / "relative_kv_20261124"
    docs = read(prior / "data_manifest.json")["windows"]["calibration"]
    if len(docs) != 8 or any(
        digest(prior / "assets" / d["file"]) != d["tokens_sha256"] for d in docs
    ):
        raise ValueError("Unexpected calibration set")
    folder = experiment / model_id / "attention" / "inputs"
    tq, assets, split = sources(archive, model_id)
    manifest = read(split / "split_manifest.json")
    parts = len(manifest["parts"])
    small = model_id == "qwen3_1_7b"
    fp = (
        archive / "qwen3_1_7b_fp16_attention_20260929/bundle"
        if small
        else split.parent / "fp16"
    )
    folder.mkdir(parents=True, exist_ok=True)
    verify_trajectory_sources(archive, model_id, fp, tq, split, folder)
    if all((folder / (Path(doc["file"]).stem + ".json")).is_file() for doc in docs):
        for doc in docs:
            cached = read(folder / (Path(doc["file"]).stem + ".json"))
            if cached["tokens_sha256"] != doc["tokens_sha256"] or any(
                digest(folder / p) != h for p, h in cached["layer_file_sha256"].items()
            ):
                raise ValueError("Stale cached calibration input")
        print(model_id, "verified complete inputs", flush=True)
        return
    with TemporaryDirectory(prefix="group-htp-ref-") as tmpdir:
        tmp = Path(tmpdir)
        specs = []
        for part in range(2, parts + 1):
            name = f"prompt_ar128_cl1024_{part}_of_{parts}.onnx"
            if small:
                specs.append(attention_specs(fp / name, tq / name, tmp / name))
            else:
                specs.append(
                    graph_specs(
                        fp / name,
                        tq / name,
                        tmp / name,
                        manifest["model"]["architecture"],
                    )
                )
        model = Model(
            tmp, assets, "cuda", split_dir=split, stream_parts=True, stream_weights=True
        )
        macros = []
        for part, per_part in zip(model.parts[1:], specs, strict=True):
            for spec in per_part:
                macro = Capture(spec, folder, model_id)
                part.macros[macro.layer] = macro
                macros.append(macro)
        for part in model.parts:
            part.to("cuda")
        model.stream_parts = False
        for doc in docs:
            file = Path(doc["file"]).stem
            report = folder / f"{file}.json"
            if report.exists():
                old = read(report)
                if doc["tokens_sha256"] != old["tokens_sha256"] or any(
                    digest(folder / p) != h for p, h in old["layer_file_sha256"].items()
                ):
                    raise ValueError(f"Invalid complete input files for {file}")
                continue
            for m in macros:
                m.file = file
            logits = model.logits(
                np.fromfile(prior / "assets" / doc["file"], dtype="<i4"), []
            )
            if not torch.isfinite(logits).all().item():
                raise ValueError("Nonfinite reference trajectory")
            historical = (
                (
                    prior
                    if small
                    else archive / "adjacent_kv_scaling_20261124" / model_id
                )
                / "calibration"
                / f"{file}.json"
            )
            expected = read(historical)["reference_energy"]
            actual = [m.reference_energy for m in macros]
            if not np.allclose(actual, expected, rtol=2e-6, atol=0):
                raise ValueError(
                    f"FP16 trajectory mismatch: {np.max(np.abs(np.array(actual) / expected - 1))}"
                )
            paths = [folder / f"layer_{m.layer:02d}" / f"{file}.npz" for m in macros]
            _freeze_json(
                report,
                dict(
                    model_id=model_id,
                    tokens_sha256=doc["tokens_sha256"],
                    input_backend="CUDA W4A16 FP16-KV replay",
                    reference_energy=actual,
                    historical_sha256=digest(historical),
                    layer_file_sha256={
                        str(p.relative_to(folder)): digest(p) for p in paths
                    },
                ),
            )
            print(model_id, file, "captured", len(paths), "layers", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--archive", default=ARCHIVE, type=Path)
    args = parser.parse_args()
    capture(args.archive, args.root, args.model)
