# SPDX-License-Identifier: BSD-3-Clause
"""Prepare the two Llama W4A16 model sources and their local split ONNX graphs."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
from huggingface_hub import snapshot_download
from model_identity import sha256_file

REPORT = Path(__file__).parent / "experiments/llama_kv_attention_gpu"
LOCK = json.loads((REPORT / "source-lock.json").read_text())


def verify_hf_source(path: Path, spec: dict) -> None:
    """Check every required file against its Git blob ID or LFS SHA-256."""
    for filename, expected in spec["files"].items():
        file = path / filename
        if file.stat().st_size != expected["bytes"]:
            raise ValueError(f"Unexpected size of {file}")
        if "sha256" in expected:
            actual = sha256_file(file)
            target = expected["sha256"]
        else:
            data = file.read_bytes()
            actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            target = expected["git_blob_sha1"]
        if actual != target:
            raise ValueError(f"Unexpected hash of {file}")


def encodings(root: Path, spec: dict) -> Path:
    directory = root / "source"
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "model.encodings"
    if not path.exists():
        with TemporaryDirectory(dir=directory) as work:
            tmp = Path(work) / path.name
            with requests.get(spec["encodings_url"], stream=True, timeout=60) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as sink:
                    for block in resp.iter_content(chunk_size=1 << 20):
                        sink.write(block)
            if sha256_file(tmp) != spec["encodings_sha256"]:
                raise ValueError("The downloaded Qualcomm W4A16 encoding hash changed")
            tmp.rename(path)
    if sha256_file(path) != spec["encodings_sha256"]:
        raise ValueError(f"Encoding hash mismatch: {path}")
    return path


def build_split(model: str, root: Path, source: Path, encoding: Path) -> None:
    import torch

    collection = importlib.import_module(f"qai_hub_models.models.{model}").Model
    checkpoint = root / "checkpoint"
    pin = {
        "model": model,
        "revision": LOCK[model]["revision"],
        "w4a16_encodings_sha256": LOCK[model]["encodings_sha256"],
        "source_lock_sha256": sha256_file(REPORT / "source-lock.json"),
    }
    if not checkpoint.exists():
        with TemporaryDirectory(dir=root) as work:
            staging = Path(work) / "checkpoint"
            staging.mkdir()
            shutil.copyfile(encoding, staging / "model.encodings")
            cpu = torch.device("cpu")
            fp = collection.fp_presplit_cls.from_pretrained(
                checkpoint=source, host_device=cpu
            )
            quant = collection.part_base_cls.quant_presplit_cls
            quant.create_onnx_models(
                checkpoint=staging,
                fp_model=fp,
                context_length=1024,
                host_device=cpu,
                llm_io_type=fp.llm_io_type,
            )
            quant.save_tokenizer_and_config(staging, fp)
            files = [
                "model_dynamic.onnx",
                "model.data",
                "config.json",
                "model.encodings",
                "tokenizer.json",
                "tokenizer_config.json",
            ]
            hashes = {name: sha256_file(staging / name) for name in files}
            (staging / "export_identity.json").write_text(
                json.dumps({**pin, "files_sha256": hashes}, indent=2, sort_keys=True)
                + "\n"
            )
            staging.rename(checkpoint)
            # Export retains the full FP network in a class cache. Release it
            # before launching the splitting process on memory-limited hosts.
            collection.fp_presplit_cls.release()
            del fp
    provenance = json.loads((checkpoint / "export_identity.json").read_text())
    if any(provenance.get(k) != v for k, v in pin.items()) or any(
        sha256_file(checkpoint / name) != digest
        for name, digest in provenance["files_sha256"].items()
    ):
        raise ValueError("Checkpoint differs from the pinned W4A16 export")

    split = root / "split"
    if not split.exists():
        with TemporaryDirectory(dir=root) as work:
            staging = Path(work) / "split"
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("split_checkpoint.py")),
                    "--model-id",
                    model,
                    "--checkpoint",
                    str(checkpoint),
                    "--out",
                    str(staging),
                ],
                check=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
            manifest_file = staging / "split_manifest.json"
            manifest = json.loads(manifest_file.read_text())
            for part in manifest["parts"].values():
                part["bundle_dir"] = str(split / Path(part["bundle_dir"]).name)
            manifest_file.write_text(json.dumps(manifest, indent=2) + "\n")
            staging.rename(split)
    manifest = json.loads((split / "split_manifest.json").read_text())
    if manifest["model_id"] != model or set(manifest["parts"]) != set(collection.parts):
        raise ValueError(f"Unexpected split manifest in {split}")
    for part in manifest["parts"].values():
        directory = Path(part["bundle_dir"])
        expected = {
            **part["data_sha256"],
            part["class"] + ".onnx": part["onnx_sha256"],
            part["class"] + ".encodings": part["encodings_sha256"],
        }
        if directory.parent != split or any(
            sha256_file(directory / name) != digest for name, digest in expected.items()
        ):
            raise ValueError(f"Unverified split bundle: {directory}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Study archive root")
    parser.add_argument("--model-id", required=True, choices=sorted(LOCK))
    parser.add_argument(
        "--stage", choices=("encodings", "weights", "split"), default="split"
    )
    parser.add_argument("--hf-source", type=Path, help="Existing official HF snapshot")
    args = parser.parse_args()
    spec = LOCK[args.model_id]
    root = args.root.resolve() / args.model_id
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".assets.lock").open("a") as lock:
        # A split can start while the same model's weights are being prefetched.
        fcntl.flock(lock, fcntl.LOCK_EX)
        encoding = encodings(root, spec)
        print(
            f"Verified {args.model_id} W4A16 encodings {spec['encodings_sha256']}",
            flush=True,
        )
        if args.stage == "encodings":
            return
        source = args.hf_source
        if source is None:
            source = root / "meta"
            snapshot_download(
                repo_id=spec["repo"],
                revision=spec["revision"],
                allow_patterns=list(spec["files"]),
                local_dir=str(source),
            )
        verify_hf_source(source.resolve(), spec)
        print(f"Verified {args.model_id} Meta snapshot {spec['revision']}", flush=True)
        if args.stage == "weights":
            return
        build_split(args.model_id, root, source.resolve(), encoding)


if __name__ == "__main__":
    main()
