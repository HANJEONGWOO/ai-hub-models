# SPDX-License-Identifier: BSD-3-Clause
"""Compile each distinct transformer split once; publish complete CL1024 HTP bundles."""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from compare_cross_model_budgets import read
from convert_parts import (
    DEFAULT_SDK,
    apply_profile,
    graph_name,
)
from cross_model_plans import MODELS
from model_identity import sha256_file
from refinement_data import ARCHIVE
from refinement_data import publish as publish_bytes

from qai_hub_models.models.templates.llm.turboquant.config import get_profile

HERE = Path(__file__).resolve().parent
CODES = {(8, 4): "H", (4, 4): "M", (4, 2): "L"}


sha = cache(sha256_file)


def publish(path: Path, obj: dict) -> None:
    publish_bytes(path, (json.dumps(obj, indent=2) + "\n").encode())


def link(source: Path, target: Path) -> None:
    source = source.resolve(strict=True)
    try:
        target.symlink_to(source)
    except FileExistsError:
        if target.resolve() != source:
            raise ValueError(f"Conflicting link: {target}") from None


@dataclass
class Model:
    run: Path
    split: Path
    historical: Path
    old: dict
    parts: dict
    layers: dict
    plans: dict
    native: Path

    @classmethod
    def load(cls, root: Path, model: str, archive: Path) -> Model:
        run = root / model
        if model == MODELS[0]:
            history = archive / "structured_k8_nll_allocation_20261013/early"
        else:
            history = (
                archive
                / "structured_k8_model_scaling_20261026"
                / model
                / "structured_odd"
            )
        protocol = read(history.parent / "protocol.json")
        split = Path(protocol["split"])
        split_file = split / "split_manifest.json"
        manifest = read(split_file)
        parts = manifest["parts"]
        layers = {
            i: sorted(
                int(m[1])
                for t in part["inputs"]
                if (m := re.fullmatch(r"past_key_(\d+)_in", t["name"]))
            )
            for i, part in enumerate(parts.values(), 1)
        }
        plans = read(run / "plans.json")
        if len(plans) != 12 or layers[1]:
            raise ValueError(
                "Expected twelve masks and a KV-independent embedding partition"
            )
        for name, plan in plans.items():
            if plan != read(run / "plans" / f"{name}.json"):
                raise ValueError(f"Inconsistent frozen plan {name}")
            if (
                get_profile(plan["profile"], layer_plan=plan).config_hash()
                != plan["config_hash"]
            ):
                raise ValueError(f"Inconsistent cache identity {name}")
        expected = protocol.get("source_sha256", protocol.get("frozen_files"))
        if not expected or expected.get(
            str(split_file), expected.get(str(split_file.resolve()))
        ) != sha(split_file):
            raise ValueError(
                f"Split weights manifest differs from prior study: {split_file}"
            )
        # Check actual source graph, encodings and external W4A16 weights once per model.
        for part in parts.values():
            for suffix in (".onnx", ".encodings", ".data"):
                path = Path(part["bundle_dir"]) / (part["class"] + suffix)
                if expected.get(str(path), expected.get(str(path.resolve()))) != sha(
                    path
                ):
                    raise ValueError(f"Source asset changed: {path}")
        meta = read(history / "convert_report.json")
        if model != MODELS[0] and meta["split_manifest_sha256"] != sha(split_file):
            raise ValueError("Historical embedding source differs")
        embed = next(iter(parts)) + ".bin"
        if model == MODELS[0]:
            expected_embed = {
                value
                for key, value in expected.items()
                if Path(key).name == embed
                and Path(key).resolve() == (history / embed).resolve()
            }
        else:
            expected_embed = {read(history / "embedding_reuse.json")["binary_sha256"]}
        if sha((history / embed).resolve()) not in expected_embed:
            raise ValueError("Historical embedding checksum differs")
        native = archive / "uniform_k8_baseline_20261020/native"
        for lib in read(native / "manifest.json")["libraries"].values():
            if sha(Path(lib["path"])) != lib["sha256"]:
                raise ValueError(f"Native library changed: {lib['path']}")
        return cls(run, split, history, meta, parts, layers, plans, native)

    def signature(self, number: int, plan: dict) -> str:
        return "".join(CODES[tuple(plan["bits"][i])] for i in self.layers[number])

    def directory(self, number: int, plan: dict) -> Path:
        return self.run / "builds" / f"part{number}_{self.signature(number, plan)}"

    def candidates(self, part: int, plan: dict) -> Iterator[Path]:
        # Some older 1.7B reports predate the split-manifest-hash field. Their
        # experiment protocol identifies the same split; we also compare every
        # generated AR1/AR128 graph, encoding and weight before accepting a hit.
        if self.run.name == MODELS[0]:
            parent = self.native.parents[1] / "structured_k8_layer_search_v2_20261020"
            if (
                Path(read(parent / "protocol.json")["split"]).resolve()
                != self.split.resolve()
            ):
                return
            names = ("boundary", "early")
        else:
            parent = self.historical.parent
            names = (
                "k4_v4",
                "structured_boundary",
                "structured_odd",
                "structured_candidate_0",
                "structured_candidate_1",
            )
        layer_ids = self.layers[part]
        for name in names:
            source = parent / name
            meta = read(source / "convert_report.json")
            cfg = meta["config"]
            old_bits = cfg.get("layer_plan", {}).get("bits")
            if old_bits is None:
                old_bits = [[cfg["key"]["bits"], cfg["value"]["bits"]]] * len(
                    plan["bits"]
                )
            if any(old_bits[i] != plan["bits"][i] for i in layer_ids):
                continue
            if (
                meta["native_decoder"] == read(self.native / "manifest.json")
                and meta["sdk"] == str(DEFAULT_SDK)
                and (
                    self.run.name == MODELS[0]
                    or meta.get("split_manifest_sha256")
                    == sha(self.split / "split_manifest.json")
                )
                and meta["context_buckets"] == [1024]
                and meta["attention_tile"] == 256
                and meta["quantize_current_kv"]
                and meta["rotated_attention"]
            ):
                yield source


def verify_context(model: Model, part: int, plan: dict, source: Path) -> str:
    name = list(model.parts)[part - 1]
    binary = source / (name + ".bin")
    info = read(source / (name + ".json"))["info"]
    names = {graph_name(seq, 1024, part, len(model.parts)): seq for seq in (1, 128)}
    expected_options = {
        "graphs": [{"graph_names": list(names), "O": 3, "vtcm_mb": 0}],
        "devices": [{"soc_model": 87, "dsp_arch": "v81", "pd_session": "unsigned"}],
        "context": {"weight_sharing_enabled": True},
    }
    if read(source / (name + "_htp.json")) != expected_options:
        raise ValueError(f"Different converter performance settings for {binary}")
    if (
        int(info["socModel"]) != 87
        or set(names) != {g["info"]["graphName"] for g in info["graphs"]}
        or not info["buildId"].startswith("v2.48.0.260626")
        or binary.stat().st_size == 0
    ):
        raise ValueError(f"Wrong target or graphs: {binary}")
    for entry in info["graphs"]:
        g = entry["info"]
        seq = names[g["graphName"]]
        for direction, field, tokens in [
            ("in", "graphInputs", 1024 - seq),
            ("out", "graphOutputs", seq),
        ]:
            expect = {}
            for layer in model.layers[part]:
                for kind, bits in zip(
                    ("key", "value"), plan["bits"][layer], strict=True
                ):
                    expect[f"tq_{kind}_{layer}_packed_{direction}"] = (
                        "QNN_DATATYPE_UINT_8",
                        [8, 1, tokens, 16 * bits],
                    )
                    expect[f"tq_{kind}_{layer}_scale_{direction}"] = (
                        "QNN_DATATYPE_FLOAT_16",
                        [8, 1, tokens, 1],
                    )
            actual = {
                t["info"]["name"]: (t["info"]["dataType"], t["info"]["dimensions"])
                for t in g[field]
                if t["info"]["name"].startswith("tq_")
            }
            if actual != expect:
                raise ValueError(
                    f"Packed K/V graph I/O mismatch in {binary} {g['graphName']} {direction}"
                )
    return sha(binary.resolve())


def try_historical(
    model: Model, part: int, name: str, plan: dict, out: Path
) -> Path | None:
    """Accept cached contexts only with identical serialized converted inputs and native package."""
    candidates = list(model.candidates(part, plan))
    if not candidates:
        return None
    info = list(model.parts.values())[part - 1]
    bundle = Path(info["bundle_dir"])
    scratch = out / "equivalence"
    scratch.mkdir(exist_ok=True)
    settings = argparse.Namespace(
        profile=plan["profile"],
        layer_plan=model.run / "plans" / (name + ".json"),
        rotation=None,
        context_length=1024,
        attention_tile=256,
        rotated_attention=True,
        native_decoder_package=model.native,
        quantize_current_kv=True,
        structured_k8_decoder="arithmetic",
    )
    graph_files = []
    for seq in (1, 128):
        graph = graph_name(seq, 1024, part, len(model.parts))
        apply_profile(
            settings,
            bundle / (info["class"] + ".onnx"),
            bundle / (info["class"] + ".encodings"),
            graph,
            seq,
            scratch,
        )
        graph_files.extend([graph + ".onnx", graph + ".encodings"])
    hashes = {rel: sha((scratch / rel).resolve()) for rel in graph_files}
    for source in candidates:
        if all(
            (source / rel).is_file() and sha((source / rel).resolve()) == digest
            for rel, digest in hashes.items()
        ):
            for weights in scratch.glob("*.data"):
                if sha(weights.resolve()) != sha((source / weights.name).resolve()):
                    raise ValueError(f"External weight mismatch: {weights}")
            binary = list(model.parts)[part - 1] + ".bin"
            recorded = {
                row["sha256"]
                for receipt in source.glob("device_push_*.json")
                for row in read(receipt)["bins"]
                if row["name"] == binary
            }
            if recorded != {sha((source / binary).resolve())}:
                raise ValueError(
                    f"Historical device binary checksum mismatch: {binary}"
                )
            publish(
                out / "reuse.json",
                {"source": str(source), "identical_graph_and_encoding_sha256": hashes},
            )
            return source
    return None


def compile_part(model: Model, number: int, plan_name: str) -> None:
    plan = model.plans[plan_name]
    out = model.directory(number, plan)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".build.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = out / "verified_part.json"
        if receipt.exists():
            checked = read(receipt)
            if (
                verify_context(model, number, plan, Path(checked["source"]))
                != checked["binary_sha256"]
            ):
                raise ValueError("Verified partition changed")
            return
        source = None
        part = list(model.parts)[number - 1]
        graphs = {graph_name(seq, 1024, number, len(model.parts)) for seq in (1, 128)}
        for attempt in (out, *sorted(out.glob("attempt_*"), reverse=True)):
            report_path = attempt / "convert_report.json"
            if not report_path.is_file():
                continue
            try:
                previous = read(report_path)
            except json.JSONDecodeError:
                continue
            if (
                previous.get("config_hash") == plan["config_hash"]
                and set(previous.get("parts", {}).get(part, {}).get("graphs", {}))
                == graphs
                and (attempt / (part + ".json")).is_file()
                and (attempt / (part + ".bin")).is_file()
            ):
                source = attempt
                break
        if source is None:
            source = try_historical(model, number, plan_name, plan, out)
            if source is None:
                source = out
                if (out / "worker.log").exists():
                    source = out / f"attempt_{time.time_ns()}"
                    source.mkdir()
                cmd = [
                    sys.executable,
                    "-u",
                    str(HERE / "convert_parts.py"),
                    "--split-dir",
                    str(model.split),
                    "--out",
                    str(source),
                    "--profile",
                    plan["profile"],
                    "--layer-plan",
                    str(model.run / "plans" / (plan_name + ".json")),
                    "--native-decoder-package",
                    str(model.native),
                    "--structured-k8-decoder",
                    "arithmetic",
                    "--sequence-lengths",
                    "1",
                    "128",
                    "--parts",
                    str(number),
                ]
                publish(
                    source / "command.json",
                    {
                        "argv": cmd,
                        "owner_plan_sha256": sha(
                            model.run / "plans" / (plan_name + ".json")
                        ),
                    },
                )
                with (source / "worker.log").open("w") as log:
                    subprocess.run(
                        cmd, stdout=log, stderr=subprocess.STDOUT, check=True
                    )
        binary_hash = verify_context(model, number, plan, source)
        publish(
            receipt,
            {
                "source": str(source),
                "signature": model.signature(number, plan),
                "model": model.run.name,
                "part": number,
                "layers": model.layers[number],
                "binary_sha256": binary_hash,
                "owner_plan": plan_name,
                "split_sha256": sha(model.split / "split_manifest.json"),
            },
        )


def assemble(model: Model, plan_name: str) -> bool:
    plan = model.plans[plan_name]
    destination = model.run / "bundles" / plan_name
    ready = destination / "convert_report.json"
    if ready.is_file():
        if read(ready)["config_hash"] != plan["config_hash"]:
            raise ValueError(f"Different plan already published in {destination}")
        return True
    receipts = [
        model.directory(i, plan) / "verified_part.json" for i in list(model.layers)[1:]
    ]
    if not all(p.is_file() for p in receipts):
        return False
    sources = [model.historical, *(Path(read(p)["source"]) for p in receipts)]
    metadata = copy.deepcopy(model.old)
    keep = {
        "context_buckets",
        "context_length",
        "model",
        "num_parts",
        "split_manifest_sha256",
        "sdk",
        "quantize_current_kv",
        "attention_tile",
        "rotated_attention",
    }
    metadata = {k: v for k, v in metadata.items() if k in keep}
    metadata.update(
        profile=plan["profile"],
        config=plan["config"],
        config_hash=plan["config_hash"],
        native_decoder=read(model.native / "manifest.json"),
        structured_k8_decoder="arithmetic",
        layer_plan=str(model.run / "plans" / (plan_name + ".json")),
        parts={},
        partition_provenance={},
    )
    destination.mkdir(parents=True, exist_ok=True)
    for i, (name, source) in enumerate(zip(model.parts, sources, strict=True), 1):
        record = read(source / "convert_report.json")["parts"][name]
        metadata["parts"][name] = record
        binary = source / (name + ".bin")
        link(binary, destination / binary.name)
        info = model.parts[name]
        weights = Path(info["bundle_dir"]) / (info["class"] + ".data")
        link(weights, destination / weights.name)
        for pattern in (
            name + ".json",
            *(g + ".*" for g in record["graphs"]),
        ):
            for file in source.glob(pattern):
                if file.is_file():
                    link(file, destination / file.name)
        if i == 1:
            if any(entry["surgery"] for entry in record["graphs"].values()):
                raise ValueError("Embedding unexpectedly contains KV ops")
            metadata["partition_provenance"][name] = {
                "source": str(source),
                "binary_sha256": sha(binary.resolve()),
                "layers": [],
            }
        else:
            receipt = read(receipts[i - 2])
            if receipt["signature"] != model.signature(i, plan):
                raise ValueError(f"Wrong partition signature for {name}")
            metadata["partition_provenance"][name] = receipt
    publish(ready, metadata)
    print("READY", str(ready), flush=True)
    return True


def partition_jobs(model: Model) -> dict[tuple[int, str], str]:
    tasks = {}
    for name in sorted(model.plans):
        for number in list(model.layers)[1:]:
            tasks.setdefault((number, model.signature(number, model.plans[name])), name)
    publish(
        model.run / "build_matrix.json",
        {
            "unique_transformer_partitions": len(tasks),
            "embedding_source": str(model.historical),
            "jobs": [
                {"part": i, "signature": sig, "owner_plan": name}
                for (i, sig), name in tasks.items()
            ],
        },
    )
    return tasks


def audit_available(root: Path) -> bool:
    """Check both DLC graphs once per distinct compiled transformer partition."""
    from verify_rotated_attention import verify_graph

    complete = True
    for label in MODELS:
        run = root / label
        matrix = read(run / "build_matrix.json")
        covered = set()
        for bundle in sorted((run / "bundles").glob("*/convert_report.json")):
            metadata = read(bundle)
            for name, receipt in metadata["partition_provenance"].items():
                if not receipt["layers"]:
                    continue
                key = f"part{receipt['part']}_{receipt['signature']}"
                file = run / "audits" / "partitions" / f"{key}.json"
                if key in covered:
                    continue
                if file.exists():
                    record = read(file)
                    if record["binary_sha256"] != receipt["binary_sha256"]:
                        raise ValueError(f"Audited binary changed for {label} {key}")
                else:
                    graphs = {
                        graph: verify_graph(bundle.parent, graph)
                        for graph in metadata["parts"][name]["graphs"]
                    }
                    record = {
                        "binary_sha256": receipt["binary_sha256"],
                        "bundle": str(bundle.parent),
                        "config_hash": metadata["config_hash"],
                        "graphs": graphs,
                    }
                    publish(file, record)
                if len(record["graphs"]) != 2 or any(
                    graph["violations"] or graph["native_decoder_ops"] <= 0
                    for graph in record["graphs"].values()
                ):
                    raise ValueError(f"Compiled DLC graph audit failed in {file}")
                covered.add(key)
        if len(covered) != matrix["unique_transformer_partitions"]:
            complete = False
    return complete


def run(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        failed = []
        pending = {}
        models = []
        for label in MODELS:
            model = Model.load(root, label, args.archive.resolve())
            models.append(model)
            for (number, signature), name in partition_jobs(model).items():
                pending[pool.submit(compile_part, model, number, name)] = (
                    model,
                    name,
                    number,
                    signature,
                )
        for future in as_completed(pending):
            model, name, number, signature = pending[future]
            try:
                future.result()
                print("PART", model.run.name, number, signature, flush=True)
                for other in model.plans:
                    assemble(model, other)
            except Exception as error:
                print("FAILED", model.run.name, name, number, repr(error), flush=True)
                failed.append((model.run.name, name, number, repr(error)))
        if failed:
            raise RuntimeError(f"Failed tasks: {failed}")
        if any(not assemble(model, name) for model in models for name in model.plans):
            raise RuntimeError("A requested bundle remains incomplete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Audit each published unique AR1/AR128 graph.",
    )
    parser.add_argument(
        "--priority",
        nargs=3,
        metavar=("MODEL", "PLAN", "PART"),
        action="append",
        help="Compile a specific shared partition, then publish any complete bundles. "
        "Can be repeated; uses the same per-part lock as the full queue.",
    )
    args = parser.parse_args()
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1" if variable != "OMP_NUM_THREADS" else "2"
    # Lock the coordinator independently of per-part locks to allow safe restarts.
    args.root.mkdir(parents=True, exist_ok=True)
    if args.audit:
        while not audit_available(args.root.resolve()):
            time.sleep(60)
    elif args.priority:
        models = {}
        for label, name, part in args.priority:
            if label not in MODELS:
                parser.error(f"Unknown model {label}")
            if label not in models:
                models[label] = Model.load(
                    args.root.resolve(), label, args.archive.resolve()
                )
            model = models[label]
            number = int(part)
            signature = model.signature(number, model.plans[name])
            compile_part(model, number, partition_jobs(model)[number, signature])
            for candidate in model.plans:
                assemble(model, candidate)
    else:
        with (args.root / ".compiler.lock").open("a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args)
