# SPDX-License-Identifier: BSD-3-Clause
"""Collect four-state local KV errors on a Qwen3-4B or 8B FP16-KV trajectory."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
from allocation_offline_model import Attention, Model, rotation, rounded
from compare_cross_model_budgets import digest, read, sources
from cross_model_plans import _freeze_json
from local_kv_attention_scores import ARCHIVE
from model_identity import validate_model
from relative_kv_attention import EPSILON, FourStateAttention
from select_mixed_layers import OPTIONS


def audit_weights(root: Path, archive: Path, model_id: str) -> str:
    """Hash the shared external data once, including embedding and output head."""
    graphs, _, split = sources(archive, model_id)
    fp16 = split.parent / "fp16"
    manifest = read(split / "split_manifest.json")
    if manifest["model_id"] != model_id:
        raise ValueError("Unexpected checkpoint in the split manifest")
    paths = {}
    for i in range(1, len(manifest["parts"]) + 1):
        entry = manifest["parts"][f"part{i}_of_{len(manifest['parts'])}"]
        for name, expected in entry["data_sha256"].items():
            path = (Path(entry["bundle_dir"]) / name).resolve(strict=True)
            if i > 1 and not all(
                path.samefile(directory / name) for directory in (graphs, fp16)
            ):
                raise ValueError(f"Unshared external data: {name}")
            paths[str(path)] = expected
    dest = root / "weight_identity.json"
    identity = {
        "model_id": model_id,
        "split_manifest_sha256": digest(split / "split_manifest.json"),
        "files_sha256": paths,
    }
    # The optional CPU-only preflight completes the hash pass before calibration.
    # mtime+size invalidates a prior audit even when the split manifest is unchanged.
    identity["file_stats"] = {
        name: [Path(name).stat().st_size, Path(name).stat().st_mtime_ns]
        for name in paths
    }
    if not dest.exists() or read(dest) != identity:
        for path, expected in paths.items():
            if digest(Path(path)) != expected:
                raise ValueError(f"Checkpoint weight digest mismatch: {path}")
            print("verified", path, flush=True)
    return _freeze_json(dest, identity)


def half_cast(graph: dict, name: str) -> str:
    node = graph[name]
    if (
        node.op_type != "Cast"
        or onnx.helper.get_attribute_value(node.attribute[0]) != 10
    ):
        raise ValueError(f"Expected FP16 cast at {name}")
    return node.input[0]


def scale_value(graph: dict, name: str) -> float:
    node = graph[name]
    if node.op_type != "Constant":
        raise ValueError(f"Expected a scalar constant for {name}")
    value = onnx.numpy_helper.to_array(
        onnx.helper.get_attribute_value(node.attribute[0])
    )
    if value.size != 1 or float(value.item()) != float(np.float32(np.sqrt(128))):
        raise ValueError(f"Unexpected scale at {name}: {value}")
    return float(value.item())


def graph_specs(fp: Path, tq: Path, dest: Path, architecture: dict) -> list:
    """Join the two exports at the *unscaled* Q/K/V and check GQA/score edges."""
    model = onnx.load(fp, load_external_data=False)
    fp_graph = model.graph
    tq_graph = onnx.load(tq, load_external_data=False).graph
    f = {out: n for n in fp_graph.node for out in n.output}
    t = {out: n for n in tq_graph.node for out in n.output}
    fe, te = [
        {
            a["name"]: a
            for a in read(p.with_suffix(".encodings"))["activation_encodings"]
        }
        for p in (fp, tq)
    ]
    if fe["attention_mask"] != te["attention_mask"] or not np.isclose(
        fe["attention_mask"]["scale"][0] * 65535, 100
    ):
        raise ValueError("Different attention mask or unsupported negative bias")
    attention_heads = architecture["num_attention_heads"]
    kv_heads = architecture["num_key_value_heads"]
    groups = attention_heads // kv_heads
    edits = read(fp.with_suffix(".kv_edits.json"))["fp16_attention"]
    specs, macros, replaced = [], [], set()
    for layer in sorted({x["layer"] for x in edits}):
        heads = sorted(
            (x for x in edits if x["layer"] == layer),
            key=lambda x: (x["head"], x["group"]),
        )
        inputs, outputs, grids = [], [], []
        for h in heads:
            head, group = h["head"], h["group"]
            if (head, group) != divmod(len(inputs), groups):
                raise ValueError(f"Nonconsecutive Q/KV GQA mapping at layer {layer}")
            score, av = h["qk"], h["av"]
            raw_q = half_cast(f, score["lhs"])
            scaled_k = f[score["rhs"]]
            key = f"fp16_attn_{layer}_head{head}_key_cat"
            if scaled_k.op_type != "Div" or scaled_k.input[0] != key:
                raise ValueError(f"FP16 cache division missing in {score['rhs']}")
            divisor = scale_value(f, half_cast(f, scaled_k.input[1]))
            tq_head = f"tq_attn_{layer}_head{head}_q{group}_"
            rotated = t[tq_head + "rotated"]
            scaled_q = t[rotated.input[0]]
            if (
                rotated.op_type != "MatMul"
                or rotated.input[1] != "tq_rotation_t_dense_qr_s42_d128"
                or scaled_q.op_type != "Div"
                or scaled_q.input[0] != raw_q
                or scale_value(t, scaled_q.input[1]) != divisor
                or raw_q not in fe
                or fe[raw_q] != te[raw_q]
                or any(name in te for name in (scaled_q.output[0], rotated.output[0]))
                or any(
                    name in fe
                    for name in (score["lhs"], score["rhs"], av["lhs"], av["output"])
                )
            ):
                raise ValueError(
                    f"FP16 or TQ query/scale precision differs at {layer}/{head}/{group}"
                )
            prob = half_cast(f, av["lhs"])
            masked = f[prob].input[0]
            if (
                list(f[score["output"]].input) != [score["lhs"], score["rhs"]]
                or f[score["output"]].op_type != "MatMul"
                or list(f[score["boundary"]].input) != [score["output"]]
                or f[score["boundary"]].op_type != "Cast"
                or list(f[masked].input) != [score["boundary"], "attention_mask"]
                or f[masked].op_type != "Add"
                or f[prob].op_type != "Softmax"
                or list(f[av["output"]].input) != [av["lhs"], av["rhs"]]
                or f[av["output"]].op_type != "MatMul"
                or av["rhs"] != f"fp16_attn_{layer}_head{head}_value_cat"
            ):
                raise ValueError(f"Unexpected FP16 score or AV graph at layer {layer}")
            prefix = f"tq_attn_{layer}_tile0_head{head}_q{group}_"
            tq_prob = t[prefix + "prob"].input[0]
            grid = [fe[name] for name in (score["boundary"], masked, prob)]
            tq_grid = [
                te[name] for name in (prefix + "score", t[tq_prob].input[0], tq_prob)
            ]
            if any(
                {**x, "name": ""} != {**y, "name": ""}
                for x, y in zip(grid, tq_grid, strict=True)
            ):
                raise ValueError(f"Incomparable score grids at {layer}/{head}/{group}")
            inputs.append(raw_q)
            outputs.append(av["output"])
            grids.append(grid)
        if len(inputs) != attention_heads:
            raise ValueError(f"Missing query heads at {layer}")
        for kind in ("key", "value"):
            name = f"past_{kind}_{layer}_out"
            raw = f[half_cast(f, name)]
            if (
                raw.op_type != "Concat"
                or t[name].op_type != "Concat"
                or list(raw.input) != list(t[name].input)
            ):
                raise ValueError(f"Incomparable current cache producers for {name}")
            inputs.append(name)
        specs.append((layer, inputs, outputs, grids, divisor))
        macros.append(
            onnx.helper.make_node("OfflineAttention", inputs, outputs, layer=layer)
        )
        replaced.update(outputs)
    keep = [n for n in fp_graph.node if not replaced.intersection(n.output)]
    del fp_graph.node[:]
    fp_graph.node.extend(keep + macros)
    dest.write_bytes(model.SerializeToString())
    dest.with_suffix(".encodings").symlink_to(fp.with_suffix(".encodings").resolve())
    for name in {
        e.value
        for ten in fp_graph.initializer
        for e in ten.external_data
        if e.key == "location"
    }:
        (dest.parent / name).symlink_to((fp.parent / name).resolve(strict=True))
    return specs


class ScaledAttention(FourStateAttention):
    """Preserve the K-side FP16 divisor and the TQ Q-side divisor/rotate order."""

    def measure(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> list[torch.Tensor]:
        # The archived FP16 graph casts both pre-QK operands to half, including
        # the divisor. The TQ graph divides the quantized Q grid by an FP32
        # scalar, rounds the Div output, then applies its dense-key rotation.
        groups = q.shape[0] // k.shape[0]
        k_ref = rounded(k / float(np.float16(self.divisor))).repeat_interleave(
            groups, 0
        )
        ref = self.reference_av(rounded(q), k_ref, v.repeat_interleave(groups, 0))
        q_scaled = rounded(q / self.divisor)
        local = self.local_av(q_scaled, k, v)
        if self.check_control:
            rotated = rounded(q_scaled @ rotation(42, self.device).T).unsqueeze(1)
            inputs = [*rotated.split(1), k.unsqueeze(1), v.unsqueeze(1)]
            self.parity = {}
            for kb, vb in OPTIONS:
                out = Attention.__call__(
                    self,
                    inputs,
                    {self.layer} if kb == 8 else set(),
                    {self.layer} if vb == 4 else set(),
                )
                diff = float((local[kb, vb] - torch.cat(out, 0).squeeze(1)).abs().max())
                if diff:
                    raise ValueError(
                        f"Canonical NLL macro mismatch at {self.layer}/{kb}/{vb}: {diff}"
                    )
                self.parity[f"K{kb}/V{vb}"] = diff
            self.check_control = False
        ref64 = ref.double()
        self.statistics = torch.stack(
            [
                ref64.square().sum(),
                *((local[state].double() - ref64).square().sum() for state in OPTIONS),
            ]
        )
        return list(ref.unsqueeze(1).split(1, 0))

    def __call__(
        self,
        tensors: list[torch.Tensor],
        _layers: set[int],
        _v4_layers: set[int] | None = None,
    ) -> list[torch.Tensor]:
        q = torch.cat(tensors[:-2], 0).squeeze(1).float()
        k = tensors[-2].squeeze(1).transpose(1, 2).float()
        v = tensors[-1].squeeze(1).float()
        if (
            q.shape != (self.heads, 1024, 128)
            or k.shape != (self.kv_heads, 1024, 128)
            or v.shape != k.shape
        ):
            raise ValueError(
                f"Unexpected Q/K/V at layer {self.layer}: {q.shape}, {k.shape}, {v.shape}"
            )
        self.calls += 1
        return self.measure(q, k, v)


def identity(
    root: Path, prior: Path, archive: Path, model_id: str
) -> tuple[list[dict], str, list[str], dict]:
    graphs, assets, split = sources(archive, model_id)
    fp = split.parent / "fp16"
    split_manifest = read(split / "split_manifest.json")
    checkpoint = split_manifest["model"]
    validate_model(checkpoint)
    data = read(root / "data_identity.json")
    protocol = read(root / "protocol.json")
    if (
        checkpoint != data["model"]
        or model_id != data["model_id"]
        or model_id != protocol["model_id"]
        or protocol["num_layers"] != checkpoint["architecture"]["num_hidden_layers"]
        or data["protocol_sha256"] != digest(root / "protocol.json")
        or data["data_manifest_sha256"] != digest(prior / "data_manifest.json")
        or tuple(OPTIONS) != ((4, 2), (4, 4), (8, 2), (8, 4))
    ):
        raise ValueError("Unexpected protocol, checkpoint, dataset or state order")
    docs = data["windows"]["calibration"]
    if (
        len(docs) != 8
        or docs != read(prior / "data_manifest.json")["windows"]["calibration"]
    ):
        raise ValueError("Calibration must reuse exactly the original eight documents")
    for doc in docs:
        path = prior / "assets" / doc["file"]
        if path.stat().st_size != 4096 or digest(path) != doc["tokens_sha256"]:
            raise ValueError(f"Corrupt calibration window: {path}")
    n = len(split_manifest["parts"])
    first = split_manifest["parts"][f"part1_of_{n}"]
    embed = Path(first["bundle_dir"]) / (first["class"] + ".onnx")
    if (
        digest(embed) != first["onnx_sha256"]
        or digest(embed.with_suffix(".encodings")) != first["encodings_sha256"]
    ):
        raise ValueError("Embedding graph or encoding digest mismatch")
    model_files = [embed, embed.with_suffix(".encodings"), assets / "assets.json"]
    rope = read(assets / "assets.json")
    if digest(assets / rope["rope"]) != rope["sha256"][rope["rope"]]:
        raise ValueError("Invalid checkpoint RoPE asset")
    model_files.append(assets / rope["rope"])
    names = [f"prompt_ar128_cl1024_{i}_of_{n}.onnx" for i in range(2, n + 1)]
    for name in names:
        for directory in (fp, graphs):
            path = directory / name
            model_files += [
                path,
                path.with_suffix(".encodings"),
                path.with_suffix(".kv_edits.json"),
            ]
    source_dir = Path(__file__).resolve().parent
    code = [
        source_dir / name
        for name in (
            "scaling_kv_attention.py",
            "relative_kv_attention.py",
            "local_kv_attention_scores.py",
            "allocation_offline_model.py",
            "select_mixed_layers.py",
        )
    ]
    sha = _freeze_json(
        root / "relative_scoring_identity.json",
        {
            "model_id": model_id,
            "architecture": checkpoint["architecture"],
            "data_identity_sha256": digest(root / "data_identity.json"),
            "protocol_sha256": digest(root / "protocol.json"),
            "weights_identity_sha256": audit_weights(root, archive, model_id),
            "graph_files_sha256": {str(p): digest(p) for p in model_files},
            "scripts_sha256": {p.name: digest(p) for p in code},
            "source_fp16": str(fp),
            "source_tq": str(graphs),
            "split": str(split),
            "states": OPTIONS,
            "epsilon": EPSILON,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(),
        },
    )
    return docs, sha, names, checkpoint["architecture"]


@torch.inference_mode()
def collect(root: Path, prior: Path, archive: Path, model_id: str) -> None:
    started = time.monotonic()
    docs, sha, names, arch = identity(root, prior, archive, model_id)
    graphs, assets, split = sources(archive, model_id)
    heads, kv_heads = arch["num_attention_heads"], arch["num_key_value_heads"]
    layers = arch["num_hidden_layers"]
    elements = heads * 1024 * arch["head_dim"]
    records = {}
    setup = 0.0
    with TemporaryDirectory(prefix="scaling-kv-calibration-") as folder:
        tmp = Path(folder)
        model = None
        for doc in docs:
            file = doc["file"]
            dest = root / "calibration" / (Path(file).stem + ".json")
            if not dest.exists():
                if model is None:
                    specs = [
                        graph_specs(
                            split.parent / "fp16" / name,
                            graphs / name,
                            tmp / name,
                            arch,
                        )
                        for name in names
                    ]
                    model = Model(
                        tmp,
                        assets,
                        "cuda",
                        split_dir=split,
                        stream_parts=True,
                        stream_weights=True,
                    )
                    macros = []
                    for part, group in zip(model.parts[1:], specs, strict=True):
                        for layer, ins, outs, grids, divisor in group:
                            macro = ScaledAttention(layer, ins, outs, grids, "cpu")
                            macro.calls = 0
                            macro.divisor, macro.heads, macro.kv_heads = (
                                divisor,
                                heads,
                                kv_heads,
                            )
                            macro.parity = {}
                            macro.check_control = layer in (0, layers - 1)
                            part.macros[layer] = macro
                            macros.append(macro)
                    if [m.layer for m in macros] != list(range(layers)):
                        raise ValueError(
                            "FP16 graph does not cover the full checkpoint"
                        )
                    for part in model.parts:
                        part.to("cuda")
                    model.stream_parts = False
                    setup = time.monotonic() - started
                begin = time.monotonic()
                before = [m.calls for m in macros]
                tokens = np.fromfile(prior / "assets" / file, dtype="<i4")
                logits = model.logits(tokens, [])
                if (
                    logits.shape != (1024, arch["vocab_size"])
                    or not torch.isfinite(logits).all().item()
                ):
                    raise ValueError(f"Invalid FP16 reference model logits for {file}")
                del logits
                if [m.calls - old for m, old in zip(macros, before, strict=True)] != [
                    1
                ] * layers:
                    raise ValueError(
                        "Calibration did not visit every layer exactly once"
                    )
                stats = torch.stack([m.statistics for m in macros]).cpu().numpy()
                if (
                    not np.isfinite(stats).all()
                    or (stats[:, 0] <= 0).any()
                    or (stats[:, 1:] < 0).any()
                ):
                    raise ValueError(f"Invalid accumulated error/energy for {file}")
                _freeze_json(
                    dest,
                    {
                        "model_id": model_id,
                        "identity": sha,
                        "file": file,
                        "tokens_sha256": doc["tokens_sha256"],
                        "states": OPTIONS,
                        "reference_passes": 1,
                        "elements_per_layer": elements,
                        "elapsed_s": time.monotonic() - begin,
                        "reference_energy": stats[:, 0].tolist(),
                        "error_sums": stats[:, 1:].tolist(),
                        "canonical_macro_max_abs": {
                            str(m.layer): m.parity
                            for m in macros
                            if m.parity and before[m.layer] == 0
                        },
                    },
                )
            record = read(dest)
            if (
                record["identity"] != sha
                or record["model_id"] != model_id
                or record["file"] != file
                or record["tokens_sha256"] != doc["tokens_sha256"]
                or record["reference_passes"] != 1
                or record["elements_per_layer"] != elements
            ):
                raise ValueError(f"Conflicting calibration result: {dest}")
            records[file] = record
            print(model_id, file, f"{record['elapsed_s']:.2f}s", flush=True)
    sums = np.sum([r["error_sums"] for r in records.values()], axis=0, dtype=np.float64)
    energy = np.sum(
        [r["reference_energy"] for r in records.values()], axis=0, dtype=np.float64
    )
    if (
        sums.shape != (layers, 4)
        or energy.shape != (layers,)
        or not np.isfinite(sums).all()
        or (energy <= 0).any()
    ):
        raise ValueError("Invalid aggregate score grid")
    summary = {
        "model_id": model_id,
        "scoring_identity": sha,
        "states": [list(x) for x in OPTIONS],
        "relative_errors": (sums / (energy[:, None] + EPSILON)).tolist(),
        "reference_energy": energy.tolist(),
        "error_sums": sums.tolist(),
        "epsilon": EPSILON,
        "reference_passes": len(records),
        "elements_per_layer": len(records) * elements,
        "documents_sha256": {
            name: digest(root / "calibration" / (Path(name).stem + ".json"))
            for name in records
        },
    }
    dest = root / "relative_scores.json"
    if dest.exists():
        prior_summary = read(dest)
        if any(prior_summary[k] != val for k, val in summary.items()):
            raise ValueError(f"Archived scores differ: {dest}")
    else:
        summary["timing"] = {
            "setup_s": setup,
            "calibration_forward_s": sum(r["elapsed_s"] for r in records.values()),
            "invocation_wall_s": time.monotonic() - started,
        }
        _freeze_json(dest, summary)
    print("DONE", dest, digest(dest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True, choices=("qwen3_4b", "qwen3_8b"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    collect(args.root, args.prior, args.archive, args.model_id)
