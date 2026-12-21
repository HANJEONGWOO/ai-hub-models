# SPDX-License-Identifier: BSD-3-Clause
"""Measure four KV precisions on the unperturbed W4A16 Llama FP16-KV trajectory."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
from allocation_offline_model import Model, Part, rotation, rounded, tables
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from refinement_data import publish
from relative_kv_attention import EPSILON, FourStateAttention
from select_mixed_layers import OPTIONS

from qai_hub_models.models.templates.llm.turboquant import fp16_attention, structured_k8
from qai_hub_models.models.templates.llm.turboquant.config import get_profile
from qai_hub_models.models.templates.llm.turboquant.graph_surgery import (
    _GraphIndex,
    apply_kv_profile,
)
from qai_hub_models.models.templates.llm.turboquant.tiled_attention import _constant

SHAPES = {
    "llama_v3_2_3b_instruct": (28, 24, 8, 128),
    "llama_v3_1_8b_instruct": (32, 32, 8, 128),
}
CONTEXT, AR = 1024, 128


class LlamaAttention(FourStateAttention):
    """Keep Llama's separately calibrated raw QK and post-division score grids."""

    def __init__(
        self,
        layer: int,
        inputs: list[str],
        outputs: list[str],
        entries: list[list[dict]],
        device: str,
        *,
        divisor: float,
        mask_min: float,
        graph: Path,
    ) -> None:
        # Base stages 0/1/2 are scaled scores, masked scores and probabilities.
        super().__init__(layer, inputs, outputs, [r[1:] for r in entries], device)
        raw = [r[0] for r in entries]
        self.grids.append(
            tuple(
                torch.tensor(
                    [e[key][0] for e in raw], dtype=torch.float32, device=device
                )[:, None, None]
                for key in ("scale", "offset")
            )
        )
        self.divisor, self.mask_min, self.graph = divisor, mask_min, graph
        self.check = False
        self.calls = 0
        self.parity = {}

    def probabilities(
        self, q: torch.Tensor, key: torch.Tensor, start: int, end: int
    ) -> torch.Tensor:
        # FP16 MatMul IO and the original calibrated Div occur in this order.
        products = self.affine(
            rounded(q[:, start:end] @ key[:, :end].transpose(1, 2)), 3
        )
        scores = self.affine(products / self.divisor, 0)
        pos = torch.arange(end, device=q.device)
        mask = torch.where(pos[None, :] <= pos[start:end, None], 0.0, self.mask_min)
        masked = self.affine(scores + mask, 1)
        if end < CONTEXT:
            pad = masked.new_full((*masked.shape[:2], CONTEXT - end), self.mask_min)
            masked = torch.cat((self.affine(pad, 1), masked), -1)
        return rounded(self.affine(torch.softmax(masked, -1), 2))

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
            q.shape != (len(self.outputs), CONTEXT, 128)
            or k.shape != (8, CONTEXT, 128)
            or v.shape != k.shape
        ):
            raise ValueError(
                f"Unexpected Q/K/V at Llama layer {self.layer}: {q.shape}, {k.shape}, {v.shape}"
            )
        groups = q.shape[0] // k.shape[0]
        ref = self.reference_av(
            rounded(q), k.repeat_interleave(groups, 0), v.repeat_interleave(groups, 0)
        )
        if self.check:
            from llama_kv_parity import verify_layer

            self.parity = verify_layer(self.graph, self.layer, q, k, v, ref)
            self.check = False
        outputs = self.local_av(rounded(q), k, v)
        target = ref.double()
        self.statistics = torch.stack(
            [
                target.square().sum(),
                *((outputs[s].double() - target).square().sum() for s in OPTIONS),
            ]
        )
        self.calls += 1
        return list(ref.unsqueeze(1).split(1, 0))


def link_weights(graph: onnx.GraphProto, bundle: Path, destination: Path) -> None:
    for name in {
        e.value
        for tensor in graph.initializer
        for e in tensor.external_data
        if e.key == "location"
    }:
        path = (bundle / name).resolve(strict=True)
        link = destination / name
        if not link.exists():
            link.symlink_to(path)
        if not link.samefile(path):
            raise ValueError(f"External weight collision: {link}")


def graph_part(source: Path, root: Path, tmp: Path, heads: int) -> tuple[Path, list]:
    """Retain a real, unmodified FP16-KV graph for independent GPU parity taps."""
    model = onnx.load(source, load_external_data=False)
    if not any(i.name.startswith("past_key_") for i in model.graph.input):
        return source, []
    config = get_profile("baseline_fp16_kv_fp16_attn")
    edited = fp16_attention.use_fp16_kv_attention(
        apply_kv_profile(
            model, read(source.with_suffix(".encodings")), config, AR, CONTEXT
        ),
        config,
        allow_score_divisor=True,
    )
    fp = root / "fp16" / source.stem / source.name
    publish(fp, edited.model.SerializeToString())
    _freeze_json(fp.with_suffix(".encodings"), edited.encodings)
    _freeze_json(fp.with_suffix(".kv_edits.json"), edited.report())
    graph = edited.model.graph
    link_weights(graph, source.parent, fp.parent)
    index = _GraphIndex(graph)
    producer = index.producer
    acts = {r["name"]: r for r in edited.encodings["activation_encodings"]}
    mask = acts["attention_mask"]
    if (
        mask["bw"] != 16
        or mask["dtype"] != "INT"
        or mask["offset"] != [-65535]
        or not np.isclose(mask["scale"][0] * 65535, 50)
    ):
        raise ValueError(f"Unexpected Llama causal-mask encoding: {mask}")
    mask_min = float(np.float32(mask["offset"][0]) * np.float32(mask["scale"][0]))
    macros, replacements, removed = [], [], set()
    for layer in sorted({r["layer"] for r in edited.fp16_attention}):
        inputs, outputs, entries = [], [], []
        group_size = heads // 8
        rows = sorted(
            (r for r in edited.fp16_attention if r["layer"] == layer),
            key=lambda r: (r["head"], r["group"]),
        )
        for head, row in enumerate(rows):
            kh, group = divmod(head, group_size)
            if (row["head"], row["group"]) != (kh, group):
                raise ValueError(f"Llama GQA mapping differs at {layer}/{head}")
            qk, av = row["qk"], row["av"]
            query = producer[qk["lhs"]]
            prob = producer[av["lhs"]].input[0]
            softmax = producer[prob]
            masked = softmax.input[0]
            add = producer[masked]
            div = producer[add.input[0]]
            if (
                query.op_type != "Cast"
                or qk["rhs"] != f"fp16_attn_{layer}_head{kh}_key_cat"
                or av["rhs"] != f"fp16_attn_{layer}_head{kh}_value_cat"
                or div.op_type != "Div"
                or div.input[0] != qk["boundary"]
                or add.op_type != "Add"
                or add.input[1] != "attention_mask"
                or softmax.op_type != "Softmax"
            ):
                raise ValueError(f"Unrecognized Llama score path at {layer}/{head}")
            divisor = float(_constant(edited.model, index, div.input[1]).item())
            if divisor != float(np.float32(np.sqrt(128))):
                raise ValueError(f"Unexpected QK scaling at {layer}/{head}: {divisor}")
            grids = [acts[n] for n in (qk["boundary"], div.output[0], masked, prob)]
            if any(
                r["bw"] != 16
                or r["dtype"] != "INT"
                or len(r["scale"]) != 1
                or len(r["offset"]) != 1
                for r in grids
            ):
                raise ValueError(f"Unexpected attention grid at {layer}/{head}")
            inputs.append(query.input[0])
            outputs.append(av["output"])
            entries.append(grids)
        if len(inputs) != heads:
            raise ValueError(f"Incomplete Llama attention layer {layer}")
        inputs += [f"past_key_{layer}_out", f"past_value_{layer}_out"]
        macros.append(
            LlamaAttention(
                layer,
                inputs,
                outputs,
                entries,
                "cpu",
                divisor=divisor,
                mask_min=mask_min,
                graph=fp,
            )
        )
        replacements.append(
            onnx.helper.make_node("OfflineAttention", inputs, outputs, layer=layer)
        )
        removed.update(outputs)
    kept = [n for n in graph.node if not removed.intersection(n.output)]
    del graph.node[:]
    graph.node.extend(kept + replacements)
    dest = tmp / source.stem / source.name
    dest.parent.mkdir(parents=True)
    dest.write_bytes(edited.model.SerializeToString())
    dest.with_suffix(".encodings").symlink_to(fp.with_suffix(".encodings"))
    link_weights(graph, source.parent, dest.parent)
    return dest, macros


def inputs(root: Path, model_id: str) -> tuple[dict, Path, list[Path], list[dict]]:
    manifest_path = root / "split" / "split_manifest.json"
    split = read(manifest_path)
    data = read(root / "data_manifest.json")
    identity = split["model"]
    arch = identity["architecture"]
    shape = tuple(
        arch[k]
        for k in (
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
        )
    )
    if (
        shape != SHAPES[model_id]
        or split["model_id"] != model_id
        or identity["model_id"] != model_id
        or data["model_id"] != model_id
        or arch["model_type"] != "llama"
    ):
        raise ValueError(f"Unexpected model identity at {manifest_path}")
    source_config = Path(split["resolved_checkpoint"]) / "config.json"
    if digest(source_config) != identity["config_tokenizer_sha256"]["config.json"]:
        raise ValueError("Checkpoint config changed")
    paths = []
    for number in range(1, len(split["parts"]) + 1):
        part = split["parts"][f"part{number}_of_{len(split['parts'])}"]
        directory = Path(part["bundle_dir"])
        fp = directory / (part["class"] + ".onnx")
        if (
            not directory.name.endswith("_w4a16.aimet")
            or digest(fp) != part["onnx_sha256"]
            or digest(fp.with_suffix(".encodings")) != part["encodings_sha256"]
        ):
            raise ValueError(f"Split or precision mismatch in {fp}")
        if not part["data_sha256"] or any(
            digest(directory / name) != expected
            for name, expected in part["data_sha256"].items()
        ):
            raise ValueError(f"External weight mismatch in {fp}")
        paths.append(fp)
    docs = data["windows"]["calibration"]
    if len(docs) != 8 or len({d["tokens_sha256"] for d in docs}) != 8:
        raise ValueError("Expected eight distinct calibration windows")
    for d in docs:
        file = root / "assets" / d["file"]
        if file.stat().st_size != 4096 or digest(file) != d["tokens_sha256"]:
            raise ValueError(f"Invalid Llama calibration tokens in {file}")
    return arch, source_config, paths, docs


class LlamaReplay(Model):
    def __init__(self, parts: list[Part], rope: torch.Tensor) -> None:
        self.parts, self.rope = parts, rope
        self.device, self.stream_parts = "cuda", False


@torch.inference_mode()
def collect(root: Path, model_id: str, pilot_only: bool) -> None:
    import transformers
    from transformers import LlamaConfig

    from qai_hub_models.models.templates.llama3.model import RopeEmbedding

    arch, config_file, paths, docs = inputs(root, model_id)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rope = RopeEmbedding(128, CONTEXT, LlamaConfig.from_pretrained(config_file.parent))
    angles = torch.stack((rope.cos, rope.sin)).reshape(2, CONTEXT, 64).float()
    source = Path(__file__).resolve().parent
    codec_dir = Path(fp16_attention.__file__).parent
    scripts = [
        __file__,
        source / "allocation_offline_model.py",
        source / "relative_kv_attention.py",
        source / "local_kv_attention_scores.py",
        source / "llama_kv_parity.py",
        codec_dir / "graph_surgery.py",
        codec_dir / "tiled_attention.py",
        codec_dir / "fp16_attention.py",
        codec_dir / "structured_k8.py",
    ]
    constants = {f"rotation_{seed}": rotation(seed, "cpu") for seed in (42, 542)}
    for bits in (2, 4):
        for name, values in zip(
            ("centroids", "norm_centroids", "boundaries"),
            tables(bits, "cpu"),
            strict=True,
        ):
            constants[f"lm{bits}_{name}"] = values
    experiment = {
        "model_id": model_id,
        "architecture": arch,
        "states": OPTIONS,
        "epsilon": EPSILON,
        "split_manifest_sha256": digest(root / "split/split_manifest.json"),
        "data_manifest_sha256": digest(root / "data_manifest.json"),
        "scripts_sha256": {Path(p).name: digest(Path(p)) for p in scripts},
        "fp16_codec_constants_sha256": {
            name: hashlib.sha256(values.half().numpy().tobytes()).hexdigest()
            for name, values in constants.items()
        },
        "structured_k8": structured_k8.metadata(),
        "rope_sha256": hashlib.sha256(angles.numpy().tobytes()).hexdigest(),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "context": CONTEXT,
        "chunk": AR,
        "tile": 256,
        "k_seed": 42,
        "v_seed": 542,
    }
    sha = _freeze_json(root / "relative_scoring_identity.json", experiment)
    layers, heads, _, dim = SHAPES[model_id]
    selected = {0, layers // 2, layers - 1}
    partials = []
    with TemporaryDirectory(prefix="llama-kv-") as tmp:
        model = None
        macros = []
        for j, doc in enumerate(docs[:1] if pilot_only else docs):
            dst = root / "calibration" / (Path(doc["file"]).stem + ".json")
            if not dst.exists():
                if model is None:
                    parts = []
                    for src in paths:
                        graph, module = graph_part(src, root, Path(tmp), heads)
                        part = Part(graph, "cpu", stream_weights=True)
                        part.macros = {m.layer: m for m in module}
                        part.to("cuda")
                        parts.append(part)
                        macros.extend(module)
                    if [m.layer for m in macros] != list(range(layers)):
                        raise ValueError(
                            "Missing or unordered decoder layers in split export"
                        )
                    model = LlamaReplay(parts, angles.cuda())
                for macro in macros:
                    macro.check = j == 0 and macro.layer in selected
                start = time.monotonic()
                calls = [m.calls for m in macros]
                tokens = np.fromfile(root / "assets" / doc["file"], dtype="<i4")
                logits = model.logits(tokens, [])
                if (
                    logits.shape != (CONTEXT, arch["vocab_size"])
                    or not torch.isfinite(logits).all()
                    or [m.calls - n for m, n in zip(macros, calls, strict=True)]
                    != [1] * layers
                ):
                    raise ValueError("Invalid W4A16 reference trajectory")
                del logits
                stats = torch.stack([m.statistics for m in macros]).cpu().numpy()
                if (
                    not np.isfinite(stats).all()
                    or np.any(stats[:, 0] <= 0)
                    or np.any(stats[:, 1:] < 0)
                ):
                    raise ValueError("Invalid FP64 error or reference energy")
                if j == 0:
                    _freeze_json(
                        root / "pilot.json",
                        {
                            "model_id": model_id,
                            "identity": sha,
                            "tokens_sha256": doc["tokens_sha256"],
                            "layers": {
                                str(m.layer): m.parity
                                for m in macros
                                if m.layer in selected
                            },
                        },
                    )
                _freeze_json(
                    dst,
                    {
                        "model_id": model_id,
                        "identity": sha,
                        "file": doc["file"],
                        "tokens_sha256": doc["tokens_sha256"],
                        "states": OPTIONS,
                        "elements_per_layer": heads * CONTEXT * dim,
                        "reference_energy": stats[:, 0].tolist(),
                        "error_sums": stats[:, 1:].tolist(),
                        "reference_passes": 1,
                        "elapsed_s": time.monotonic() - start,
                    },
                )
            r = read(dst)
            if (
                r["identity"] != sha
                or r["file"] != doc["file"]
                or r["tokens_sha256"] != doc["tokens_sha256"]
                or r["reference_passes"] != 1
                or r["states"] != [list(x) for x in OPTIONS]
            ):
                raise ValueError(f"Incompatible prior calibration record: {dst}")
            if j == 0:
                probe = read(root / "pilot.json")
                if (
                    probe["identity"] != sha
                    or probe["tokens_sha256"] != doc["tokens_sha256"]
                    or set(probe["layers"]) != {str(i) for i in selected}
                    or not all(result["passed"] for result in probe["layers"].values())
                ):
                    raise ValueError("Invalid pilot reference evidence")
            partials.append(r)
            print(model_id, doc["file"], "completed", flush=True)
    if pilot_only:
        return
    energy = np.sum([r["reference_energy"] for r in partials], axis=0, dtype=np.float64)
    sse = np.sum([r["error_sums"] for r in partials], axis=0, dtype=np.float64)
    if (
        energy.shape != (layers,)
        or sse.shape != (layers, 4)
        or not np.all(np.isfinite(sse))
        or np.any(sse < 0)
        or not np.all(np.isfinite(energy))
        or np.any(energy <= 0)
    ):
        raise ValueError("Invalid accumulated attention errors")
    _freeze_json(
        root / "relative_scores.json",
        {
            "model_id": model_id,
            "scoring_identity": sha,
            "states": OPTIONS,
            "epsilon": EPSILON,
            "reference_energy": energy.tolist(),
            "error_sums": sse.tolist(),
            "relative_errors": (sse / (energy[:, None] + EPSILON)).tolist(),
            "reference_passes": len(partials),
            "elements_per_layer": heads * CONTEXT * dim * len(partials),
            "pilot_sha256": digest(root / "pilot.json"),
            "documents_sha256": {
                r["file"]: digest(
                    root / "calibration" / (Path(r["file"]).stem + ".json")
                )
                for r in partials
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Shared study root")
    p.add_argument("--model-id", choices=tuple(SHAPES), required=True)
    p.add_argument("--pilot-only", action="store_true")
    args = p.parse_args()
    directory = args.root.resolve() / args.model_id
    with (directory / ".attention.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(directory, args.model_id, args.pilot_only)
