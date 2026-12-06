# SPDX-License-Identifier: BSD-3-Clause
"""Compile AR128 native codec and calibrated per-layer attention probes for SM8850."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnx
from compare_cross_model_budgets import digest, read, sources
from convert_parts import build_context, run_logged
from cross_model_plans import _freeze_json
from htp_codec_validation import DEFAULT_QNN_PYTHON, DEFAULT_SDK, qairt_env
from local_kv_attention_scores import ARCHIVE
from onnx import TensorProto as T
from onnx import helper

from qai_hub_models.models.templates.llm.turboquant.config import get_profile
from qai_hub_models.models.templates.llm.turboquant.export import (
    Subgraph,
    _rotation_name,
    encode_subgraph,
)
from qai_hub_models.models.templates.llm.turboquant.reference import spec_codebook
from qai_hub_models.models.templates.llm.turboquant.structured_k8 import coefficients


def tensor(name: str, dims: list[int]) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, T.FLOAT, dims)


def model(graph: Subgraph, name: str, inputs: list, outputs: list) -> onnx.ModelProto:
    g = helper.make_graph(
        graph.nodes,
        name,
        inputs,
        outputs,
        initializer=list(graph.initializers.values()),
    )
    m = helper.make_model(
        g,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("turboquant", 1),
        ],
    )
    m.ir_version = 8
    return m


@lru_cache(maxsize=2)
def query_grids(archive: Path, model_id: str) -> dict[int, list[dict]]:
    _, _, split = sources(archive, model_id)
    fp = split.parent / "fp16"
    result = {}
    for f in sorted(fp.glob("prompt_ar128_cl1024_*.onnx")):
        edits = read(f.with_suffix(".kv_edits.json")).get("fp16_attention", [])
        if not edits:
            continue
        graph = onnx.load(f, load_external_data=False).graph
        producers = {o: node for node in graph.node for o in node.output}
        original = {
            e["name"]: e
            for e in read(f.with_suffix(".encodings"))["activation_encodings"]
        }
        for entry in sorted(edits, key=lambda r: (r["layer"], r["head"], r["group"])):
            lhs = producers[entry["qk"]["lhs"]]
            if (
                lhs.op_type != "Cast"
                or helper.get_attribute_value(lhs.attribute[0]) != T.FLOAT16
            ):
                raise ValueError("Unexpected FP16 reference Q boundary")
            encoding = original[lhs.input[0]]
            if encoding["dtype"] != "INT" or encoding["bw"] != 16:
                raise ValueError("Expected 16-bit Q source grid")
            result.setdefault(entry["layer"], []).append(encoding)
    return result


def codec(spec: dict) -> onnx.ModelProto:
    h, k, d, t = spec["query_heads"], 8, 128, 128

    def shape(heads: int) -> list[int]:
        return [heads, 1, t, d]

    graph = Subgraph()

    def node(op: str, inputs: list[str], out: str, **attrs: int) -> str:
        graph.node(op, inputs, [out], **attrs)
        return out

    small, big, v2 = [
        get_profile(n)
        for n in ("k4_v4_scaled", "structured_k8_v4_scaled", "k6_v2_scaled")
    ]
    # Codec consumes just the current AR128 rows. Decoded rows can be cached on the
    # probe host because native decoding depends only on the stored index and scale.
    for out, cfg, kind in (
        ("k4", small, "key"),
        ("k8", big, "key"),
        ("v2", v2, "value"),
        ("v4", small, "value"),
    ):
        part = getattr(cfg, kind)
        prefix = out + "_"
        graph.extend(
            encode_subgraph(
                cfg, part, kind, prefix + "packed", prefix + "norm", (k, 1), t, prefix
            )
        )
        sc = node("Cast", [prefix + "norm"], prefix + "scale16", to=T.FLOAT16)
        vals = coefficients() if out == "k8" else spec_codebook(part, d)
        table = graph.const(
            prefix + "table", vals.astype(np.float16).reshape(1, 1, 1, -1)
        )
        native = "Decode8Structured" if out == "k8" else f"Decode{part.bits}"
        graph.nodes.append(
            helper.make_node(
                native,
                [prefix + "packed", sc, table],
                [prefix + "decoded"],
                domain="turboquant",
                name=prefix + "decoded",
            )
        )
        node("Cast", [prefix + "decoded"], out, to=T.FLOAT)
    q = "q"
    if spec["divisor"] is not None:
        val = graph.const("divisor", np.array(spec["divisor"], np.float32))
        node("Div", ["key", val], "kref")
    else:
        node("MatMul", [q, _rotation_name(graph, small, small.key, True)], "qr")
    paths = ["k4", "k8", "v2", "v4"] + (["kref"] if spec["divisor"] is not None else [])
    onnx_model = model(
        graph,
        "codec",
        ([tensor("q", shape(h))] if spec["divisor"] is None else [])
        + [tensor("key", shape(k)), tensor("value", shape(k))],
        [tensor(n, shape(k)) for n in paths]
        + ([tensor("qr", shape(h))] if spec["divisor"] is None else []),
    )
    for n in ("k4", "k8", "v2", "v4"):
        onnx_model.graph.value_info.append(
            helper.make_tensor_value_info(n + "_decoded", T.FLOAT16, shape(k))
        )
    return onnx_model


def attention(
    spec: dict, physical_padding: bool = False
) -> tuple[onnx.ModelProto, list[dict]]:
    h, k = spec["query_heads"], 8
    graph, enc = Subgraph(), []

    def op(typ: str, ins: list[str], out: str, **attrs: int | list[int]) -> str:
        graph.node(typ, ins, [out], **attrs)
        return out

    def across(src: str, n: int, axis: int) -> list[str]:
        outs = [f"{src}_p{i}" for i in range(n)]
        graph.node("Split", [src], outs, axis=axis)
        return outs

    mask = "attention_mask"
    # This is the deployment mask encoding of [-100, 0] in all three exports.
    enc.append(
        dict(
            name=mask,
            dtype="INT",
            bw=16,
            enc_type="PER_TENSOR",
            is_sym=False,
            offset=[-65535.0],
            scale=[float(np.float32(100 / 65535))],
        )
    )
    if spec["divisor"] is None:
        q = {n: across(n, h, 0) for n in ("q", "qr")}
        query_inputs = [tensor(n, [h, 1, 128, 128]) for n in q]
    else:
        if len(spec["query_grids"]) != h:
            raise ValueError("Missing raw Q grids")
        q = {"q": [], "qr": []}
        query_inputs = []
        cfg = get_profile("k4_v4_scaled")
        kr = _rotation_name(graph, cfg, cfg.key, True)
        divisor = graph.const("q_divisor", np.array(spec["divisor"], np.float32))
        for i, grid in enumerate(spec["query_grids"]):
            src = f"qraw{i}"
            query_inputs.append(tensor(src, [1, 1, 128, 128]))
            enc.append({**grid, "name": src})
            half = op("Cast", [src], src + "_ref16", to=T.FLOAT16)
            q["q"].append(op("Cast", [half], src + "_ref", to=T.FLOAT))
            scaled = op("Div", [src, divisor], src + "_scaled")
            q["qr"].append(op("MatMul", [scaled, kr], src + "_rotated"))
    ks = {n: across(n, k, 0) for n in ("kref", "k4", "k8")}
    vs = {n: across(n, k, 0) for n in ("vref", "v2", "v4")}
    for name, heads in ks.items():
        ks[name] = [op("Transpose", [x], x + "_T", perm=[0, 1, 3, 2]) for x in heads]
    rot = _rotation_name(
        graph, get_profile("k4_v4_scaled"), get_profile("k4_v4_scaled").value, False
    )
    # Keep the four effective QK tiles and the ordered partial AV sums.
    key_tiles = {n: [across(s, 4, 3) for s in ks[n]] for n in ("k4", "k8")}
    value_tiles = {n: [across(s, 4, 2) for s in vs[n]] for n in ("v2", "v4")}

    def crop(src: str, start: int, end: int, axis: int, name: str) -> str:
        return op(
            "Slice",
            [src, graph.shape([start]), graph.shape([end]), graph.shape([axis])],
            name,
        )

    if physical_padding:
        # Archived full models append the current 128 K/V rows to each earlier
        # 256-row tile; QK crops those scores, and AV appends zero probabilities.
        zeros = graph.const(
            "current_probability_zeros", np.zeros((1, 1, 128, 128), np.float32)
        )
        for values, tiles, axis in ((ks, key_tiles, 3), (vs, value_tiles, 2)):
            for key, by_head in tiles.items():
                for kv, four in enumerate(by_head):
                    current = crop(
                        values[key][kv], 896, 1024, axis, f"{key}_{kv}_current"
                    )
                    for tile in range(3):
                        four[tile] = op(
                            "Concat",
                            [four[tile], current],
                            four[tile] + "_with_current",
                            axis=axis,
                        )
    states = {"ref": [], "e42": [], "e44": [], "e82": [], "e84": []}
    for idx in range(h):
        kh = idx // (h // k)
        for name, key, vals in (
            ("ref", "kref", ["vref"]),
            ("k4", "k4", ["v2", "v4"]),
            ("k8", "k8", ["v2", "v4"]),
        ):
            head = f"h{idx}_{name}"
            src = q["q" if name == "ref" else "qr"][idx]
            if name == "ref":
                score = op("MatMul", [src, ks[key][kh]], head + "_score")
            else:
                per_tile = [
                    op("MatMul", [src, t], f"{head}_score{j}")
                    for j, t in enumerate(key_tiles[key][kh])
                ]
                enc.extend({**spec["grids"][idx][0], "name": t} for t in per_tile)
                if physical_padding:
                    for j in range(3):
                        per_tile[j] = crop(
                            per_tile[j], 0, 256, 3, per_tile[j] + "_valid"
                        )
                        enc.append({**spec["grids"][idx][0], "name": per_tile[j]})
                score = op("Concat", per_tile, head + "_score", axis=3)
            masked = op("Add", [score, mask], head + "_masked")
            prob = op("Softmax", [masked], head + "_prob", axis=3)
            for out, entry in zip(
                [score, masked, prob], spec["grids"][idx], strict=True
            ):
                enc.append({**entry, "name": out})
            ph = op("Cast", [prob], head + "_prob16", to=T.FLOAT16)
            pf = op("Cast", [ph], head + "_pf", to=T.FLOAT)
            if name == "ref":
                states["ref"].append(op("MatMul", [pf, vs["vref"][kh]], head + "_out"))
                continue
            tiles = across(pf, 4, 3)
            if physical_padding:
                for j in range(3):
                    tiles[j] = op(
                        "Concat", [tiles[j], zeros], tiles[j] + "_with_current", axis=3
                    )
            for val in vals:
                partial = [
                    op("MatMul", [x, y], f"{head}_{val}_av{j}")
                    for j, (x, y) in enumerate(
                        zip(tiles, value_tiles[val][kh], strict=True)
                    )
                ]
                total = partial[0]
                for j, p in enumerate(partial[1:]):
                    total = op("Add", [total, p], f"{head}_{val}_sum{j}")
                states["e" + name[1] + val[1]].append(
                    op("MatMul", [total, rot], f"{head}_{val}_out")
                )
    for name, parts in states.items():
        op("Concat", parts, name, axis=0)
    inputs = query_inputs
    inputs.extend(tensor(n, [k, 1, 1024, 128]) for n in [*ks, *vs])
    inputs.append(tensor(mask, [1, 1, 128, 1024]))
    return model(
        graph, "attention", inputs, [tensor(n, [h, 1, 128, 128]) for n in states]
    ), enc


def audit_query_io(context_json: Path, original: list[dict], out: Path) -> None:
    info = read(context_json)

    def visit(value: object) -> Iterator[dict]:
        if isinstance(value, dict):
            if "graphInputs" in value:
                yield from (x["info"] for x in value["graphInputs"])
            else:
                for child in value.values():
                    yield from visit(child)
        elif isinstance(value, list):
            for child in value:
                yield from visit(child)

    tensors = {v["name"]: v for v in visit(info) if v["name"].startswith("qraw")}
    rows = []
    for idx, source in enumerate(original):
        current = tensors[f"qraw{idx}"]
        q = current["quantizeParams"]["scaleOffset"]
        if (
            current["dataType"] != "QNN_DATATYPE_UFIXED_POINT_16"
            or current["dimensions"] != [1, 1, 128, 128]
            or q["offset"] != source["offset"][0]
            or not np.isclose(q["scale"], source["scale"][0], rtol=1e-6, atol=0)
        ):
            raise ValueError(
                f"Compiled HTP raw Q differs from original grid: {source} vs {current}"
            )
        rows.append(
            {
                "head": idx,
                "source": source["name"],
                "native_dtype": current["dataType"],
                "scale": q["scale"],
                "offset": q["offset"],
            }
        )
    _freeze_json(out, {"heads": rows, "source": "compiled QNN system context metadata"})


def build(
    root: Path,
    model_id: str,
    layer: int,
    use_codec: bool,
    package: Path,
    physical_padding: bool = False,
) -> None:
    base = root / model_id / "attention"
    name = "codec" if use_codec else f"layer_{layer:02d}"
    dest = base / "graphs" / name
    dest.mkdir(parents=True, exist_ok=True)
    specfile = base / "inputs" / f"layer_{layer:02d}" / "graph.json"
    spec = read(specfile)
    if spec["divisor"] is not None and not use_codec:
        spec["query_grids"] = query_grids(ARCHIVE, model_id)[layer]
        _freeze_json(
            dest / "original_query_grids.json",
            {"model_id": model_id, "layer": layer, "heads": spec["query_grids"]},
        )
    m, entries = (codec(spec), None) if use_codec else attention(spec, physical_padding)
    m.graph.name = name
    onnx_path = dest / f"{name}.onnx"
    source = m.SerializeToString(deterministic=True)
    if onnx_path.exists() and onnx_path.read_bytes() != source:
        raise ValueError(f"Graph source changed: {onnx_path}")
    onnx_path.write_bytes(source)
    if (dest / "identity.json").exists():
        identity = read(dest / "identity.json")
        if (
            (
                use_codec
                and identity.get("native_host_sha256")
                != digest(package / "x86_64-linux-clang/libTurboQuantNative.so")
            )
            or identity["context_sha256"] != digest(dest / f"{name}.bin")
            or identity["onnx_sha256"] != digest(onnx_path)
        ):
            raise ValueError("Invalid cached context")
        if "query_grids" in spec:
            audit_query_io(
                dest / f"{name}.json",
                spec["query_grids"],
                dest / "compiled_query_abi.json",
            )
        return
    sdk, py = DEFAULT_SDK, DEFAULT_QNN_PYTHON
    tools = sdk / "bin/x86_64-linux-clang"
    env = qairt_env(sdk, py)
    if use_codec:
        run_logged(
            [
                str(py),
                str(tools / "qairt-converter"),
                "--input_network",
                str(onnx_path),
                "--op_package_config",
                str(Path(__file__).parent / "native_decoder/Decode4.xml"),
                "--float_bitwidth",
                "16",
                "--output_path",
                str(dest / f"{name}.dlc"),
            ],
            dest / "convert.log",
            env,
        )
    else:
        encoding = dest / f"{name}.encodings"
        encoding.write_text(
            json.dumps(
                dict(version="1.0.0", activation_encodings=entries, param_encodings=[])
            )
        )
        float_dlc = dest / "float" / f"{name}.dlc"
        float_dlc.parent.mkdir(exist_ok=True)
        run_logged(
            [
                str(py),
                str(tools / "qairt-converter"),
                "--input_network",
                str(onnx_path),
                "--quantization_overrides",
                str(encoding),
                "--output_path",
                str(float_dlc),
            ],
            dest / "convert.log",
            env,
        )
        run_logged(
            [
                str(py),
                str(tools / "qairt-quantizer"),
                "--input_dlc",
                str(float_dlc),
                "--output_dlc",
                str(dest / f"{name}.dlc"),
                "--enable_float_fallback",
                "--float_bitwidth",
                "16",
                "--act_bitwidth",
                "16",
                "--bias_bitwidth",
                "32",
            ],
            dest / "quantize.log",
            env,
        )
    args = argparse.Namespace(
        sdk=sdk, native_decoder_package=package if use_codec else None
    )
    build_context(args, [name], name, dest, env)
    if "query_grids" in spec:
        audit_query_io(
            dest / f"{name}.json", spec["query_grids"], dest / "compiled_query_abi.json"
        )
    _freeze_json(
        dest / "identity.json",
        {
            "model_id": model_id,
            "name": name,
            "spec_sha256": digest(specfile),
            "native_host_sha256": digest(
                package / "x86_64-linux-clang/libTurboQuantNative.so"
            )
            if use_codec
            else None,
            "onnx_sha256": digest(onnx_path),
            "context_sha256": digest(dest / f"{name}.bin"),
            "backend": "QnnHtp/SM8850/v81",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--codec", action="store_true")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument(
        "--package", type=Path, default=ARCHIVE / "uniform_k8_baseline_20261020/native"
    )
    p.add_argument("--physical-padding", action="store_true")
    a = p.parse_args()
    build(a.root, a.model, a.layer, a.codec, a.package, a.physical_padding)
