# SPDX-License-Identifier: BSD-3-Clause
"""Check the FP16-KV AV replay against the exported attention operators in ORT."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

# Set before scoring. Allow different FP16 matmul reductions across backends.
REL_FROBENIUS_LIMIT = 1e-3
ABSOLUTE_FLOOR = 2e-3
ABSOLUTE_SCALE = 2e-3


def _quantize_node_output(
    name: str,
    source: str,
    grid: dict,
    nodes: list[onnx.NodeProto],
    initializers: list[onnx.TensorProto],
) -> None:
    """Insert the actual per-tensor AIMET activation grid at its exported boundary."""
    if grid["dtype"] != "INT" or len(grid["scale"]) != 1 or len(grid["offset"]) != 1:
        raise ValueError(f"Unsupported attention encoding for {name}: {grid}")
    prefix = name + "__parity_"
    for key, value in (
        ("scale", grid["scale"][0]),
        ("offset", grid["offset"][0]),
        ("lo", 0.0),
        ("hi", (1 << grid["bw"]) - 1),
    ):
        initializers.append(
            numpy_helper.from_array(np.array(value, np.float32), prefix + key)
        )
    for op, inputs, target in (
        ("Div", [source, prefix + "scale"], prefix + "scaled"),
        ("Sub", [prefix + "scaled", prefix + "offset"], prefix + "shift"),
        ("Round", [prefix + "shift"], prefix + "round"),
        ("Clip", [prefix + "round", prefix + "lo", prefix + "hi"], prefix + "clip"),
        ("Add", [prefix + "clip", prefix + "offset"], prefix + "int"),
        ("Mul", [prefix + "int", prefix + "scale"], name),
    ):
        nodes.append(helper.make_node(op, inputs, [target]))


def graph_cut(
    fp: Path, layer: int, heads: int, kv_heads: int, dim: int
) -> tuple[onnx.ModelProto, list[str], str]:
    """Keep the original slice/concat/scale, score, mask, softmax and AV nodes."""
    source = onnx.load(fp, load_external_data=False)
    edits = json.loads(fp.with_suffix(".kv_edits.json").read_text())["fp16_attention"]
    entries = sorted(
        (row for row in edits if row["layer"] == layer),
        key=lambda r: (r["head"], r["group"]),
    )
    groups = heads // kv_heads
    if heads % kv_heads or [(x["head"], x["group"]) for x in entries] != [
        divmod(i, groups) for i in range(heads)
    ]:
        raise ValueError(f"Unexpected GQA mapping for layer {layer}")
    by_output = {o: n for n in source.graph.node for o in n.output}
    grids = {
        x["name"]: x
        for x in json.loads(fp.with_suffix(".encodings").read_text())[
            "activation_encodings"
        ]
    }
    mask_grid = grids["attention_mask"]
    queries = [by_output[e["qk"]["lhs"]].input[0] for e in entries]
    if len(set(queries)) != heads:
        raise ValueError("Expected a separate query tap per head")
    value_info = helper.make_tensor_value_info
    sources = [value_info(q, TensorProto.FLOAT, [1, 1, 128, dim]) for q in queries]
    for suffix, length in (("in", 896), ("out", 128)):
        sources.extend(
            [
                value_info(
                    f"past_key_{layer}_{suffix}",
                    TensorProto.FLOAT16,
                    [kv_heads, 1, dim, length],
                ),
                value_info(
                    f"past_value_{layer}_{suffix}",
                    TensorProto.FLOAT16,
                    [kv_heads, 1, length, dim],
                ),
            ]
        )
    mask_input = "parity_mask_before_grid"
    sources.append(value_info(mask_input, TensorProto.FLOAT, [1, 1, 128, 1024]))
    outputs = [
        value_info(e["av"]["output"], TensorProto.FLOAT16, [1, 1, 128, dim])
        for e in entries
    ]
    stops = {v.name for v in sources} | {"attention_mask"}
    needed = {v.name for v in outputs}
    kept = []
    for n in reversed(source.graph.node):
        if (set(n.output) & needed) - stops:
            kept.append(n)
            needed.update(v for v in n.input if v)
    init = [copy.deepcopy(t) for t in source.graph.initializer if t.name in needed]
    for t in init:
        if t.external_data:
            onnx.external_data_helper.load_external_data_for_tensor(t, str(fp.parent))
            t.ClearField("external_data")
            t.data_location = TensorProto.DEFAULT
    nodes = []
    _quantize_node_output("attention_mask", mask_input, mask_grid, nodes, init)
    for original in reversed(kept):
        n = copy.deepcopy(original)
        nodes.append(n)
        for i, name in enumerate(original.output):
            if name in grids:
                n.output[i] = name + "__parity_pre_grid"
                _quantize_node_output(name, n.output[i], grids[name], nodes, init)
    model = helper.make_model(
        helper.make_graph(nodes, "reference_av", sources, outputs, init),
        opset_imports=source.opset_import,
        ir_version=source.ir_version,
    )
    onnx.checker.check_model(model)
    return model, queries, mask_input


def verify_layer(
    fp: Path,
    layer: int,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ref: torch.Tensor,
    *,
    mask_min: float = -50.0,
) -> dict:
    """Replay eight actual padded AR128 requests using previous and current FP16 KV."""
    heads, length, dim = q.shape
    kv_heads = k.shape[0]
    if (
        length != 1024
        or dim != 128
        or v.shape != k.shape
        or tuple(ref.shape) != tuple(q.shape)
    ):
        raise ValueError("Unexpected Q/K/V or reference layout")
    model, names, mask_input = graph_cut(fp, layer, heads, kv_heads, dim)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    # An independent CPU runtime runs this short control, the quality study uses CUDA.
    sess = ort.InferenceSession(
        model.SerializeToString(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    q32 = q.detach().float().cpu().numpy()
    k16 = k.detach().half().cpu().numpy()
    v16 = v.detach().half().cpu().numpy()
    ref64 = ref.detach().double().cpu().numpy()
    ref_norm = max_abs = error_norm = max_ref = 0.0
    past_key = np.zeros((kv_heads, 1, dim, 896), np.float16)
    past_value = np.zeros((kv_heads, 1, 896, dim), np.float16)
    for start in range(0, 1024, 128):
        end = start + 128
        pad = 1024 - end
        if start:
            past_key[:, :, :, pad:] = k16[:, :start].transpose(0, 2, 1)[:, None]
            past_value[:, :, pad:] = v16[:, None, :start, :]
        allowed = (np.arange(1024)[None, :] >= pad) & (
            np.arange(1024)[None, :] <= np.arange(896, 1024)[:, None]
        )
        feeds = {name: q32[i : i + 1, None, start:end] for i, name in enumerate(names)}
        feeds.update(
            {
                f"past_key_{layer}_in": past_key,
                f"past_value_{layer}_in": past_value,
                f"past_key_{layer}_out": k16[:, None, start:end].transpose(0, 1, 3, 2),
                f"past_value_{layer}_out": v16[:, None, start:end],
                mask_input: np.where(allowed, 0.0, mask_min).astype(np.float32)[
                    None, None
                ],
            }
        )
        observed = np.concatenate(sess.run(None, feeds), axis=0)[:, 0].astype(
            np.float64
        )
        diff = ref64[:, start:end] - observed
        if not np.isfinite(diff).all():
            raise ValueError("Nonfinite independent parity output")
        error_norm += np.sum(diff * diff)
        ref_norm += np.sum(observed * observed)
        max_abs = max(max_abs, float(np.abs(diff).max()))
        max_ref = max(max_ref, float(np.abs(observed).max()))
    if ref_norm <= 0:
        raise ValueError("Zero reference energy")
    rel = float(np.sqrt(error_norm / ref_norm))
    tol = ABSOLUTE_FLOOR + ABSOLUTE_SCALE * max_ref
    metrics = {
        "layer": layer,
        "backend": "ONNX Runtime CPU, graph operators with AIMET activation grids",
        "observed_elements": heads * length * dim,
        "max_abs": max_abs,
        "max_abs_limit": tol,
        "max_abs_graph_reference": max_ref,
        "relative_frobenius": rel,
        "relative_frobenius_limit": REL_FROBENIUS_LIMIT,
        "passed": max_abs <= tol and rel <= REL_FROBENIUS_LIMIT,
    }
    if not metrics["passed"]:
        raise ValueError(f"FP16 attention graph/replay check failed: {metrics}")
    return metrics
