# SPDX-License-Identifier: BSD-3-Clause
"""Compare V-only replay with the existing Qwen and Llama attention macros on CPU."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

TOOLS = Path(__file__).resolve().parents[4] / "scripts/llm/turboquant"


@pytest.mark.parametrize(
    ("model", "layer", "heads"),
    [
        ("qwen3_4b", 0, 32),  # PU-K8/V4
        ("qwen3_8b", 14, 32),  # K4/V2
        ("llama_v3_2_3b_instruct", 4, 24),  # PU-K8/V4
        ("llama_v3_1_8b_instruct", 13, 32),  # K4/V4
    ],
)
@torch.inference_mode()
def test_frozen_attention_and_decoder_fit(
    model: str, layer: int, heads: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(TOOLS))
    experiment = importlib.import_module("placement_centroid_attention")
    replay = importlib.import_module("allocation_offline_model")
    options = importlib.import_module("select_mixed_layers").OPTIONS
    manifest = json.loads(
        (TOOLS / "experiments/dp_placement_gpu/manifest.json").read_text()
    )
    plan = manifest[model]["plans"]["ctf"]
    bits = plan["bits"][layer]
    k8, v4 = set(plan["k8_layers"]), set(plan["v4_layers"])
    names = [f"q{i}" for i in range(heads)]
    labels = [f"av{i}" for i in range(heads)]
    grids = [
        [
            {"bw": 16, "dtype": "INT", "scale": [s * (1 + h / 1000)], "offset": [o]}
            for s, o in (
                (0.005, -32768),
                (0.0005, -32768),
                (0.002, -55000),
                (1 / 65535, 0),
            )
        ]
        for h in range(heads)
    ]
    rng = torch.Generator().manual_seed(42 + layer)
    q = torch.randn(heads, 1, 1024, 128, generator=rng)
    key = torch.randn(8, 1, 128, 1024, generator=rng).half()
    value = torch.randn(8, 1, 1024, 128, generator=rng).half()
    inputs = [*q.split(1), key, value]
    divisor = float(np.float32(128**0.5))
    if model.startswith("qwen"):
        scaling = importlib.import_module("scaling_kv_attention")
        base = scaling.ScaledAttention(
            layer, [*names, "k", "v"], labels, [g[1:] for g in grids], "cpu"
        )
        base.divisor, base.heads, base.kv_heads = divisor, heads, 8
        base.check_control, base.calls = False, 0
        # The historical TQ graph divides and rotates each Q before the NLL
        # macro. Its initializer preserves more precision than local scoring.
        matrix = replay.DenseQRRotation(42, 128).matrix().T.astype(np.float32).copy()
        rotation = torch.from_numpy(matrix)
        assert not torch.equal(rotation, replay.rotation(42, "cpu").T)
        rotated = [
            replay.rounded(replay.rounded(x / torch.tensor(divisor)) @ rotation)
            for x in q.split(1)
        ]
        nll_inputs = [*rotated, key.transpose(2, 3).float(), value.float()]
        original = replay.Attention.__call__(base, nll_inputs, k8, v4)
    else:
        llama = importlib.import_module("llama_radius_model")
        base = llama.LlamaAttention(
            layer,
            [*names, "k", "v"],
            labels,
            grids,
            "cpu",
            divisor=divisor,
            mask_min=-50.0,
            graph=tmp_path,
        )
        nll_inputs = inputs
        original = llama.SelectedAttention(base, check=False)(inputs, k8, v4)
    expected = torch.cat(original)
    ref = torch.cat(base(inputs, k8, v4))
    energy, sse = base.statistics[[0, 1 + options.index(tuple(bits))]]
    decoder = experiment.DecoderExperiment(base, bits, model.startswith("qwen"))
    assert torch.equal(torch.cat(decoder(nll_inputs, k8, v4)), expected)
    with pytest.raises(ValueError, match="Placement changed"):
        decoder(inputs, k8 ^ {layer}, v4)

    decoder.mode = "fit"
    assert torch.equal(torch.cat(decoder(inputs, k8, v4)), ref)
    baseline = torch.stack((torch.zeros_like(energy), energy, sse))
    torch.testing.assert_close(decoder.stats[-1], baseline, atol=0, rtol=1e-12)
    fitted = decoder.solve()
    for method in ("layer", "head"):
        lut = decoder.luts[method]
        assert lut.dtype == torch.float16
        assert torch.equal(lut, -lut.flip(-1))
        assert (lut.diff() > 0).all()
        assert lut.tolist() == fitted[method]
    decoder.mode = "local"
    assert torch.equal(torch.cat(decoder(inputs, k8, v4)), ref)
    torch.testing.assert_close(decoder.stats[-1][:3], baseline, atol=0, rtol=1e-12)

    # Replace just one decoder table. Only its own GQA group may change,
    # and going back to the shared table must reproduce the original output.
    head_luts = decoder.luts["baseline"].repeat(8, 1)
    head_luts[3] = decoder.luts["head"][3]
    decoder.luts["head"] = head_luts
    decoder.mode = "head"
    tuned = torch.cat(decoder(nll_inputs, k8, v4))
    changed = (expected != tuned).flatten(1).any(1)
    assert torch.equal(changed, torch.arange(heads) // (heads // 8) == 3)
    decoder.mode = "baseline"
    assert torch.equal(torch.cat(decoder(nll_inputs, k8, v4)), expected)
