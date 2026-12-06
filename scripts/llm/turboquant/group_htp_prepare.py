# SPDX-License-Identifier: BSD-3-Clause
"""Freeze matched HTP experiment masks and the exact previously scored token windows."""

from __future__ import annotations

import argparse
from itertools import permutations
from pathlib import Path

from compare_cross_model_budgets import digest, read
from cross_model_plans import MODELS, _freeze_json
from model_identity import QWEN_SHAPES
from refinement_data import ARCHIVE, publish

from qai_hub_models.models.templates.llm.turboquant.cache import TurboQuantKVCache
from qai_hub_models.models.templates.llm.turboquant.config import (
    get_profile,
    mixed_kv_allocation_plan,
)

PROTOCOL = Path(__file__).parent / "experiments/group_kv_htp/protocol.json"
MANIFEST_SHA = dict(
    zip(
        MODELS,
        (
            "71525891042a8d2e34c512cb6d12ea90715b0c1ef0c241447e36a64fa6534921",
            "dd602a2599eb29f8b4970deef6f56b8087dcd40aaec9a686ba1bb304a71f10a9",
            "c732dd7587470de578056fd355f8dc169b552201315b3206c6e8972bccfa2553",
        ),
        strict=True,
    )
)


def prepare(root: Path, archive: Path) -> None:
    common = archive / "relative_kv_20261124"
    if (
        digest(common / "data_manifest.json")
        != "db726e9ff1b32bc182e48dfc1e3c6cd6d92cb0f4edc833e768d794cff3b90810"
    ):
        raise ValueError("Unexpected calibration inputs")
    publish(root / "protocol.json", PROTOCOL.read_bytes())
    for model in MODELS:
        run = root / model
        previous = (
            (archive / "group_kv_budget_20261202")
            if model == MODELS[0]
            else archive / "group_kv_scaling_20261204" / model
        )
        if digest(previous / "data_manifest.json") != MANIFEST_SHA[model]:
            raise ValueError(f"GPU experiment data for {model} has changed")
        docs = {
            **read(previous / "data_manifest.json")["windows"],
            "calibration": read(common / "data_manifest.json")["windows"][
                "calibration"
            ],
        }
        if set(docs) != {"calibration", "validation", "test"}:
            raise ValueError(f"Missing or unexpected cohort in {model}")
        seen = set()
        for role, windows in docs.items():
            if len(windows) != 8:
                raise ValueError(f"Invalid cohort size: {model}/{role}")
            source = common if role == "calibration" else previous
            for doc in windows:
                name = doc["file"]
                token_file = source / "assets" / name
                if (
                    Path(name).name != name
                    or token_file.stat().st_size != 4096
                    or digest(token_file) != doc["tokens_sha256"]
                    or doc["document_sha256"] in seen
                ):
                    raise ValueError(f"Bad window or overlapping article: {name}")
                seen.add(doc["document_sha256"])
                publish(run / "assets" / name, token_file.read_bytes())
        _freeze_json(
            run / "data_manifest.json",
            {
                "model_id": model,
                "validation_test_source_sha256": MANIFEST_SHA[model],
                "calibration_source_sha256": digest(common / "data_manifest.json"),
                "windows": docs,
            },
        )
        layers, _, _, heads, dim = QWEN_SHAPES[model]
        prior_plans = read(previous / "plans.json")
        plans = {}
        for h, m in permutations(range(1, 5), 2):
            name = f"H{h}_M{m}"
            groups = [
                [8, 4] if i == h else [4, 4] if i == m else [4, 2] for i in range(1, 5)
            ]
            bits = [s for s in groups for _ in range(layers // 4)]
            plan = mixed_kv_allocation_plan(bits)
            cfg = get_profile(plan["profile"], layer_plan=plan)
            mem = TurboQuantKVCache(cfg, layers, heads, dim, 1024).memory_report(1024)
            old_name = (
                {"H1_M2": "A", "H1_M4": "B"}.get(name) if model == MODELS[0] else name
            )
            if (
                old_name is not None
                and plan["config_hash"] != prior_plans[old_name]["config_hash"]
            ) or mem.allocated_bytes != (30_277_632 if layers == 28 else 38_928_384):
                raise ValueError(
                    f"Previous mask hash or cache allocation mismatch: {model} {name}"
                )
            plans[name] = {
                **plan,
                "plan_id": name,
                "model_id": model,
                "num_layers": layers,
                "group_states": groups,
                "k8_layers": [i for i, (k, _) in enumerate(bits) if k == 8],
                "v4_layers": [i for i, (_, v) in enumerate(bits) if v == 4],
                "key_average_bits": 5,
                "value_average_bits": 3,
                "allocated_cache_bytes": mem.allocated_bytes,
            }
            _freeze_json(run / "plans" / f"{name}.json", plans[name])
        _freeze_json(run / "plans.json", plans)
        print(model, len(plans), "masks;", len(seen), "matched documents", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    args = p.parse_args()
    prepare(args.root.resolve(), args.archive.resolve())
