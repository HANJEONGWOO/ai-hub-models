# SPDX-License-Identifier: BSD-3-Clause
"""Score five K5/V3 neighbors and two controls with identical Llama token windows."""

from __future__ import annotations

import argparse
import fcntl
import math
from pathlib import Path

import numpy as np
import torch
import transformers
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from llama_kv_attention import CONTEXT, SHAPES, LlamaReplay
from llama_radius_model import load_model, reference_identity
from report_local_kv_scores import export_csv

from qai_hub_models.models.templates.llm.turboquant.config import (
    mixed_kv_allocation_plan,
)

SCRIPTS = Path(__file__).resolve().parent
REPORT = SCRIPTS / "experiments/llama_radius_gpu"
PRIOR = SCRIPTS / "experiments/llama_kv_attention_gpu"
DELTAS = {"minus2": -2, "minus1": -1, "fixed": 0, "plus1": 1, "plus2": 2}
CONTROLS = ("early", "k4v4")


def verify(
    root: Path, model_id: str, source: Path, ref: dict
) -> tuple[dict, dict, dict]:
    plans_file = root / model_id / "plans.json"
    data_file = root / "data_manifest.json"
    inputs = read(plans_file)
    plans = inputs["plans"]
    manifest = read(data_file)
    windows = manifest["windows"]
    if (
        inputs["model_id"] != model_id
        or inputs["candidates"] != list(DELTAS)
        or inputs["references"] != list(CONTROLS)
        or set(plans) != set(DELTAS).union(CONTROLS)
        or len({v["config_hash"] for v in plans.values()}) != len(plans)
        or inputs["calibration_identity_sha256"]
        != digest(source / "relative_scoring_identity.json")
        or inputs["calibration_scores_sha256"]
        != digest(source / "relative_scores.json")
        or manifest["calibration_manifest_sha256"][model_id]
        != ref["data_manifest_sha256"]
        or digest(source / "data_manifest.json") != ref["data_manifest_sha256"]
        or digest(data_file) != digest(REPORT / "data_manifest.json")
        or digest(plans_file) != digest(REPORT / model_id / "plans.json")
    ):
        raise ValueError("Unverified Llama masks, calibration or scoring documents")
    n = SHAPES[model_id][0]
    for name, p in plans.items():
        bits = p["bits"]
        if (
            len(bits) != n
            or mixed_kv_allocation_plan(bits)["config_hash"] != p["config_hash"]
            or [i for i, (k, _) in enumerate(bits) if k == 8] != p["k8_layers"]
            or [i for i, (_, v) in enumerate(bits) if v == 4] != p["v4_layers"]
            or p["delta"] != DELTAS.get(name)
        ):
            raise ValueError(f"Invalid K/V plan {name}")
    groups = [
        read(source / "data_manifest.json")["windows"]["calibration"],
        windows["validation"],
        windows["test"],
    ]
    if any(len(g) != 8 for g in groups) or any(
        len({d[key] for g in groups for d in g}) != 24
        for key in ("document_sha256", "tokens_sha256")
    ):
        raise ValueError("Overlapping or incomplete document sets")
    runtime = dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
    )
    if any(ref[k] != v for k, v in runtime.items()):
        raise ValueError("Calibration runtime mismatch")
    identity = dict(
        model_id=model_id,
        runtime=runtime,
        data_manifest_sha256=digest(data_file),
        plans_sha256=digest(plans_file),
        calibration_identity_sha256=inputs["calibration_identity_sha256"],
        code_sha256={
            name: digest(SCRIPTS / name)
            for name in ("llama_radius_evaluate.py", "llama_radius_model.py")
        },
        protocol=dict(
            candidates=DELTAS,
            controls=CONTROLS,
            splits=["validation", "test"],
            context=CONTEXT,
            loss="mean next-token NLL over 8 x 1023 targets per mask and split",
            selection="minimum validation NLL among five, ties by |delta| then delta. Controls excluded.",
            test="All masks once. The validation choice is frozen before any test inference.",
        ),
    )
    return windows, plans, identity


def evaluate(
    root: Path, model_id: str, source: Path, model: LlamaReplay, macros: list, ref: dict
) -> None:
    windows, plans, identity = verify(root, model_id, source, ref)
    dest, out = root / model_id, REPORT / model_id
    sha = _freeze_json(dest / "scoring_identity.json", identity)
    _freeze_json(out / "scoring_identity.json", identity)
    records, totals = [], []
    for split in ("validation", "test"):
        selection = digest(dest / "selection.json") if split == "test" else None
        for name in ("fixed", "minus2", "minus1", "plus1", "plus2", *CONTROLS):
            plan = plans[name]
            rows = []
            for doc in windows[split]:
                file = doc["file"]
                path = root / "assets" / file
                if (
                    digest(path) != doc["tokens_sha256"]
                    or path.stat().st_size != CONTEXT * 4
                ):
                    raise ValueError(f"Invalid token file {path}")
                raw = dest / "nll" / split / name / (path.stem + ".json")
                key = dict(
                    evaluation=sha,
                    split=split,
                    plan=name,
                    config_hash=plan["config_hash"],
                    tokens_sha256=doc["tokens_sha256"],
                    selection_sha256=selection,
                    file=file,
                )
                if not raw.exists():
                    tokens = np.fromfile(path, dtype="<i4")
                    calls = [m.calls for m in macros]
                    stats, logits = model.score(
                        tokens, plan["k8_layers"], v4_layers=plan["v4_layers"]
                    )
                    if (
                        logits.shape != (CONTEXT - 1, ref["architecture"]["vocab_size"])
                        or [list(m.state) for m in macros] != plan["bits"]
                        or any(
                            m.calls != c + 1 for m, c in zip(macros, calls, strict=True)
                        )
                    ):
                        raise ValueError(f"Wrong logits or executed mask in {raw}")
                    del logits
                    if not records and not rows:
                        stats["replay_max_abs"] = {
                            str(m.base.layer): m.max_abs
                            for m in macros
                            if m.max_abs is not None
                        }
                    _freeze_json(raw, {**key, **stats})
                    print(
                        f"{model_id} {split}/{name}/{file} NLL={stats['mean_nll']:.6f} {stats['elapsed_s']:.2f}s",
                        flush=True,
                    )
                r = read(raw)
                avg = r["nll_sum"] / (CONTEXT - 1)
                if (
                    any(r[k] != v for k, v in key.items())
                    or r["scored_tokens"] != CONTEXT - 1
                    or not math.isfinite(avg)
                    or avg < 0
                    or not math.isclose(avg, r["mean_nll"], rel_tol=1e-12)
                ):
                    raise ValueError(f"Inconsistent raw NLL: {raw}")
                rows.append(
                    dict(
                        **key,
                        title=doc["title"],
                        scored_tokens=r["scored_tokens"],
                        nll_sum=r["nll_sum"],
                        mean_nll=avg,
                        ppl=math.exp(avg),
                        elapsed_s=r["elapsed_s"],
                        raw_sha256=digest(raw),
                    )
                )
            records.extend(rows)
            count = sum(r["scored_tokens"] for r in rows)
            loss = math.fsum(r["nll_sum"] for r in rows)
            mean = loss / count
            totals.append(
                dict(
                    split=split,
                    plan=name,
                    delta=DELTAS.get(name),
                    scored_tokens=count,
                    nll_sum=loss,
                    mean_nll=mean,
                    ppl=math.exp(mean),
                    config_hash=plan["config_hash"],
                )
            )
            print(
                f"{model_id} {split}/{name} NLL={mean:.8f} PPL={math.exp(mean):.5f}",
                flush=True,
            )
        if split == "validation":
            scores = {r["plan"]: r["mean_nll"] for r in totals if r["plan"] in DELTAS}
            winner = min(scores, key=lambda p: (scores[p], abs(DELTAS[p]), DELTAS[p]))
            frozen = dict(
                winner=winner,
                delta=DELTAS[winner],
                model_id=model_id,
                validation=scores,
                config_hash=plans[winner]["config_hash"],
                evaluation=sha,
                validation_raw_sha256=[r["raw_sha256"] for r in records],
            )
            for folder in (dest, out):
                _freeze_json(folder / "selection.json", frozen)
            print(f"{model_id} validation winner frozen: {winner}", flush=True)
    first = Path(windows["validation"][0]["file"]).stem
    parity = read(dest / "nll" / "validation" / "fixed" / (first + ".json"))[
        "replay_max_abs"
    ]
    if len(parity) != 3 or any(v != 0.0 for v in parity.values()):
        raise ValueError(f"Unexpected replay parity: {parity}")
    _freeze_json(out / "replay_check.json", dict(evaluation=sha, max_abs=parity))
    export_csv(out / "document_nll.csv", records)
    export_csv(out / "comparison.csv", totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--model-id", required=True, choices=tuple(SHAPES))
    args = p.parse_args()
    root = args.root.resolve()
    model_id = args.model_id
    source = root.parent / "llama_kv_attention_20261208" / model_id
    with (root / ".scoring.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref = reference_identity(source, PRIOR / model_id)
        verify(root, model_id, source, ref)
        model, macros = load_model(source, model_id, ref)
        evaluate(root, model_id, source, model, macros, ref)
