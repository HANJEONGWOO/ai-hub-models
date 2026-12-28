# SPDX-License-Identifier: BSD-3-Clause
"""Compare decoder-only V LUTs at frozen CTF placements on paired GPU test data."""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from dp_placement_report import DOCS, MODELS, TARGETS, _export
from kv_plot_utils import rows
from model_identity import QWEN_SHAPES, sha256_file

REPORTS = Path(__file__).resolve().parent / "experiments"
DP = REPORTS / "dp_placement_gpu"
ORIGINAL = REPORTS / "value_centroids_gpu"
METHODS = ("k4v4", "baseline", "layer", "head")
SMALL = "qwen3_1_7b"


def reduction(ref: float, x: float) -> float:
    return 100 * (ref - x) / ref


def _h09(plan: dict, sha: str) -> tuple[list[dict], list[dict]]:
    """Recover only the selected precision in each layer of the archived 1.7B run."""
    run = json.loads((ORIGINAL / "run.json").read_bytes())
    hashes = run["measurement_sha256"]
    if (
        run["config_hash"] != plan["config_hash"]
        or run["bits"] != plan["bits"]
        or hashes["centroids.json"] != sha
        or run["kv_bytes"] != plan["cache_bytes"]
    ):
        raise ValueError("Changed 1.7B centroid experiment")
    docs = rows(ORIGINAL / "document_nll.csv")
    for r in docs:
        path = Path("nll") / r["method"] / Path(r["file"]).with_suffix(".json")
        if r["raw_sha256"] != hashes[str(path)]:
            raise ValueError("Unknown 1.7B raw score")
        r.update(model=SMALL, centroids_sha256=sha)
    active = [
        r
        for r in rows(ORIGINAL / "head_sums.csv")
        if r["split"] == "test" and r["in_h09"] == "True"
    ]
    expected = [
        (i, h, f"K{k}/V{v}") for i, (k, v) in enumerate(plan["bits"]) for h in range(8)
    ]
    if (
        sorted((int(r["layer"]), int(r["kv_head"]), r["kv"]) for r in active)
        != expected
    ):
        raise ValueError("Invalid 1.7B attention mask")
    totals = [
        dict(
            model=SMALL,
            method=m,
            sse=math.fsum(float(r[m + "_sse"]) for r in active),
            energy=math.fsum(float(r["reference_energy"]) for r in active),
            elements=sum(int(r["elements"]) for r in active),
        )
        for m in METHODS[1:]
    ]
    return docs, totals


def attention(model: str, layers: int, data: list[dict]) -> list[dict]:
    # Energy and SSE refer to the same local FP16-KV trajectory for all LUTs.
    if model in QWEN_SHAPES:
        heads = QWEN_SHAPES[model][2]
    else:
        source = (
            REPORTS
            / "llama_kv_attention_gpu"
            / model
            / "relative_scoring_identity.json"
        )
        heads = json.loads(source.read_bytes())["architecture"]["num_attention_heads"]
    elements = DOCS * layers * heads * (TARGETS + 1) * 128
    errors = {r["method"]: float(r["sse"]) for r in data}
    energies = {float(r["energy"]) for r in data}
    if (
        len(data) != 3
        or set(errors) != set(METHODS[1:])
        or len(energies) != 1
        or any(r["model"] != model or int(r["elements"]) != elements for r in data)
        or any(not math.isfinite(x) or x <= 0 for x in [*errors.values(), *energies])
    ):
        raise ValueError(f"Invalid pooled attention input for {model}")
    energy = energies.pop()
    return [
        dict(
            model=model,
            method=m,
            sse=errors[m],
            energy=energy,
            elements=elements,
            mse=errors[m] / elements,
            relative_mse_pct=100 * errors[m] / energy,
            reduction_vs_ctf_pct=reduction(errors["baseline"], errors[m]),
            reduction_vs_layer_pct=reduction(errors["layer"], errors[m]),
        )
        for m in METHODS[1:]
    ]


def _inputs(root: Path, model: str, plan: dict) -> tuple[list[dict], list[dict]]:
    src = ORIGINAL if model == SMALL else root / model
    sha = sha256_file(src / "centroids.json")
    if model == SMALL:
        data, local = _h09(plan, sha)
    else:
        data, local = rows(src / "document_nll.csv"), rows(src / "attention.csv")
    if any(
        r["model"] != model
        or r["centroids_sha256"] != sha
        or r["method"] not in METHODS[1:]
        for r in data
    ):
        raise ValueError(f"Unexpected decoder or model in {model}")
    # K4/V4 is h00 on the Qwen sweep and k4v4 in the Llama radius study.
    study, name = (
        ("dp_sweep_gpu", "h00")
        if model in QWEN_SHAPES
        else ("llama_radius_gpu", "k4v4")
    )
    for r in rows(REPORTS / study / model / "document_nll.csv"):
        if r["split"] == "test" and r["plan"] == name:
            data.append(dict(**r, method="k4v4", centroids_sha256=""))
    return data, local


def _documents(
    model: str, history: list[dict], base: dict, data: list[dict]
) -> list[dict]:
    old = {r["file"]: r for r in history}
    if (
        len(history) != DOCS
        or len(old) != DOCS
        or len({r["tokens_sha256"] for r in history}) != DOCS
        or any(
            r["config_hash"] != base["ctf_hash"] or int(r["scored_tokens"]) != TARGETS
            for r in history
        )
    ):
        raise ValueError(f"Missing CTF reference documents for {model}")
    by_key = {(r["method"], r["file"]): r for r in data}
    if len(by_key) != len(data) or set(by_key) != {
        (m, f) for m in METHODS for f in old
    }:
        raise ValueError(f"Incomplete or duplicate test scores for {model}")
    output = []
    for f in sorted(old):
        reference = float(old[f]["nll_sum"])
        uniform = float(by_key["k4v4", f]["nll_sum"])
        if float(by_key["baseline", f]["nll_sum"]) != reference:
            raise ValueError(f"CTF replay mismatch for {model}/{f}")
        if base["k4v4_hash"] == base["ctf_hash"] and uniform != reference:
            raise ValueError(f"Inconsistent K4/V4 score for {model}/{f}")
        for m in METHODS:
            r = by_key[m, f]
            total = float(r["nll_sum"])
            mean = total / TARGETS
            if (
                r["tokens_sha256"] != old[f]["tokens_sha256"]
                or int(r["scored_tokens"]) != TARGETS
                or r["config_hash"] != base["k4v4_hash" if m == "k4v4" else "ctf_hash"]
                or not math.isfinite(mean)
                or mean <= 0
                or not math.isclose(float(r["mean_nll"]), mean, rel_tol=1e-12)
                or not math.isclose(float(r["ppl"]), math.exp(mean), rel_tol=1e-12)
            ):
                raise ValueError(
                    f"Unpaired window, mask or invalid score for {model}/{m}/{f}"
                )
            output.append(
                dict(
                    model=model,
                    method=m,
                    file=f,
                    title=old[f]["title"],
                    tokens_sha256=r["tokens_sha256"],
                    scored_tokens=TARGETS,
                    nll_sum=total,
                    mean_nll=mean,
                    ppl=math.exp(mean),
                    config_hash=r["config_hash"],
                    centroids_sha256=r["centroids_sha256"],
                    delta_nll_vs_ctf=mean - reference / TARGETS,
                    delta_nll_vs_k4v4=mean - uniform / TARGETS,
                )
            )
    return output


def _quality(model: str, docs: list[dict], base: dict) -> tuple[list[dict], list[dict]]:
    totals, losses, ppls = {}, {}, {}
    metadata = {r["method"]: r for r in docs}
    for method in METHODS:
        scores = [r["nll_sum"] for r in docs if r["method"] == method]
        totals[method] = math.fsum(scores)
        losses[method] = np.array(scores) / TARGETS
        ppls[method] = math.exp(totals[method] / (DOCS * TARGETS))
    for method, key in (("k4v4", "k4v4"), ("baseline", "ctf")):
        if not math.isclose(
            ppls[method], float(base[key + "_ppl"]), rel_tol=1e-12
        ) or not math.isclose(
            totals[method] / (DOCS * TARGETS), float(base[key + "_nll"]), rel_tol=1e-12
        ):
            raise ValueError(f"Archived {method} test score changed for {model}")
    summary = [
        dict(
            model=model,
            method=m,
            documents=DOCS,
            scored_tokens=DOCS * TARGETS,
            nll_sum=totals[m],
            mean_nll=totals[m] / (DOCS * TARGETS),
            ppl=ppls[m],
            ppl_reduction_vs_ctf_pct=reduction(ppls["baseline"], ppls[m]),
            ppl_reduction_vs_k4v4_pct=reduction(ppls["k4v4"], ppls[m]),
            config_hash=metadata[m]["config_hash"],
            cache_bytes=int(base["cache_bytes"]),
            centroids_sha256=metadata[m]["centroids_sha256"],
        )
        for m in METHODS
    ]
    draws = np.random.default_rng(42).integers(0, DOCS, (20_000, DOCS))
    paired = []
    for control, m in combinations(METHODS, 2):
        delta = losses[m] - losses[control]
        low, high = np.percentile(delta[draws].mean(1), [2.5, 97.5])
        paired.append(
            dict(
                model=model,
                method=m,
                control=control,
                delta_nll=delta.mean(),
                lower_95=low,
                upper_95=high,
                better_docs=int((delta < 0).sum()),
                worse_docs=int((delta > 0).sum()),
                equal_docs=int((delta == 0).sum()),
                delta_ppl=ppls[m] - ppls[control],
                ppl_reduction_pct=reduction(ppls[control], ppls[m]),
            )
        )
    return summary, paired


def collect(root: Path, model: str) -> dict[str, list[dict]]:
    source = json.loads((DP / "manifest.json").read_bytes())[model]
    plan = source["plans"]["ctf"]
    (base,) = [r for r in rows(DP / "k4v4_vs_ctf.csv") if r["model"] == model]
    if (
        base["ctf_hash"] != plan["config_hash"]
        or int(base["cache_bytes"]) != plan["cache_bytes"]
        or base["selected"] != source["search"]["winner"]
        or int(base["scored_tokens"]) != DOCS * TARGETS
    ):
        raise ValueError(f"Changed CTF reference for {model}")
    history = [
        r
        for r in rows(DP / "document_nll.csv")
        if r["model"] == model and r["method"] == "ctf"
    ]
    data, local = _inputs(root, model, plan)
    docs = _documents(model, history, base, data)
    summary, paired = _quality(model, docs, base)
    return dict(
        summary=summary,
        paired=paired,
        document_nll=docs,
        attention=attention(model, len(plan["bits"]), local),
    )


def publish(root: Path, output: Path) -> None:
    results = [collect(root, m) for m in MODELS]
    output.mkdir(parents=True, exist_ok=True)
    for name in results[0]:
        _export(
            output / (name + ".csv"),
            [row for result in results for row in result[name]],
        )


def by_precision(root: Path, model: str) -> list[dict]:
    """Attribute local SSE savings within the selected mask, without rescoring it."""
    plan = json.loads((DP / "manifest.json").read_bytes())[model]["plans"]["ctf"]
    bits = np.asarray(plan["bits"])
    labels = ["energy", "baseline", "layer", "head"]
    if model == SMALL:
        sums = np.zeros((len(bits), len(labels)), dtype=np.float64)
        for r in rows(ORIGINAL / "head_sums.csv"):
            if r["split"] == "test" and r["in_h09"] == "True":
                sums[int(r["layer"])] += [
                    float(r["reference_energy"]),
                    *(float(r[m + "_sse"]) for m in METHODS[1:]),
                ]
    else:
        raw = json.loads((root / model / "attention_by_layer.json").read_bytes())
        sums = np.asarray(raw["sums"]).sum(axis=0)[
            :, [raw["fields"].index(k) for k in labels]
        ]
    total = sums.sum(axis=0)
    result = []
    for k, v in np.unique(bits, axis=0):
        active = np.all(bits == [k, v], axis=1)
        subtotal = sums[active].sum(axis=0)
        for j, method in enumerate(METHODS[2:], 2):
            saved = subtotal[1] - subtotal[j]
            overall = total[1] - total[j]
            result.append(
                dict(
                    model=model,
                    kv=f"K{k}/V{v}",
                    layers=int(active.sum()),
                    method=method,
                    energy=subtotal[0],
                    baseline_sse=subtotal[1],
                    sse=subtotal[j],
                    reduction_within_precision_pct=reduction(subtotal[1], subtotal[j]),
                    share_of_total_sse_reduction_pct=100 * saved / overall
                    if overall
                    else None,
                )
            )
    return result


def verify_fit(src: Path, model: str) -> dict:
    """Re-solve all LUTs from archived FP64 moments and check exact mask and inputs."""
    from value_centroid_solver import solve

    record = json.loads((src / "run.json").read_bytes())
    selected = json.loads((DP / "manifest.json").read_bytes())[model]["plans"]["ctf"]
    luts = json.loads((src / "centroids.json").read_bytes())
    if (
        record["model"] != model
        or luts["model"] != model
        or record["config_hash"] != selected["config_hash"]
        or luts["config_hash"] != selected["config_hash"]
        or record["calibration"] != luts["calibration"]
        or luts["dtype"] != "float16"
        or record["test"]
        != {r["file"]: r["tokens_sha256"] for r in rows(src / "document_nll.csv")}
        or len(set(record["test"].values()) | set(record["calibration"].values())) != 16
    ):
        raise ValueError(f"Invalid centroid identity for {model}")
    for name, expected in record["files"].items():
        path = src / name
        if path.parent != src or sha256_file(path) != expected:
            raise ValueError(f"Unverified result file {name}")
    with np.load(src / "moments.npz") as data:
        for i, (table, pair) in enumerate(
            zip(luts["layers"], selected["bits"], strict=True)
        ):
            gram = data[f"layer{i:02d}"]
            side = (1 << (pair[1] - 1)) + 1
            if (
                table["bits"] != pair
                or gram.shape != (8, side, side)
                or gram.dtype != np.float64
            ):
                raise ValueError(f"Invalid layer {i} or centroid dimensions")

            def fit(stat: np.ndarray) -> np.ndarray:
                g = stat[:-1, :-1]
                return solve((g + g.T) / 2, stat[:-1, -1])

            np.testing.assert_array_equal(table["layer"], fit(gram.sum(axis=0)))
            np.testing.assert_array_equal(
                table["head"], np.stack([fit(a) for a in gram])
            )
    local = json.loads((src / "attention_by_layer.json").read_bytes())
    sums = np.array(local["sums"])
    if (
        sums.shape != (8, len(selected["bits"]), 5)
        or np.any(sums[:, :, 0] != 0)
        or set(local["files"]) != set(record["test"])
    ):
        raise ValueError(f"Invalid attention measurements for {model}")
    for r in rows(src / "attention.csv"):
        col = local["fields"].index(r["method"])
        if not (
            math.isclose(sums[:, :, col].sum(), float(r["sse"]), rel_tol=1e-12)
            and math.isclose(sums[:, :, 1].sum(), float(r["energy"]), rel_tol=1e-12)
        ):
            raise ValueError("Wrong attention aggregate")
    return record


def archive(root: Path, output: Path) -> None:
    """Keep per-model fits reproducible without redistributing weights or prompts."""
    from refinement_data import publish as copy_frozen

    for model in MODELS[1:]:
        src = root / model
        record = verify_fit(src, model)
        for name in ("run.json", *record["files"]):
            copy_frozen(output / model / name, (src / name).read_bytes())
    _export(
        output / "by_precision.csv",
        [row for m in MODELS for row in by_precision(root, m)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive(args.root, args.output)
    publish(args.root, args.output)
