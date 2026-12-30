# SPDX-License-Identifier: BSD-3-Clause
"""Verify immutable result inputs, then publish tables and figures without CUDA."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from dp_placement_report import _export
from kvef_calibration import EDGES, EPS, MIN_PAIRS, SEED, fit
from kvef_codec import METHODS
from kvef_figures import BINS, plot
from kvef_inputs import MODELS, ROOT, controls, script_hashes, validate
from kvef_measure import SCRIPTS, restore, verify
from refinement_data import publish

DRAWS = np.random.default_rng(42).integers(0, 8, (20000, 8))
REDUCTIONS = (
    "value_mse",
    "output_mse",
    "output_relative_mse",
    "value_only_mse",
    "fixed_a_mse",
)
STATES = {(4, 2): "K4/V2", (4, 4): "K4/V4", (8, 4): "PU-K8/V4"}


def reduction(before: float, after: float) -> float | None:
    return 100 * (before - after) / before if before else None


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != (8,) or b.shape != (8,):
        raise ValueError("Expected the same eight documents")
    diff = b - a
    lo, hi = np.percentile(diff[DRAWS].mean(1), [2.5, 97.5])
    return dict(
        delta_nll=diff.mean(),
        lower95=lo,
        upper95=hi,
        improved=int((diff < 0).sum()),
        equal=int((diff == 0).sum()),
        worse=int((diff > 0).sum()),
        ppl_reduction_pct=-100 * math.expm1(diff.mean()),
        lower95_pct=-100 * math.expm1(hi),
        upper95_pct=-100 * math.expm1(lo),
    )


def local_scores(data: np.ndarray, fields: list) -> list:
    # Method x ... x metrics. Every window and head has the same dimensions in a model.
    by_method = data.reshape(len(METHODS), -1, len(fields)).mean(1, dtype=np.float64)
    rows = []
    for method, vec in zip(METHODS, by_method, strict=True):
        d = dict(zip(fields, vec, strict=True))
        d["output_relative_mse"] = d["output_sse"] / (d["output_energy"] + EPS)
        d["other_interaction"] = d["interaction"] - d["paired_interaction"]
        del d["output_sse"], d["output_energy"]
        if not math.isclose(
            d["value_only_mse"],
            d["individual"] + d["interaction"],
            rel_tol=1e-5,
            abs_tol=1e-12,
        ):
            raise ValueError("Invalid error decomposition")
        if method == "baseline":
            base = d.copy()
        for key in REDUCTIONS:
            d[key + "_reduction_pct"] = reduction(base[key], d[key])
        for key in (
            "individual",
            "interaction",
            "paired_interaction",
            "other_interaction",
            "value_only_mse",
            "error_cosine",
        ):
            d[key + "_delta"] = d[key] - base[key]
        rows.append({"method": method, **d})
    return rows


def groups(mid: str, plan: dict, local: dict, meta: dict, out: dict) -> None:
    fields = meta["fields"]
    # Methods, layers, documents, KV heads, metrics.
    x = local["values"].transpose(2, 0, 1, 3, 4)
    if (
        x.shape != (len(METHODS), len(plan["bits"]), 8, 8, len(fields))
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid local measurement dimensions")

    def emit(table: str, part: np.ndarray, **kwargs: object) -> None:
        for row in local_scores(part, fields):
            out[table].append(dict(model=mid, **kwargs, **row))

    emit("attention", x)
    for bits, state in STATES.items():
        subset = [i for i, b in enumerate(plan["bits"]) if tuple(b) == bits]
        emit("configurations", x[:, subset], configuration=state, layers=len(subset))
    for i, b in enumerate(plan["bits"]):
        layer = x[:, i]
        for name in ("v2", "v4"):
            ref = "all" if int(name[-1]) == b[1] else "baseline"
            np.testing.assert_array_equal(
                layer[METHODS.index(name)], layer[METHODS.index(ref)]
            )
        emit("layers", layer, layer=i, configuration=STATES[tuple(b)])
        for h in range(8):
            emit(
                "heads", layer[:, :, h], layer=i, head=h, configuration=STATES[tuple(b)]
            )
    for d, file in enumerate(meta["documents"]):
        emit("local_documents", x[:, :, d], file=file)


def frequencies(hist: np.ndarray) -> np.ndarray:
    return np.stack(
        [hist[..., :25].sum(-1), hist[..., 25:35].sum(-1), hist[..., 35:].sum(-1)],
        axis=-1,
    )


def calibration(mid: str, plan: dict, cal: dict, raw: dict, out: dict) -> None:
    hist = {
        "calibration": cal["histogram"],
        **{s: raw[s]["histogram"] for s in ("validation", "test")},
    }
    for split, histogram in hist.items():
        combined = histogram.sum((0, 1))
        if not (histogram.sum(-1) == 4096).all():
            raise ValueError("Incomplete similarity histogram")
        for i, count in enumerate(combined):
            out["histogram"].append(
                dict(
                    model=mid,
                    split=split,
                    left=EDGES[i],
                    right=EDGES[i + 1],
                    count=int(count),
                    share=count / combined.sum(),
                )
            )
    counts = {s: frequencies(h) for s, h in hist.items()}
    np.testing.assert_array_equal(counts["calibration"], cal["count"])
    for i, bits in enumerate(plan["bits"]):
        sample = {k: v[i] for k, v in cal.items()}
        for name, recomputed in fit(sample, i).items():
            np.testing.assert_array_equal(sample[name], recomputed)
        for h in range(8):
            for j, bucket in enumerate(BINS):
                out["gamma"].append(
                    dict(
                        model=mid,
                        layer=i,
                        head=h,
                        configuration=STATES[tuple(bits)],
                        bin=bucket,
                        count=int(sample["count"][h, j]),
                        numerator=sample["num"][h, j],
                        denominator=sample["den"][h, j],
                        fallback=int(sample["fallback"][h, j]),
                        gamma=sample["gamma"][h, j],
                        global_gamma=sample["global"][h],
                        shuffled_gamma=sample["shuffled"][h, j],
                        source_bin=BINS[sample["permutation"][h, j]],
                        validation_pairs=int(counts["validation"][i, h, j]),
                        test_pairs=int(counts["test"][i, h, j]),
                    )
                )
    for j, bucket in enumerate(BINS):
        weights = counts["test"][..., j]
        total = weights.sum()
        g = cal["gamma"][..., j]
        out["buckets"].append(
            dict(
                model=mid,
                bin=bucket,
                calibration_pairs=counts["calibration"][..., j].sum(),
                test_pairs=total,
                test_share=total / counts["test"].sum(),
                heads=g.size,
                fallback_heads=cal["fallback"][..., j].sum(),
                fallback_pairs=(weights * cal["fallback"][..., j]).sum(),
                mean_gamma=g.mean(dtype=np.float64),
                test_weighted_gamma=(g * weights).sum() / total if total else None,
                positive_gamma_pairs=(weights * (g > 0)).sum(),
                test_mean_abs_gap_global=(np.abs(g - cal["global"]) * weights).sum()
                / total
                if total
                else None,
                test_weighted_global=(cal["global"] * weights).sum() / total
                if total
                else None,
                test_weighted_shuffled=(cal["shuffled"][..., j] * weights).sum() / total
                if total
                else None,
            )
        )


def quality(mid: str, identity: dict, baseline: dict, raw: dict, out: dict) -> None:
    scores = {}
    for split in ("validation", "test"):
        docs = identity["windows"][split]
        files = [w["file"] for w in docs]
        saved = baseline["scores"][split]
        original = controls(mid, identity["plan"]["config_hash"], split)
        if set(saved) != set(original) or set(saved) != set(files):
            raise ValueError("Mismatched baseline documents")
        np.testing.assert_allclose(
            [saved[f] for f in files], [original[f] for f in files], atol=0, rtol=1e-12
        )
        verify(raw[split], saved, files, len(identity["plan"]["bits"]))
        current = {"baseline": np.array([saved[f] / 1023 for f in files])}
        current.update(
            {m: raw[split][m].mean(1, dtype=np.float64) for m in METHODS[1:]}
        )
        scores[split] = current
        for m, values in current.items():
            for d, (doc, nll) in enumerate(zip(docs, values, strict=True)):
                out["documents"].append(
                    dict(
                        model=mid,
                        split=split,
                        method=m,
                        file=doc["file"],
                        title=doc["title"],
                        tokens_sha256=doc["tokens_sha256"],
                        targets=1023,
                        nll_sum=nll * 1023,
                        nll=nll,
                        ppl=math.exp(nll),
                        delta_nll=nll - current["baseline"][d],
                    )
                )
        pairs = [("baseline", m) for m in METHODS[1:]] + [
            (m, "all") for m in METHODS[1:] if m != "all"
        ]
        for a, b in pairs:
            out["paired"].append(
                dict(
                    model=mid,
                    split=split,
                    control=a,
                    variant=b,
                    **paired(current[a], current[b]),
                )
            )
    test = scores["test"]
    if round(math.exp(test["baseline"].mean()), 4) != MODELS[mid][2]:
        raise ValueError("Historical test PPL changed")
    for m in METHODS:
        val = scores["validation"][m].mean()
        item = dict(
            model=mid,
            method=m,
            config_hash=identity["plan"]["config_hash"],
            validation_nll=val,
            validation_ppl=math.exp(val),
            test_nll=test[m].mean(),
            test_ppl=math.exp(test[m].mean()),
            **paired(test["baseline"], test[m]),
        )
        out["summary"].append(item)
        if m in (
            "baseline",
            "all",
            "global",
            "unit",
            "guarded",
            "negative",
            "shuffled",
        ):
            local = next(
                r for r in out["attention"] if r["model"] == mid and r["method"] == m
            )
            out["ablation"].append(
                {
                    **item,
                    **{
                        k: local[k]
                        for k in (
                            "value_mse",
                            "output_mse",
                            "fixed_a_mse",
                            "individual",
                            "interaction",
                            "error_cosine",
                        )
                    },
                }
            )


def costs(mid: str, plan: dict, meta: dict, out: dict) -> None:
    n = len(plan["bits"])
    timing = meta["validation"]["timings"]
    vbytes = sum(8 * 1024 * (16 * b[1] + 2) for b in plan["bits"])
    for m in METHODS:
        t = timing[m]
        if t["packed_v_bytes"] != vbytes or t["max_abs"] != 0:
            raise ValueError("Packed V size or values changed")
        active = sum(
            m != "baseline" and (m not in ("v2", "v4") or int(m[-1]) == b[1])
            for b in plan["bits"]
        )
        lut = active * 8 * 4 * (0 if m == "unit" else 1 if m == "global" else 3)
        out["costs"].append(
            dict(
                model=mid,
                method=m,
                layers=n,
                active=active,
                **t,
                encoder_delta_ms=t["encoder_ms"] - timing["baseline"]["encoder_ms"],
                kv_bytes=plan["cache_bytes"],
                cache_delta_bytes=0,
                shared_lut_bytes=lut,
                residual_ar128_bytes=8 * 64 * 128 * 4 if active else 0,
                residual_cl1024_bytes=8 * 512 * 128 * 4 if active else 0,
            )
        )
    out["execution"].append(
        dict(
            model=mid,
            **{
                s + "_" + k: meta[s][k] for s in meta for k in ("seconds", "peak_bytes")
            },
        )
    )


def analyze(folder: Path, out: dict) -> list:
    mid = folder.name
    manifest = read(folder / "complete.json")
    if manifest["model"] != mid:
        raise ValueError("Wrong model")
    for f, sha in manifest["hashes"].items():
        checked(folder / f, sha)
    identity = read(folder / "identity.json")
    validate(identity)
    baseline = read(folder / "baseline.json")
    checked(folder / "identity.json", baseline["identity"])
    protocol = read(folder / "protocol.json")
    if protocol != dict(
        identity=baseline["identity"],
        baseline=digest(folder / "baseline.json"),
        scripts=script_hashes(SCRIPTS),
        methods=list(METHODS),
        seed=SEED,
        min_pairs=MIN_PAIRS,
        eps=EPS,
        cutoffs=[0.25, 0.75],
        primary="all",
    ):
        raise ValueError("Protocol changed")
    raw, meta = {}, {}
    plan = identity["plan"]
    files = ["complete.json", *manifest["hashes"]]
    dep = "protocol"
    for s in ("calibration", "validation", "test", "local"):
        raw[s], meta[s] = restore(folder, s, digest(folder / (dep + ".json")))
        if meta[s]["documents"] != [
            w["file"] for w in identity["windows"]["test" if s == "local" else s]
        ]:
            raise ValueError("Document order changed")
        files.append(s + ".npz")
        dep = s
    groups(mid, plan, raw["local"], meta["local"], out)
    calibration(mid, plan, raw["calibration"], raw, out)
    quality(mid, identity, baseline, raw, out)
    costs(mid, plan, meta, out)
    return files


def report(root: Path, dst: Path, models: list[str]) -> None:
    dst.mkdir(exist_ok=True, parents=True)
    out = defaultdict(list)
    for mid in models:
        files = analyze(root / mid, out)
        for name in files:
            publish(dst / mid / name, (root / mid / name).read_bytes())
        print("Verified", mid, out["execution"][-1], flush=True)
    for key, records in out.items():
        _export(dst / (key + ".csv"), records)
    plot(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.root, args.output, args.model or list(MODELS))
