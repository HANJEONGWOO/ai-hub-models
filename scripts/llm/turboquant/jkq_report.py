# SPDX-License-Identifier: BSD-3-Clause
"""Reproduce paired comparisons, head statistics and figures from JKQ checkpoints."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from dp_placement_common import plan as make_plan
from dp_placement_report import _export
from jkq_codec import JOINT, METHODS, PRIMARY, prefix_size
from jkq_figures import plot
from jkq_inputs import MODELS, PRIOR, ROOT
from jkq_local import LOCAL_METHODS
from jkq_measure import choose, restore, verify
from projection_report import DRAWS
from refinement_data import publish
from scipy.stats import spearmanr


def reduction(before: float, after: float) -> float | None:
    return 100 * (before - after) / before if before else None


def memory(method: str, mask: dict) -> dict:
    """Packed payload and per-request state, separate from offline tensors."""
    heads = 8 * (len(mask["bits"]) - len(mask["k8_layers"]))
    shift = method in (*PRIMARY, "uniform2", "uniform4", "uniform8", "fixed", "first")
    m = prefix_size(method)
    extra = 0
    if method.startswith("oracle"):
        # Replace 64 packed bytes + 2 scale bytes by 128 FP16 values.
        extra = m * (256 - 66)
    if method.startswith("pu8_"):
        extra = m * (128 - 64)
    cache = mask["cache_bytes"]
    vector = heads * 256 * int(shift)
    # Sufficient shared inference constants. Mean is global, not per request.
    params = (
        256 if method == "mean" else (4 * (m + 1) if method in (*JOINT, "fixed") else 0)
    )
    if method.startswith("uniform"):
        params = 4
    return dict(
        k4_heads=heads,
        base_cache_bytes=cache,
        shift_bytes=vector,
        prefix_extra_bytes=extra * heads,
        request_bytes=cache + extra * heads + vector,
        shared_constant_bytes=params * heads,
        total_with_constants=cache + extra * heads + vector + params * heads,
    )


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    delta = b - a
    lo, hi = np.percentile(delta[DRAWS].mean(1), [2.5, 97.5])
    effect = float(delta.mean())
    return dict(
        delta_nll=effect,
        lower95=lo,
        upper95=hi,
        ppl_reduction_pct=-100 * math.expm1(effect),
        lower95_pct=-100 * math.expm1(hi),
        upper95_pct=-100 * math.expm1(lo),
        improved=int((delta < 0).sum()),
        equal=int((delta == 0).sum()),
        worse=int((delta > 0).sum()),
    )


def aggregate(data: np.ndarray, fields: list) -> dict:
    # All inputs have the same geometry within a model. Pool energy before division.
    col = {k: data[..., i] for i, k in enumerate(fields)}

    def avg(k: str) -> float:
        return float(col[k].mean())

    return dict(
        key_mse=avg("key_mse"),
        difference_mse=avg("difference_mse"),
        residual_mse=avg("residual_mse"),
        attention_kl=avg("kl"),
        output_mse=avg("mse"),
        output_relative_mse=float(col["sse"].sum() / (col["energy"].sum() + 1e-12)),
        prefix_mass_2=avg("mass2"),
        prefix_mass_4=avg("mass4"),
        prefix_mass_8=avg("mass8"),
        clip_rate=avg("clip_rate"),
        shift_rms=float(np.sqrt(np.square(col["shift_rms"]).mean())),
        norm_delta=avg("norm_delta"),
        index_change=avg("index_change"),
        shift_kl=avg("shift_kl"),
        shift_relative_mse=float(
            col["shift_sse"].sum() / (col["shift_energy"].sum() + 1e-12)
        ),
        shift_max_abs=float(col["shift_max_abs"].max()),
    )


METRICS = (
    "key_mse",
    "difference_mse",
    "residual_mse",
    "attention_kl",
    "output_mse",
    "output_relative_mse",
)


def compare(data: np.ndarray, fields: list) -> dict:
    result = {}
    for i, name in enumerate(LOCAL_METHODS):
        a = aggregate(data[i], fields)
        if name == "baseline":
            base = a.copy()
        a.update({k + "_reduction_pct": reduction(base[k], a[k]) for k in METRICS})
        result[name] = a
    return result


def corr(x: np.ndarray, y: np.ndarray) -> float | None:
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


def positions(control: np.ndarray, variant: np.ndarray) -> list[dict]:
    """Post hoc token-position diagnostics. The query at t predicts token t+1."""
    delta = variant.astype(np.float64) - control
    if delta.shape != (8, 1023):
        raise ValueError("Expected the eight CL1024 windows")
    rows = []
    for lo, hi in ((0, 2), (2, 128), (128, 256), (256, 512), (512, 1023)):
        part = delta[:, lo:hi]
        rows.append(
            dict(
                query_start=lo,
                query_stop_exclusive=hi,
                targets=part.size,
                delta_nll=part.mean(),
                contribution_to_delta_nll=part.sum() / delta.size,
            )
        )
    return rows


def diagnostics(
    mid: str, meta: dict, raw: dict, mask: dict, selected: str, out: dict
) -> dict:
    fields = meta["fields"]
    layers = [i for i, (k, _) in enumerate(mask["bits"]) if k == 4]
    if set(raw) != set(map(str, layers)) or tuple(meta["methods"]) != LOCAL_METHODS:
        raise ValueError("Unexpected K4 layer set")
    # method, layer, document, KV head, metric
    data = (
        np.stack([raw[str(i)] for i in layers])
        .transpose(2, 0, 1, 3, 4)
        .astype(np.float64)
    )
    if (
        data.shape != (len(LOCAL_METHODS), len(layers), 8, 8, len(fields))
        or not np.isfinite(data).all()
    ):
        raise ValueError("Invalid local metric dimensions")
    total = compare(data, fields)
    heads = defaultdict(list)
    for li, layer in enumerate(layers):
        for h in range(-1, 8):
            part = data[:, li] if h < 0 else data[:, li, :, h]
            for name, entry in compare(part, fields).items():
                row = dict(
                    model=mid,
                    method=name,
                    layer=layer,
                    vbits=mask["bits"][layer][1],
                    **entry,
                )
                if h == -1:
                    out["layers"].append(row)
                else:
                    row["head"] = h
                    out["heads"].append(row)
                    heads[name].append(row)
    for name, stats in total.items():
        out["attention"].append(dict(model=mid, method=name, **stats))
    for name in (*PRIMARY, "uniform2", "uniform4", "uniform8"):

        def vector(key: str, group: str) -> np.ndarray:
            return np.asarray([h[key] for h in heads[group]], dtype=float)

        mass = vector(f"prefix_mass_{prefix_size(name)}", "baseline")
        key = vector("key_mse", name) - vector("key_mse", "baseline")
        kl = vector("attention_kl", "baseline") - vector("attention_kl", name)
        av = vector("output_relative_mse", "baseline") - vector(
            "output_relative_mse", name
        )
        out["correlations"].append(
            dict(
                model=mid,
                method=name,
                selected=int(name == selected),
                heads=mass.size,
                rho_mass_output_gain=corr(mass, av),
                rho_mass_kl_gain=corr(mass, kl),
                rho_mass_output_reduction_pct=corr(
                    mass, vector("output_relative_mse_reduction_pct", name)
                ),
                rho_mass_kl_reduction_pct=corr(
                    mass, vector("attention_kl_reduction_pct", name)
                ),
                rho_mse_increase_kl_gain=corr(key, kl),
                key_up_kl_down_heads=int(((key > 0) & (kl > 0)).sum()),
            )
        )
    return {d: compare(data[:, :, d], fields) for d in range(8)}


def analyze(folder: Path, out: dict) -> list:
    mid = folder.name
    manifest = read(folder / "complete.json")
    for name, sha in manifest["hashes"].items():
        checked(folder / name, sha)
    identity = read(folder / "identity.json")
    sha = digest(folder / "identity.json")
    prior = PRIOR / mid
    checked(prior / "complete.json", identity["prior_sha256"])
    frozen = read(prior / "complete.json")
    for name in ("identity.json", "plans.json", "document_nll.csv"):
        checked(prior / name, frozen["hashes"][name])
    for script, value in identity["scripts"].items():
        checked(Path(__file__).with_name(script + ".py"), value)
    mask = identity["plan"]
    n, h, baseline = MODELS[mid]
    if (
        mask != make_plan("ctf", mask["bits"])
        or mask != read(prior / "plans.json")["A"][f"h{h:02d}"]
        or identity["model"] != mid
        or len(mask["bits"]) != n
        or identity["runtime"] != read(prior / "identity.json")["runtime"]
    ):
        raise ValueError("Allocation or model mismatch")
    windows = identity["windows"]
    if (
        len({w["document_sha256"] for docs in windows.values() for w in docs}) != 24
        or {
            s: {w["file"]: w["tokens_sha256"] for w in docs}
            for s, docs in windows.items()
        }
        != read(prior / "identity.json")["tokens"]
    ):
        raise ValueError("Window identity changed")
    meta, raw = {}, {}
    files = ["complete.json", *manifest["hashes"]]
    for stage in ("calibration", "validation", "test", "local"):
        raw[stage], meta[stage] = restore(folder, stage, sha)
        files.append(stage + ".npz")
        docs = [w["file"] for w in windows["test" if stage == "local" else stage]]
        if docs != meta[stage]["documents"]:
            raise ValueError("Changed document order")
        if stage != "calibration" and meta[stage]["dependency"] != digest(
            folder / ("calibration.json" if stage == "validation" else "selection.json")
        ):
            raise ValueError("Incorrect selection or calibration dependency")
        if stage in ("validation", "test"):
            verify(raw[stage], mid, mask, docs, stage)
    decision = read(folder / "selection.json")
    if decision != {
        **choose(raw["validation"]),
        "validation_sha256": digest(folder / "validation.json"),
    }:
        raise ValueError("Changed validation decision")
    winner = decision["winner"]
    per_doc = diagnostics(mid, meta["local"], raw["local"], mask, winner, out)
    scores = {
        s: {m: raw[s][m].mean(1, dtype=np.float64) for m in METHODS}
        for s in ("validation", "test")
    }
    if round(math.exp(scores["test"]["baseline"].mean()), 4) != baseline:
        raise ValueError("PPL control failed")
    for split, group in scores.items():
        for method, values in group.items():
            for d, (w, nll) in enumerate(zip(windows[split], values, strict=True)):
                delta = nll - group["baseline"][d]
                out["documents"].append(
                    dict(
                        model=mid,
                        method=method,
                        split=split,
                        file=w["file"],
                        title=w["title"],
                        tokens_sha256=w["tokens_sha256"],
                        targets=1023,
                        nll_sum=nll * 1023,
                        nll=nll,
                        ppl=math.exp(nll),
                        delta_nll=delta,
                    )
                )
                if split == "test":
                    stats = per_doc[d][method]
                    key_gain = stats["key_mse_reduction_pct"]
                    kl_gain = stats["attention_kl_reduction_pct"]
                    out["joint_effect"].append(
                        dict(
                            model=mid,
                            method=method,
                            file=w["file"],
                            selected=int(method == winner),
                            delta_nll=delta,
                            key_mse_reduction_pct=key_gain,
                            kl_reduction_pct=kl_gain,
                            output_reduction_pct=stats[
                                "output_relative_mse_reduction_pct"
                            ],
                            key_up_kl_down_nll_down=int(
                                key_gain < 0 and kl_gain > 0 and delta < 0
                            ),
                        )
                    )
        pairs = [("baseline", m) for m in METHODS if m != "baseline"]
        pairs.extend((m, winner) for m in METHODS if m not in ("baseline", winner))
        for a, b in pairs:
            out["paired"].append(
                dict(
                    model=mid,
                    split=split,
                    control=a,
                    variant=b,
                    **paired(group[a], group[b]),
                )
            )
    for name in METHODS:
        info = dict(model=mid, method=name, selected=int(name == winner))
        for block in positions(raw["test"]["baseline"], raw["test"][name]):
            out["positions"].append({**info, **block})
        item = dict(info, h=h, config_hash=mask["config_hash"])
        for s in scores:
            item[s + "_nll"] = float(scores[s][name].mean())
            item[s + "_ppl"] = math.exp(item[s + "_nll"])
        effect = paired(scores["test"]["baseline"], scores["test"][name])
        out["summary"].append(
            dict(
                item,
                test_ppl_reduction_pct=effect["ppl_reduction_pct"],
                test_delta_nll=effect["delta_nll"],
                test_delta_nll_lower95=effect["lower95"],
                test_delta_nll_upper95=effect["upper95"],
            )
        )
        timing = meta["validation"]["encoder"]
        out["costs"].append(
            dict(
                info,
                **memory(name, mask),
                **timing[name],
                codec_delta_ms=timing[name]["codec_ms"]
                - timing["baseline"]["codec_ms"],
            )
        )
    out["execution"].append(
        dict(
            model=mid,
            selected=winner,
            **{f"{s}_{k}": meta[s][k] for s in meta for k in ("seconds", "peak_bytes")},
        )
    )
    if (folder / "controls.json").is_file():
        files.append("controls.json")
        extra = read(folder / "controls.json")
        checked(folder / "complete.json", extra["complete_sha256"])
        if (
            extra["identity"] != sha
            or extra["selected"] != winner
            or extra["model"] != mid
        ):
            raise ValueError("Incompatible arithmetic-order control")
        for script, value in extra["scripts"].items():
            checked(Path(__file__).with_name(script + ".py"), value)
        if (
            extra["sample"] != windows["validation"][0]["file"]
            or set(extra["order_nll_sums"]) != {w["file"] for w in windows["test"]}
            or set(extra["fp32_shift_max"]) != set(raw["local"])
        ):
            raise ValueError("Mismatched control inputs")
        for m in (2, 3):
            result = extra["sweep"][str(m)]
            if (
                result["coordinates"] != (n - h) * 8 * 128
                or not 0 <= result["max_abs_cost"] <= 1e-12
            ):
                raise ValueError("Incomplete sweep verification")
            out["sweep"].append(dict(model=mid, m=m, **result))
        timing = extra["timings"]
        if set(timing) != {"baseline", *PRIMARY} or any(
            item["max_abs"] != 0 for item in timing.values()
        ):
            raise ValueError("Packed K4 replay mismatch")
        for method in ("baseline", *PRIMARY):
            out["packed"].append(
                dict(
                    model=mid,
                    method=method,
                    **timing[method],
                    delta_ms=timing[method]["packed_ms"]
                    - timing["baseline"]["packed_ms"],
                )
            )
        z = np.array(
            [extra["order_nll_sums"][w["file"]] / 1023 for w in windows["test"]]
        )
        out["order_control"].append(
            dict(
                model=mid,
                method=winner,
                fp32_max_abs=max(extra["fp32_shift_max"].values()),
                order_test_ppl=math.exp(z.mean()),
                order_test_nll=z.mean(),
                **paired(scores["test"]["baseline"], z),
            )
        )
        out["paired"].append(
            dict(
                model=mid,
                split="test",
                control="order_only",
                variant=winner,
                **paired(z, scores["test"][winner]),
            )
        )
    return files


def publish_report(root: Path, dst: Path, models: list[str]) -> None:
    out = defaultdict(list)
    dst.mkdir(exist_ok=True, parents=True)
    for mid in models:
        files = analyze(root / mid, out)
        for f in files:
            publish(dst / mid / f, (root / mid / f).read_bytes())
        print("Verified", mid, out["execution"][-1], flush=True)
    for key, rows in out.items():
        _export(dst / (key + ".csv"), rows)
    plot(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    publish_report(args.root, args.output, args.model or ["qwen3_1_7b", "qwen3_4b"])
