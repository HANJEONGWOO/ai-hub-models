# SPDX-License-Identifier: BSD-3-Clause
"""Rebuild Phase 1 tables and figures from immutable GPU document summaries."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from adjacent_kv_inputs import checked
from cfkv_controls import JKQ, MODELS, SPLITS
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_placement_report import _export
from jkq_measure import restore
from refinement_data import publish
from rqcal_codec import GAINS, lut
from rqcal_data import MANIFEST_SHA256
from rqcal_figures import plot
from rqcal_measure import check_split, protocol, rows
from rqcal_prefix import PRIOR, ROOT, TAIL, previous
from rqcal_replay import DIAGNOSTICS, PATHS
from rqcal_stats import DRAWS, SEED, analyze, select
from rqcal_teacher import ALL

OUT = PRIOR.parent / "requantization_calibration_gpu"


def diagnostics(out: dict, mid: str, s: str, files: list, values: dict) -> None:
    z = values["diagnostics"]
    if z.shape != (len(files), 5, 5, len(DIAGNOSTICS)) or z[:, 2, :, :4].any():
        raise ValueError("Malformed diagnostics")
    np.testing.assert_array_equal(
        z[:, :, :, :5], np.broadcast_to(z[:, :, :1, :5], z[:, :, :, :5].shape)
    )
    for i, a in enumerate(GAINS):
        for j, b in enumerate(GAINS):
            tag = dict(model=mid, split=s, alpha=a, beta=b)
            block = z[:, i, j]
            for d, f in enumerate(files):
                vals = block[d]
                out["kv_documents"].append(
                    dict(
                        **tag,
                        file=f,
                        **dict(zip(DIAGNOSTICS, vals.tolist(), strict=True)),
                        key_mse_delta=vals[-2] - z[d, 2, 2, -2],
                        value_mse_delta=vals[-1] - z[d, 2, 2, -1],
                    )
                )
                scores = values["means"][d, i, j]
                record = dict(**tag, file=f, targets=1023)
                for path, (kl, nll) in zip(PATHS, scores, strict=True):
                    record[path + "_kl"] = float(kl)
                    record[path + "_nll"] = float(nll)
                    record[path + "_ppl"] = math.exp(nll)
                out["path_documents"].append(record)
            out["kv"].append(
                dict(
                    **tag,
                    documents=len(files),
                    **dict(zip(DIAGNOSTICS, block.mean(0).tolist(), strict=True)),
                    key_mse_delta=float((block[:, -2] - z[:, 2, 2, -2]).mean()),
                    value_mse_delta=float((block[:, -1] - z[:, 2, 2, -1]).mean()),
                )
            )


def audit_raw(
    folder: Path,
    sha: str,
    s: str,
    files: list,
    meta: dict,
    grid: dict,
    loss: np.ndarray,
) -> None:
    raw = folder / "raw" / s
    for i, f in enumerate(files):
        label = f"doc{i:02d}"
        checked(raw / (label + ".json"), meta["raw"][f])
        data, entry = restore(raw, label, sha)
        p = data["paths"]
        if p.shape != (5, 5, 4, 2, 1023) or entry["file"] != f or entry["split"] != s:
            raise ValueError("Raw target layout or document mismatch")
        np.testing.assert_array_equal(p.mean(-1, dtype=np.float64), grid["means"][i])
        np.testing.assert_array_equal(p[2, :, ::2], p[2, :, 1::2])
        np.testing.assert_array_equal(p[2, 2, 3, 1], loss[i])
        np.testing.assert_array_equal(data["diagnostics"], grid["diagnostics"][i])
        if (
            s == "calibration"
            and not i
            and data["direct"].tobytes().hex()
            != meta["audit"]["independent"]["logits_sha256"]
        ):
            raise ValueError("Independent logits mismatch")


def model_tables(root: Path, mid: str, out: dict, require_raw: bool) -> list:
    folder = root / mid
    done = read(folder / "complete.json")
    for f, h in done["hashes"].items():
        checked(folder / f, h)
    ident = done["identity"]
    checked(folder / "protocol.json", ident)
    if protocol(root, mid) != read(folder / "protocol.json"):
        raise ValueError("Changed scripts or data")
    old = read(folder / "identity.json")
    checked(PRIOR / mid / "complete.json", old["cfkv"])
    plan = old["plan"]
    bits = np.asarray(plan["bits"])
    if (
        plan["bits"][-2:] != TAIL[mid]
        or bits.sum() != 8 * len(bits)
        or len(bits) != MODELS[mid][0]
    ):
        raise ValueError("Invalid placement")
    cache_bytes = int((bits.sum() * 128 // 8 + 4 * len(bits)) * 8 * 1024)
    table = []
    for s in ALL:
        windows = (
            old["windows"][s]
            if s in SPLITS
            else read(root / "data" / "manifest.json")["documents"]
        )
        files = [d["file"] for d in windows]
        teacher, tm, base, bm = check_split(folder, ident, s, dict.fromkeys(files))
        grid, meta = restore(folder, "grid_" + s, ident)
        checked(folder / ("baseline_" + s + ".json"), meta["baseline"])
        if files != meta["documents"] or meta["forward_count"] != 90 * len(
            files
        ) + 10 * (s == "calibration"):
            raise ValueError("Unexpected selection inputs")
        loss = base["loss"][: len(files)]
        if s in SPLITS:
            np.testing.assert_array_equal(loss, previous(mid, s))
        if s == "calibration":
            np.testing.assert_allclose(
                teacher["loss"].sum(1, dtype=np.float64),
                read(JKQ / mid / "calibration.json")["reference"],
                rtol=1e-12,
                atol=0,
            )
            control = meta["audit"]
            if (
                control["independent"]["identical_nll"] != 1023
                or not control["future"]["earlier_outputs_equal"]
            ):
                raise ValueError("Missing numerical control")
        means = grid["means"]
        np.testing.assert_array_equal(
            means[:, 2, 2, 3, 1], loss.mean(1, dtype=np.float64)
        )
        np.testing.assert_array_equal(means[:, 2, :, 0::2], means[:, 2, :, 1::2])
        if require_raw:
            audit_raw(folder, ident, s, files, meta, grid, loss)
        diagnostics(out, mid, s, files, grid)
        table.extend(rows(mid, s, files, grid, teacher["local"]))
        if s == "calibration":
            selected = select(table)
            luts, chosen = restore(folder, "selected", ident)
            checked(folder / "grid_calibration.json", chosen["calibration"])
            if chosen["method_gain_percent"] != {
                m: list(g) for m, g in selected.items()
            }:
                raise ValueError("Non-calibration choice")
            for method, pair in selected.items():
                for i, g in enumerate(pair):
                    name = method + ("_alpha" if not i else "_beta")
                    values = luts[name]
                    if (
                        values.dtype != np.float16
                        or (np.diff(values) <= 0).any()
                        or not np.array_equal(values, -values[::-1])
                    ):
                        raise ValueError("Invalid FP16 symmetric LUT")
                    np.testing.assert_array_equal(
                        values, lut(int(bits[-2 + i, 1]), g, "cpu").numpy()
                    )
                    out["lut"].extend(
                        dict(
                            model=mid,
                            method=method,
                            layer=len(bits) - 2 + i,
                            vbits=bits[-2 + i, 1],
                            gain_percent=g,
                            index=j,
                            fp16=value,
                            hex16=f"{x:04x}",
                        )
                        for j, (value, x) in enumerate(
                            zip(values.tolist(), values.view(np.uint16), strict=True)
                        )
                    )
        out["execution"].append(
            dict(
                model=mid,
                split=s,
                documents=len(files),
                targets=1023 * len(files),
                paths=meta["forward_count"],
                vocabulary=meta["vocab"],
                baseline_seconds=bm["seconds"],
                prefix_seconds=bm["prefix_s"],
                teacher_seconds=tm["seconds"],
                grid_seconds=grid["times"].sum(),
                combined_seconds=bm["seconds"] + tm["seconds"] + grid["times"].sum(),
                baseline_peak_bytes=bm["peak_bytes"],
                teacher_peak_bytes=tm["peak_bytes"],
                grid_peak_bytes=grid["peaks"].max(),
                peak_bytes=max(bm["peak_bytes"], tm["peak_bytes"], grid["peaks"].max()),
                kv_bytes=cache_bytes,
                decoder_pair_bytes=sum(2 * (1 << int(v)) for v in bits[-2:, 1]),
                extra_kv_bytes=0,
            )
        )
        out["checks"].append(
            dict(
                model=mid,
                split=s,
                windows=len(files),
                baseline_ppl=math.exp(loss.mean(dtype=np.float64)),
                teacher_ppl=math.exp(teacher["loss"].mean(dtype=np.float64)),
                matched_prior_targets=loss.size if s in SPLITS else 0,
                matched_d1q_targets=loss.size,
                alpha_zero_max_abs=float(
                    abs(means[:, 2, :, 0::2] - means[:, 2, :, 1::2]).max()
                ),
                independent=meta["audit"].get("independent", {}).get("logits_sha256"),
                future_cut=meta["audit"].get("future", {}).get("cut"),
            )
        )
    analyze(mid, table, out)
    for s in ALL:
        candidates = [
            c
            for c in out["candidates"]
            if c["model"] == mid and c["split"] == s and c["alpha"]
        ]
        n = sum(c["documents"] for c in candidates)
        flips = sum(c["benefit_to_harm"] + c["harm_to_benefit"] for c in candidates)
        effects = [
            x
            for x in out["effects"]
            if x["split"] == s and x["model"] == mid and x["alpha"]
        ]
        documents = n // len(candidates)
        draws = np.random.default_rng(SEED).integers(documents, size=(DRAWS, documents))
        rates = (
            np.array([x["reversal"] for x in effects], float)
            .reshape(len(candidates), documents)
            .mean(0)
        )
        # Resample documents with their entire grid, keeping candidate correlations.
        lo, hi = np.percentile(100 * rates[draws].mean(1), [2.5, 97.5])
        stable = 0
        for c in candidates:
            doc = [
                x for x in effects if (x["alpha"], x["beta"]) == (c["alpha"], c["beta"])
            ]
            intervals = {}
            for key in ("hf", "hq", "i_rq"):
                vals = np.array([x[key] for x in doc])
                lower, upper = np.percentile(vals[draws].mean(1), [2.5, 97.5])
                intervals[key + "_lower95"], intervals[key + "_upper95"] = lower, upper
            opposite = bool(
                (intervals["hf_lower95"] > 0 and intervals["hq_upper95"] < 0)
                or (intervals["hq_lower95"] > 0 and intervals["hf_upper95"] < 0)
            )
            stable += int(opposite)
            out["history_intervals"].append(
                dict(
                    model=mid,
                    split=s,
                    alpha=c["alpha"],
                    beta=c["beta"],
                    hf=c["hf"],
                    hq=c["hq"],
                    i_rq=c["i_rq"],
                    **intervals,
                    opposite_intervals=opposite,
                )
            )
        out["reversals"].append(
            dict(
                model=mid,
                split=s,
                nonzero_candidates=len(candidates),
                mean_reversals=sum(c["hf"] * c["hq"] < 0 for c in candidates),
                document_pairs=n,
                flips=flips,
                reversal_pct=100 * flips / n,
                reversal_lower95=lo,
                reversal_upper95=hi,
                opposite_intervals=stable,
                median_abs_hf=np.median([abs(x["hf"]) for x in effects]),
                median_abs_hq=np.median([abs(x["hq"]) for x in effects]),
                median_abs_i_rq=np.median([abs(x["i_rq"]) for x in effects]),
                benefit_to_harm=sum(c["benefit_to_harm"] for c in candidates),
                harm_to_benefit=sum(c["harm_to_benefit"] for c in candidates),
                ties=sum(c["ties"] for c in candidates),
            )
        )
    return [*done["hashes"], "complete.json"]


def report(root: Path, dst: Path, require_raw: bool) -> None:
    checked(root / "data" / "manifest.json", MANIFEST_SHA256)
    out = defaultdict(list)
    models = {m: model_tables(root, m, out, require_raw) for m in MODELS}
    publish(
        dst / "data" / "manifest.json", (root / "data" / "manifest.json").read_bytes()
    )
    for mid, files in models.items():
        for name in files:
            publish(dst / mid / name, (root / mid / name).read_bytes())
    for name, items in out.items():
        _export(dst / (name + ".csv"), items)
    plot(dst, out)
    _freeze_json(
        dst / "outputs.json",
        dict(
            data=MANIFEST_SHA256,
            runs={m: digest(dst / m / "complete.json") for m in MODELS},
            tables={name: digest(dst / (name + ".csv")) for name in out},
            figures={p.name: digest(p) for p in sorted(dst.glob("*.png"))},
        ),
    )
    for row in out["summary"]:
        if row["split"] in ("test", "heldout"):
            print(
                *(
                    row[k]
                    for k in (
                        "model",
                        "split",
                        "method",
                        "alpha",
                        "beta",
                        "ppl",
                        "kl",
                        "ppl_reduction_pct",
                    )
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check-raw", action="store_true")
    a = parser.parse_args()
    report(a.root, a.out, a.check_raw)
