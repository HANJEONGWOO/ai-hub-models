# SPDX-License-Identifier: BSD-3-Clause
"""Rebuild both models' counterfactual results from hash-checked token arrays."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from adjacent_kv_inputs import checked
from cfkv_controls import (
    ENDPOINTS,
    JKQ,
    MODELS,
    ROOT,
    SPLITS,
    archive,
    check_controls,
)
from cfkv_figures import plot
from cfkv_measure import load_split, protocol
from cfkv_stats import DRAWS, SEED, analyze
from compare_cross_model_budgets import digest, read
from dp_placement_report import _export
from jkq_measure import restore
from kv_plot_utils import rows
from refinement_data import publish


def positions(mid: str, split: str, data: dict, out: dict) -> None:
    for start in range(0, 1023, 64):
        end = min(start + 64, 1023)
        section = {k: data[k][:, start:end] for k in ("G0", "G1", "H0", "H1", "R1")}
        out["positions"].append(
            dict(
                model=mid,
                split=split,
                start=start,
                last=end - 1,
                targets=section["R1"].size,
                **{k: float(z.mean()) for k, z in section.items()},
                U=float(np.maximum(0, section["R1"]).mean()),
            )
        )


def transfer(mid: str, out: dict) -> None:
    """Follow the strongest calibration association unchanged into other splits."""
    data = {
        (r["split"], r["feature"], r["head"]): r
        for r in out["correlations"]
        if r["model"] == mid
    }
    for group in ("aggregate", "head"):
        eligible = [
            r
            for (s, _, h), r in data.items()
            if s == "calibration"
            and ((h is None) == (group == "aggregate"))
            and r["spearman"] is not None
        ]
        if not eligible:
            continue
        top = max(eligible, key=lambda r: abs(r["spearman"]))
        for split in SPLITS:
            out["transfer"].append(
                dict(group=group, **data[split, top["feature"], top["head"]])
            )


def rank_diagnostic(x: np.ndarray, robust: np.ndarray) -> dict:
    """How often does a robustly positive query rank above a non-positive one?

    Pair counts between documents allow paired bootstrap without expanding
    repeated queries. Tied scores get half a win. No action is taken.
    """
    if robust.shape != x.shape or robust.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected aligned document by query features")
    positive = [a[b > 0] for a, b in zip(x, robust, strict=True)]
    other = [np.sort(a[b <= 0]) for a, b in zip(x, robust, strict=True)]
    wins = np.array(
        [
            [
                (
                    np.searchsorted(b, a, "left").sum()
                    + np.searchsorted(b, a, "right").sum()
                )
                / 2
                for b in other
            ]
            for a in positive
        ]
    )
    pairs = np.outer(list(map(len, positive)), list(map(len, other)))
    if not pairs.sum():
        return dict(auc=None, lower95=None, upper95=None)
    n = len(x)
    draw = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    count = (draw[..., None] == np.arange(n)).sum(axis=1)
    total = ((count @ pairs) * count).sum(axis=1)
    valid = total > 0
    sampled = ((count @ wins) * count).sum(axis=1)[valid] / total[valid]
    lo, hi = np.percentile(sampled, [2.5, 97.5])
    return dict(
        auc=float(wins.sum() / pairs.sum()), lower95=float(lo), upper95=float(hi)
    )


def compare_ranks(mid: str, data: dict, out: dict) -> None:
    """Orient only by the same calibration Spearman value used in transfer."""
    direction = {}
    for row in out["transfer"]:
        if row["model"] != mid:
            continue
        group, split = row["group"], row["split"]
        if split == "calibration":
            direction[group] = 1 if row["spearman"] >= 0 else -1
        x = data[split][row["feature"]]
        if row["head"] is not None:
            x = x[..., row["head"]]
        out["ranks"].append(
            dict(
                model=mid,
                split=split,
                group=group,
                feature=row["feature"],
                head=row["head"],
                direction=direction[group],
                **rank_diagnostic(direction[group] * x, data[split]["R1"]),
            )
        )


def collect(folder: Path, out: dict) -> tuple:
    mid = folder.name
    n, k4, first, _ = MODELS[mid]
    manifest = read(folder / "complete.json")
    if manifest["model"] != mid or read(folder / "protocol.json") != protocol(folder):
        raise ValueError("Wrong model or protocol")
    required = {
        "identity",
        "controls",
        "protocol",
        "probe",
        *SPLITS,
        *(s + "_features" for s in SPLITS),
    }
    if set(manifest["hashes"]) != {s + ".json" for s in required}:
        raise ValueError("Unexpected manifest entries")
    for name, sha in manifest["hashes"].items():
        checked(folder / name, sha)
    control = check_controls(folder, mid)
    old, original = archive(mid)
    probe, probe_meta = restore(folder, "probe", digest(folder / "protocol.json"))
    previous = {
        (r["split"], r["method"], r["file"]): r
        for r in rows(JKQ / "documents.csv")
        if r["model"] == mid
    }
    data = {}
    plan = old["plan"]
    cache_bytes = plan["cache_bytes"]
    if cache_bytes != n * 1024 * 8 * 132:
        raise ValueError("Changed nominal KV size")
    for split in SPLITS:
        values, meta = load_split(folder, split, original)
        docs = meta["documents"]
        if split == "calibration":
            if probe_meta["documents"] != docs[:1] or set(probe) != set(values):
                raise ValueError("Unmatched calibration probe")
            for key, x in probe.items():
                np.testing.assert_array_equal(x, values[key][:1])
        analyze(mid, split, docs, values, out)
        positions(mid, split, values, out)
        data[split] = values
        for row, d in zip(
            out["documents"][-len(docs) :], old["windows"][split], strict=True
        ):
            if row["file"] != d["file"]:
                raise ValueError("Scoring order changed")
            row.update(title=d["title"], tokens_sha256=d["tokens_sha256"])
            if split == "calibration":
                continue
            for path, method in ENDPOINTS.items():
                r = previous[split, method, row["file"]]
                error = row[path + "_sum"] - float(r["nll_sum"])
                if row["tokens_sha256"] != r["tokens_sha256"] or abs(error) > 1e-10:
                    raise ValueError("Different JKQ document losses")
                out["reproduction"].append(
                    dict(
                        model=mid,
                        split=split,
                        path=path,
                        file=row["file"],
                        tokens_sha256=row["tokens_sha256"],
                        jkq_sum=r["nll_sum"],
                        replay_sum=row[path + "_sum"],
                        delta_sum=error,
                        exact_token_matches=row["targets"],
                    )
                )
        t = control["times"].get(split, {})
        out["execution"].append(
            dict(
                model=mid,
                split=split,
                config_hash=plan["config_hash"],
                first_k4=first,
                k4_layers=k4,
                control_seconds=t.get("seconds"),
                control_peak_bytes=t.get("peak_bytes"),
                replay_seconds=meta["seconds"],
                replay_peak_bytes=meta["peak_bytes"],
                packed_kv_bytes=cache_bytes,
                fp16_sidecar_bytes=k4 * 8 * 128 * 2,
                oracle_replacement_delta_bytes=k4 * 8 * (128 * 2 - 66),
                policy_evaluated=False,
            )
        )
    transfer(mid, out)
    compare_ranks(mid, data, out)
    out["checks"].append(
        dict(
            model=mid,
            document=probe_meta["documents"][0],
            probes=" ".join(map(str, probe_meta["exact_single_queries"])),
            same_policy=" ".join(probe_meta["exact_same_policy"]),
            unchanged_hidden_rows=probe_meta["exact_prefix_hidden"],
            unchanged_nll_count=probe_meta["exact_prefix_losses"],
            unchanged_feature_rows=probe_meta["exact_prefix_features"],
            seconds=probe_meta["seconds"],
            peak_bytes=probe_meta["peak_bytes"],
            model_loading_seconds=probe_meta["loading_seconds"],
        )
    )
    names = [
        "complete.json",
        *manifest["hashes"],
        *(s + ".npz" for s in sorted(required - {"identity", "protocol"})),
    ]
    return data, names


def report(root: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    out = defaultdict(list)
    data = {}
    for mid in MODELS:
        folder = root / mid
        data[mid], names = collect(folder, out)
        for name in names:
            publish(dst / mid / name, (folder / name).read_bytes())
        print("Verified", mid, flush=True)
    for table, records in out.items():
        _export(dst / (table + ".csv"), records)
    plot(dst, data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    report(args.root, args.output)
