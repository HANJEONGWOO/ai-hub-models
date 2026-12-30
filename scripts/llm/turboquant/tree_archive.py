# SPDX-License-Identifier: BSD-3-Clause
"""Check raw NLLs and reproduce the entire tree, budget curves and paired analyses."""

from __future__ import annotations

import argparse
import hashlib
import math
from collections import Counter
from itertools import combinations, product
from pathlib import Path

import numpy as np
from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from dp_placement_report import MODELS, _export
from kv_plot_utils import rows
from refinement_data import publish
from tree_costs import design, mask, matrices, optimize, pairs, singles
from tree_report import PRIOR, TIERS, collect


def read_batches(folder: Path, records: list, identity: str) -> dict:
    """Validate checkpoint dependencies before interpreting any scores."""
    data = {}
    for r in records:
        phase = r["phase"]
        expected = digest(folder / "selection.json") if phase == "test" else identity
        raw = folder / "raw" / r["file"]
        checked(raw, r["sha256"])
        with np.load(raw, allow_pickle=False) as source:
            keys = [tuple(row) for row in source["keys"].tolist()]
            values = source["losses"]
            shape = (len(keys), 1023) if phase == "single" else (len(keys),)
            if (
                str(source["identity"]) != expected
                or r["identity"] != expected
                or r["requests"] != len(keys)
                or values.shape != shape
                or not np.isfinite(values).all()
                or (values < 0).any()
            ):
                raise ValueError(f"Invalid checkpoint {raw}")
            for (m, f), v in zip(keys, values, strict=True):
                if (phase, m, f) in data:
                    raise ValueError(f"Duplicate {phase} checkpoint")
                data[phase, m, f] = (v, r["sha256"])
    return data


def audited_calibration(folder: Path, identity: str, base: dict) -> dict:
    mid = folder.name
    cal = read(folder / "calibration.json")
    rec = cal["records"]
    data = read_batches(folder, rec, identity)
    n = len(base["h00"]["bits"])
    docs = cal["documents"]
    if (
        cal["identity"] != identity
        or len(set(docs)) != 8
        or set(docs) != set(read(folder / "identity.json")["tokens"]["calibration"])
    ):
        raise ValueError("Calibration windows changed")
    vectors = {m: np.stack([data["single", m, f][0] for f in docs]) for m in singles(n)}
    for m in singles(n):
        for f in docs:
            data.pop(("single", m, f))
    parity = read(folder / "parity.json")
    probe = vectors["M" * n][docs.index(parity["file"])]
    if (
        parity["identity"] != identity
        or parity["maximum_error"] != 0
        or hashlib.sha256(probe.tobytes()).hexdigest()
        != parity["token_sha256"]["M" * n]
    ):
        raise ValueError("Direct M replay differs from batch")
    f0, unary, scores, tree, adjacent, groups = design(n, vectors)
    frozen = read(folder / "design.json")
    if tree != list(map(tuple, frozen["tree"])) or f0 != frozen["f0"]:
        raise ValueError("Changed maximum spanning tree or baseline")
    np.testing.assert_allclose(scores, frozen["scores"], rtol=1e-12, atol=1e-16)
    np.testing.assert_array_equal(unary, frozen["unary"])
    joint = {}
    raw = []
    for k, v in vectors.items():
        for f, x in zip(docs, v, strict=True):
            raw.append(
                dict(
                    model=mid,
                    phase="single",
                    mask=k,
                    file=f,
                    nll_sum=float(x.astype(np.float64).sum()),
                )
            )
    for phase, edges in groups.items():
        if edges != list(map(tuple, frozen["groups"][phase])):
            raise ValueError("Inconsistent shared edge list")
        for k in pairs(n, edges):
            values = [float(data.pop((phase, k, f))[0]) for f in docs]
            joint[k] = math.fsum(values) / 8184
            raw.extend(
                dict(model=mid, phase=phase, mask=k, file=f, nll_sum=v)
                for f, v in zip(docs, values, strict=True)
            )
    if data:
        raise ValueError("Unexpected calibration probes")
    chain = matrices(unary, f0, adjacent, joint)
    selected = matrices(unary, f0, tree, joint)
    grids, costs = optimize(base, f0, unary, chain, selected)
    if grids != read(folder / "plans.json") or costs != read(folder / "costs.json"):
        raise ValueError("DP did not reproduce the reported masks")
    info = []
    for i, j in combinations(range(n), 2):
        info.append(
            dict(
                model=mid,
                i=i,
                j=j,
                score=scores[i, j],
                adjacent=int((i, j) in chain),
                tree=int((i, j) in selected),
            )
        )
    entries = [
        dict(model=mid, layer=i, tier=c, f0=f0, nll=f0 + u, delta_nll=u)
        for i, layer in enumerate(unary)
        for c, u in zip("LMH", layer, strict=True)
    ]
    interactions = []
    for (i, j), mat in sorted((chain | selected).items()):
        for a, b in product((0, 2), repeat=2):
            x, y = "LMH"[a], "LMH"[b]
            interactions.append(
                dict(
                    model=mid,
                    i=i,
                    j=j,
                    a=x,
                    b=y,
                    interaction=mat[a, b],
                    joint_nll=joint[mask(n, (i, x), (j, y))],
                    adjacent=int((i, j) in chain),
                    tree=int((i, j) in selected),
                )
            )
    prior = read(PRIOR / mid / "calibration.json")["attention"]
    timings = [
        dict(
            model=mid,
            method="A",
            plans=1,
            documents=8,
            seconds=prior["elapsed_s"],
            peak_bytes=prior["peak_allocated_bytes"],
            source="archived",
        )
    ]
    for m, phases in [
        ("B", ("single",)),
        ("C", ("single", "shared", "adjacent")),
        ("D", ("single", "shared", "tree")),
    ]:
        relevant = [r for r in rec if r["phase"] in phases]
        count = sum(r["requests"] for r in relevant)
        if count != 8 * (1 + 2 * n + (0 if m == "B" else 4 * (n - 1))):
            raise ValueError("Wrong calibration cost")
        timings.append(
            dict(
                model=mid,
                method=m,
                plans=count // 8,
                documents=count,
                seconds=math.fsum(r["seconds"] for r in relevant),
                peak_bytes=max(r["peak_bytes"] for r in relevant),
                source="measured" if m == "B" else "sum_of_measured_stages",
            )
        )
    return dict(
        calibration=timings,
        calibration_nll=raw,
        edges=info,
        unary=entries,
        interactions=interactions,
    )


def active_edges(tables: dict, summary: dict) -> list[dict]:
    """Only edges whose endpoints both differ from M can enter the objective."""
    interactions = {
        (r["i"], r["j"], r["a"], r["b"]): r["interaction"]
        for r in tables["interactions"]
    }
    selected = {r["method"]: r["ctf_h"] for r in summary["search"]}
    output = []
    for method, kind in (("C", "adjacent"), ("D", "tree")):
        edges = [(e["i"], e["j"]) for e in tables["edges"] if e[kind]]
        degree = Counter(x for e in edges for x in e)
        hub = min(degree, key=lambda i: (-degree[i], i))
        for row in summary["budgets"]:
            if row["method"] != method:
                continue
            mask = row["mask"]
            active = [(i, j) for i, j in edges if "M" not in (mask[i], mask[j])]
            output.append(
                dict(
                    model=row["model"],
                    method=method,
                    h=row["h"],
                    selected=int(row["h"] == selected[method]),
                    total_edges=len(edges),
                    active_edges=len(active),
                    active_nonadjacent=sum(j > i + 1 for i, j in active),
                    max_degree_layer=hub,
                    max_degree=degree[hub],
                    hub_precision=mask[hub],
                    signed_correction=math.fsum(
                        interactions[i, j, mask[i], mask[j]] for i, j in active
                    ),
                )
            )
    return output


def audit(folder: Path) -> dict:
    mid = folder.name
    manifest = read(folder / "complete.json")
    identity = checked(folder / "identity.json", manifest["identity"])
    for name, h in manifest["hashes"].items():
        checked(folder / name, h)
    env = read(folder / "identity.json")
    for name, h in env["prior"].items():
        checked(PRIOR / mid / name, h)
    prior_cal = read(PRIOR / mid / "calibration.json")
    checked(PRIOR / mid / "errors.csv", prior_cal["files"]["errors.csv"])
    old = read(PRIOR / mid / "scoring_identity.json")
    if (
        env["model"] != mid
        or old["cuda_source"] != env["runtime"]
        or len({x for docs in env["tokens"].values() for x in docs.values()}) != 24
        or env["tokens"]["calibration"] != prior_cal["tokens"]
        or any(env["tokens"][s] != v for s, v in old["tokens"].items())
    ):
        raise ValueError("Model or token identity changed")
    base = read(PRIOR / mid / "plans.json")["attention"]
    tables = audited_calibration(folder, identity, base)
    score = read(folder / "scoring.json")
    measured = read_batches(folder, score["records"], identity)
    masks = {
        p["config_hash"]: "".join(TIERS[tuple(b)] for b in p["bits"])
        for g in read(folder / "plans.json").values()
        for p in g.values()
    }
    current = rows(folder / "document_nll.csv")
    previous = {
        (r["split"], r["config_hash"], r["file"]): float(r["nll_sum"])
        for r in rows(PRIOR / mid / "document_nll.csv")
    }
    seen = set()
    for r in current:
        split, sha, f = r["split"], r["config_hash"], r["file"]
        key = split, masks[sha], f
        if r["source"] == "new":
            if measured[key] != (float(r["nll_sum"]), r["raw_sha256"]):
                raise ValueError("Mismatch with raw GPU NLL")
            seen.add(key)
        elif (split, sha, f) in previous:
            if previous[split, sha, f] != float(r["nll_sum"]):
                raise ValueError("Previously reported NLL changed")
        else:
            origin, name = r["source"].split("/")
            (source,) = [
                s
                for s in rows(PRIOR.parent / origin / mid / "document_nll.csv")
                if s["plan"] == name and s["file"] == f and s["split"] == split
            ]
            if (
                source["tokens_sha256"] != r["tokens_sha256"]
                or source["raw_sha256"] != r["raw_sha256"]
                or float(source["nll_sum"]) != float(r["nll_sum"])
            ):
                raise ValueError("Earlier cached candidate mismatch")
    if (
        seen != measured.keys()
        or score["identity"] != identity
        or len(masks) != score["unique_masks"]
    ):
        raise ValueError("Incomplete results")
    cal = read(folder / "calibration.json")["records"]
    count = sum(r["requests"] for r in cal)
    execution = dict(
        model=mid,
        shared_edges=sum(e["adjacent"] * e["tree"] for e in tables["edges"]),
        calibration_unique_plans=count // 8,
        calibration_documents=count,
        calibration_seconds=math.fsum(r["seconds"] for r in cal),
        evaluation_masks=len(masks),
        evaluation_new=len(measured),
        evaluation_reused=len(masks) * 16 - len(measured),
        evaluation_seconds=math.fsum(r["seconds"] for r in score["records"]),
        peak_bytes=max(r["peak_bytes"] for r in cal + score["records"]),
    )
    summary = collect(folder.parent, mid)
    if summary["summary"][0] != manifest["summary"]:
        raise ValueError("Recomputed summary disagrees")
    return dict(
        **summary,
        **tables,
        execution=[execution],
        document_nll=current,
        active_edges=active_edges(tables, summary),
    )


def archive(root: Path, output: Path, models: tuple = MODELS) -> None:
    accumulated = []
    for mid in models:
        folder = root / mid
        tables = audit(folder)
        accumulated.append(tables)
        for name in (*read(folder / "complete.json")["hashes"], "complete.json"):
            publish(output / mid / name, (folder / name).read_bytes())
        for name in ("calibration.json", "scoring.json"):
            for row in read(folder / name)["records"]:
                f = Path("raw") / row["file"]
                publish(output / mid / f, (folder / f).read_bytes())
        for key in ("budgets", "unary", "interactions", "edges"):
            _export(output / mid / (key + ".csv"), tables[key])
        print("Verified", mid, tables["execution"][0], flush=True)
    for k in accumulated[0]:
        _export(output / (k + ".csv"), [r for t in accumulated for r in t[k]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    archive(args.root, args.output, (args.model,) if args.model else MODELS)
