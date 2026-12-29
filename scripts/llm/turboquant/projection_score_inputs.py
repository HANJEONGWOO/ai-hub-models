# SPDX-License-Identifier: BSD-3-Clause
"""Audit existing GPU NLLs and index them by split, exact KV mask and token file."""

from __future__ import annotations

import math

from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from dp_placement_common import plan, tokens
from dp_placement_inputs import ARCHIVE, DATA, DP, OUT, REPORTS, ROOT, TOOLS
from dp_placement_publish import audit_model
from dp_sweep_evaluate import raw_path, verify_score
from dp_sweep_summary import SPLITS, _rows, validated

RADIUS = ARCHIVE / "llama_radius_20261222"
SOURCE = ARCHIVE / "llama_kv_attention_20261208"
METHODS = ("attention", "projection")


def check_grid(grids: dict, reference: dict) -> dict:
    """Require the archived DP grid and the same H/M/L quota at every H."""
    n = len(reference["h00"]["bits"])
    if set(grids) != set(METHODS) or grids["attention"] != reference:
        raise ValueError("Original attention grid changed")
    unique = {}
    for grid in grids.values():
        if set(grid) != {f"h{h:02d}" for h in range(n // 3 + 1)}:
            raise ValueError("Incomplete budget grid")
        for name, p in grid.items():
            bits, h = p["bits"], int(name[1:])
            if (
                len(bits) != n
                or [bits.count(b) for b in ([8, 4], [4, 4], [4, 2])]
                != [h, n - 3 * h, 2 * h]
                or plan("ctf", bits) != p
                or unique.setdefault(p["config_hash"], p) != p
            ):
                raise ValueError(f"Invalid mask or budget at {name}")
    if grids["attention"]["h00"] != grids["projection"]["h00"]:
        raise ValueError("K4/V4 control changed")
    return unique


def remember(cache: dict, key: tuple, row: dict, source: str) -> None:
    item = dict(
        nll_sum=float(row["nll_sum"]), raw_sha256=row["raw_sha256"], source=source
    )
    if cache.setdefault(key, item)["nll_sum"] != item["nll_sum"]:
        raise ValueError(f"Conflicting scores for {key}")


def _qwen(mid: str, original: dict, cache: dict) -> tuple:
    folder = DP / mid
    prior = ARCHIVE / "dp_sweep_20261226" / mid
    identity = read(ROOT / mid / "source.json")["dp_identity"]
    for path in (prior, folder):
        checked(path / "evaluation_identity.json", identity)
    meta = read(folder / "evaluation_identity.json")
    for name, sha in meta["scripts"].items():
        checked(TOOLS / name, sha)
    checked(folder / "plans.json", meta["plans_sha256"])
    checked(folder / "windows.json", meta["windows_sha256"])
    windows = read(folder / "windows.json")
    historical, _, _, _ = validated(folder)
    baseline = {k: plan("ctf", p["bits"]) for k, p in historical.items()}
    if original["plans"]["ctf"] != baseline[original["search"]["winner"]]:
        raise ValueError("Different Qwen CTF winner")
    # Include the two older +/-2 and flexible allocation archives. They share
    # evaluation windows but a radius edit need not equal the DP mask at that H.
    studies = [
        (
            "dp_sweep_gpu",
            prior,
            identity,
            {**historical, **read(DATA / mid / "plans.json")},
        )
    ]
    for study, root in (
        ("radius_kv_gpu", ARCHIVE / "radius_kv_20261208" / mid),
        ("flexible_gain_kv_gpu", DATA / mid),
    ):
        archive = read(REPORTS / study / mid / "scoring_identity.json")
        sha = checked(root / "evaluation_identity.json", archive["identity_sha256"])
        checked(root / "plans.json", archive["plans_sha256"])
        if (
            archive["runtime"] != meta["source"]["runtime"]
            or archive["model_scorer_sha256"] != meta["source"]["model_scorer_sha256"]
        ):
            raise ValueError("Different archived Qwen NLL environment")
        studies.append((study, root, sha, read(root / "plans.json")))
    docs = {(s, d["file"]): d["tokens_sha256"] for s in SPLITS for d in windows[s]}
    for study, root, sha, plans in studies:
        hashes = {
            name: plan("ctf", p["bits"])["config_hash"] for name, p in plans.items()
        }
        for row in _rows(REPORTS / study / mid / "document_nll.csv"):
            s, f, name = row["split"], row["file"], row["plan"]
            key = (s, hashes[name], f)
            if key in cache or row["tokens_sha256"] != docs[s, f]:
                continue
            if (
                row.get("config_hash", hashes[name]) != hashes[name]
                or plans[name]["config_hash"] != hashes[name]
            ):
                raise ValueError("Invalid Qwen archive mask")
            path = raw_path(root, s, name, f)
            checked(path, row["raw_sha256"])
            value = read(path)
            verify_score(
                value,
                dict(
                    stage=s,
                    plan=hashes[name],
                    file=f,
                    tokens_sha256=docs[s, f],
                    evaluation=sha,
                ),
            )
            if value["nll_sum"] != float(row["nll_sum"]):
                raise ValueError(f"Published loss changed for {path}")
            remember(cache, key, row, f"{study}/{name}")
    return baseline, windows, DATA / mid / "assets"


def _llama(mid: str, original: dict, cache: dict) -> tuple:
    folder, prior = REPORTS / "llama_radius_gpu" / mid, RADIUS / mid
    checked(prior / "scoring_identity.json", original["source_sha256"])
    identity = read(prior / "scoring_identity.json")
    checked(RADIUS / "data_manifest.json", identity["data_manifest_sha256"])
    checked(prior / "plans.json", identity["plans_sha256"])
    checked(prior / "selection.json", digest(folder / "selection.json"))
    for name, sha in identity["code_sha256"].items():
        checked(TOOLS / name, sha)
    windows = read(RADIUS / "data_manifest.json")["windows"]
    plans = read(prior / "plans.json")["plans"]
    grid = read(ROOT / mid / "identity.json")["grid"]
    docs = {(s, d["file"]): d["tokens_sha256"] for s in SPLITS for d in windows[s]}
    for row in _rows(folder / "document_nll.csv"):
        s, f, name = row["split"], row["file"], row["plan"]
        key = (s, row["config_hash"], f)
        if key in cache:
            continue
        if (
            plan("ctf", plans[name]["bits"])["config_hash"] != key[1]
            or row["tokens_sha256"] != docs[s, f]
        ):
            raise ValueError("Invalid Llama archive mask or tokens")
        path = raw_path(prior, s, name, f)
        checked(path, row["raw_sha256"])
        value = read(path)
        verify_score(
            value,
            dict(
                split=s,
                plan=name,
                file=f,
                tokens_sha256=docs[s, f],
                config_hash=key[1],
                evaluation=original["source_sha256"],
                selection_sha256=digest(prior / "selection.json")
                if s == "test"
                else None,
            ),
        )
        if value["nll_sum"] != float(row["nll_sum"]):
            raise ValueError(f"Published loss changed for {path}")
        remember(cache, key, row, f"llama_radius_gpu/{name}")
    return grid, windows, RADIUS / "assets"


def historical(mid: str) -> tuple:
    """CPU-only audit, including the three published control PPLs and all raw hashes."""
    original, test, validation = audit_model(ROOT, mid)
    if original != read(OUT / "manifest.json")[mid]:
        raise ValueError("Control or scoring identity changed")
    cache = {}
    for split, source, table in (
        ("validation", validation, "llama_validation.csv"),
        ("test", test, "document_nll.csv"),
    ):
        if source != [r for r in _rows(OUT / table) if r["model"] == mid]:
            raise ValueError("Published document rows changed")
        for row in source:
            remember(
                cache,
                (split, row["config_hash"], row["file"]),
                row,
                "dp_placement_gpu/" + row["method"],
            )
    grid, windows, assets = (_qwen if mid.startswith("qwen") else _llama)(
        mid, original, cache
    )
    check_grid(dict.fromkeys(METHODS, grid), grid)
    ids = {s: tokens(assets, windows[s]) for s in SPLITS}
    (base,) = (r for r in _rows(OUT / "k4v4_vs_ctf.csv") if r["model"] == mid)
    (boundary,) = (
        r
        for r in _rows(OUT / "summary.csv")
        if r["model"] == mid and r["method"] == "boundary"
    )
    controls = {}
    for name, mask, expected in (
        ("k4v4", grid["h00"], base["k4v4_ppl"]),
        ("boundary", original["plans"]["boundary"], boundary["ppl"]),
        ("ctf", original["plans"]["ctf"], base["ctf_ppl"]),
    ):
        controls[name] = math.exp(
            math.fsum(
                cache["test", mask["config_hash"], f]["nll_sum"] for f in ids["test"]
            )
            / 8184
        )
        if not math.isclose(controls[name], float(expected), rel_tol=1e-12):
            raise ValueError(f"Control PPL mismatch {mid}/{name}")
    counts = {
        s: sum(
            all((s, p["config_hash"], f) in cache for f in ids[s])
            for p in grid.values()
        )
        for s in SPLITS
    }
    print(mid, "audited baseline", controls, "available H counts", counts, flush=True)
    return grid, windows, ids, cache, controls
