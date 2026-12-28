# SPDX-License-Identifier: BSD-3-Clause
"""Run the Qwen quota DP and validation-only CTF search on each Llama replay."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_placement_common import METHODS, controls, finish, plan, record, tokens
from dp_placement_inputs import ARCHIVE, ROOT, TOOLS
from dp_sweep_evaluate import raw_path, verify_score
from dp_sweep_replay import replay
from dp_sweep_search import _simulate
from dp_sweep_summary import _rows
from llama_kv_attention import SHAPES
from llama_kv_report import verified_percentages
from llama_radius_evaluate import PRIOR, REPORT, verify
from llama_radius_model import load_model, reference_identity
from report_local_kv_scores import export_csv
from select_mixed_layers import OPTIONS, choose

RADIUS = ARCHIVE / "llama_radius_20261222"
SOURCE = ARCHIVE / "llama_kv_attention_20261208"


def dp_grid(costs: list) -> dict:
    # Always optimize the entire mask, even if a previous +/-2 edit has the same H.
    n = len(costs)
    if n not in (28, 32) or any(
        len(r) != 4 or any(not math.isfinite(x) or x < 0 for x in r) for r in costs
    ):
        raise ValueError("Invalid calibration table")
    restricted = [
        [
            math.inf if pair == (8, 2) else loss
            for pair, loss in zip(OPTIONS, row, strict=True)
        ]
        for row in costs
    ]
    return {
        f"h{h:02d}": plan("ctf", list(choose(restricted, h, n - 2 * h)))
        for h in range(n // 3 + 1)
    }


def archived(mid: str, split: str, name: str, p: dict, doc: dict) -> tuple[Path, dict]:
    prior = RADIUS / mid
    f = doc["file"]
    raw = raw_path(prior, split, name, f)
    (row,) = [
        r
        for r in _rows(REPORT / mid / "document_nll.csv")
        if r["split"] == split and r["plan"] == name and r["file"] == f
    ]
    checked(raw, row["raw_sha256"])
    values = read(raw)
    verify_score(
        values,
        dict(
            split=split,
            plan=name,
            config_hash=p["config_hash"],
            file=f,
            tokens_sha256=doc["tokens_sha256"],
            evaluation=digest(prior / "scoring_identity.json"),
            selection_sha256=digest(prior / "selection.json")
            if split == "test"
            else None,
        ),
    )
    if values["nll_sum"] != float(row["nll_sum"]):
        raise ValueError("Historical NLL mismatch")
    return raw, values


def evaluate(mid: str, root: Path, loaded: tuple | None = None) -> None:
    dest, source = root / mid, SOURCE / mid
    reference = reference_identity(source, PRIOR / mid)
    windows, old, identity = verify(RADIUS, mid, source, reference)
    prior = REPORT / mid / "scoring_identity.json"
    checked(RADIUS / mid / "scoring_identity.json", digest(prior))
    # The historical tuple of controls is serialized as a JSON array.
    identity["protocol"]["controls"] = list(identity["protocol"]["controls"])
    if identity != read(prior):
        raise ValueError("Runtime differs from Llama calibration")
    n, heads, _, _ = SHAPES[mid]
    verified_percentages(source, n, heads)
    scores = read(source / "relative_scores.json")
    grid = dp_grid(scores["relative_errors"])
    fixed = f"h{n // 4:02d}"
    if grid[fixed]["bits"] != old["fixed"]["bits"]:
        raise ValueError("Fixed must reproduce the archived mask")
    static = {k: plan(k, b) for k, b in controls(n).items()}
    sha = _freeze_json(
        dest / "identity.json",
        dict(
            model=mid,
            source=digest(prior),
            calibration_sha256=digest(source / "relative_scores.json"),
            grid=grid,
            controls=static,
            scripts={
                s: digest(TOOLS / s)
                for s in (
                    "dp_placement_common.py",
                    "dp_placement_llama.py",
                    "dp_sweep_replay.py",
                    "dp_sweep_search.py",
                    "select_mixed_layers.py",
                )
            },
        ),
    )
    model, macros = loaded if loaded is not None else load_model(source, mid, reference)
    val = tokens(RADIUS / "assets", windows["validation"])

    def measure(split: str, name: str, p: dict, docs: list, ids: dict) -> list:
        selection = digest(dest / "selection.json") if split == "test" else None
        match = next(
            (
                k
                for k, v in old.items()
                if v["config_hash"] == p["config_hash"] and v["bits"] == p["bits"]
            ),
            None,
        )
        rows = []
        if match and name != "parity":
            for doc in docs:
                path, loss = archived(mid, split, match, p, doc)
                rows.append(
                    record(mid, name, p, doc, "llama_radius_gpu/" + match, path, loss)
                )
            return rows
        keys = {
            d["file"]: dict(
                evaluation=sha,
                split=split,
                file=d["file"],
                tokens_sha256=d["tokens_sha256"],
                config_hash=p["config_hash"],
                selection_sha256=selection,
            )
            for d in docs
        }
        pending = [
            (name, f) for f in keys if not raw_path(dest, split, name, f).exists()
        ]
        counts = [m.calls for m in macros]
        for (_, f), stats in replay(model, {name: p}, ids, pending):
            _freeze_json(raw_path(dest, split, name, f), dict(**keys[f], **stats))
        if pending and (
            [list(m.state) for m in macros] != p["bits"]
            or any(
                m.calls != c + len(pending) for m, c in zip(macros, counts, strict=True)
            )
        ):
            raise ValueError(f"Executed precision disagrees with {name}")
        for doc in docs:
            f = doc["file"]
            raw = raw_path(dest, split, name, f)
            stats = read(raw)
            verify_score(stats, keys[f])
            rows.append(record(mid, name, p, doc, "new", raw, stats))
        return rows

    first = windows["validation"][0]
    ref = archived(mid, "validation", "fixed", grid[fixed], first)[1]
    witness = measure("validation", "parity", grid[fixed], [first], val)[0]
    if witness["nll_sum"] != ref["nll_sum"]:
        raise ValueError("The original model and current replay disagree")
    print(mid, "exact validation parity", witness["nll_sum"], flush=True)
    history = []

    class Validation(dict):
        """Provide the unchanged CTF rule with only the NLLs it requests."""

        def __missing__(self, key: str) -> float:
            batch = measure("validation", key, grid[key], windows["validation"], val)
            history.extend(batch)
            self[key] = math.fsum(r["nll_sum"] for r in batch) / 8184
            print(mid, "validation", key, self[key], batch[0]["source"], flush=True)
            return self[key]

        def __len__(self) -> int:
            return len(grid)

    validation = Validation()
    decision = _simulate("coarse_to_fine", validation)
    export_csv(dest / "validation.csv", history)
    _freeze_json(
        dest / "selection.json",
        dict(
            **decision,
            validation=dict(validation),
            evaluation=sha,
            validation_sha256=digest(dest / "validation.csv"),
        ),
    )
    print(mid, "frozen selection", decision, flush=True)
    plans = {**static, "fixed": grid[fixed], "ctf": grid[decision["winner"]]}
    docs = windows["test"]
    ids = tokens(RADIUS / "assets", docs)
    rows = {}
    for name in METHODS:
        batch = measure("test", name, plans[name], docs, ids)
        rows.update({(name, r["file"]): r for r in batch})
        print(mid, "test", name, batch[0]["source"], flush=True)
    finish(root, mid, plans, docs, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SHAPES)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    evaluate(args.model, args.root)
