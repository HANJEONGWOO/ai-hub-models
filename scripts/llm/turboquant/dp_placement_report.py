# SPDX-License-Identifier: BSD-3-Clause
"""Pool matched GPU test losses and bootstrap paired NLL differences by document."""

from __future__ import annotations

import argparse
import csv
import io
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

MODELS = (
    "qwen3_1_7b",
    "qwen3_4b",
    "qwen3_8b",
    "llama_v3_2_3b_instruct",
    "llama_v3_1_8b_instruct",
)
METHODS = ("odd", "boundary", "fixed", "ctf")
PAIRS = (
    ("fixed", "odd"),
    ("fixed", "boundary"),
    ("ctf", "odd"),
    ("ctf", "boundary"),
    ("ctf", "fixed"),
)
DOCS, TARGETS = 8, 1023


def _tables(path: Path) -> tuple[list[dict], list[dict]]:
    records = {(m, p): {} for m in MODELS for p in METHODS}
    windows = {m: {} for m in MODELS}
    profiles, sizes = {}, {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            model, method, file = row["model"], row["method"], row["file"]
            key = model, method
            if key not in records or not file or file in records[key]:
                raise ValueError(f"Unexpected or duplicate test row: {key}/{file}")
            sha = row["tokens_sha256"]
            if not sha or windows[model].setdefault(file, sha) != sha:
                raise ValueError(f"Unpaired test window: {key}/{file}")
            k, v = float(row["k_mean"]), float(row["v_mean"])
            size, config = int(row["cache_bytes"]), row["config_hash"]
            if (
                not config
                or not row["source"]
                or not row["raw_sha256"]
                or not (4 <= k <= 6 and 2 <= v <= 4)
                or not math.isclose(k + v, 8, rel_tol=1e-12)
                or size <= 0
                or sizes.setdefault(model, size) != size
                or profiles.setdefault(key, (config, k, v)) != (config, k, v)
            ):
                raise ValueError(f"Inconsistent plan or cache: {key}/{file}")
            total, ppl = float(row["nll_sum"]), float(row["ppl"])
            mean = total / TARGETS
            if (
                int(row["scored_tokens"]) != TARGETS
                or not math.isfinite(total)
                or total < 0
                or not math.isclose(mean, float(row["mean_nll"]), rel_tol=1e-12)
                or not math.isfinite(ppl)
                or ppl < 1
                or not math.isclose(mean, math.log(ppl), abs_tol=1e-12, rel_tol=1e-12)
            ):
                raise ValueError(f"Invalid document loss: {key}/{file}")
            records[key][file] = total

    summary, paired = [], []
    # Each draw samples complete documents, keeping their scores paired across methods.
    draws = np.random.default_rng(42).integers(0, DOCS, (20_000, DOCS))
    for model, docs in windows.items():
        if len(docs) != DOCS or len(set(docs.values())) != DOCS:
            raise ValueError(f"Incomplete or repeated windows: {model}")
        losses, ppls = {}, {}
        for method in METHODS:
            values = records[model, method]
            if values.keys() != docs.keys():
                raise ValueError(f"Incomplete test set: {model}/{method}")
            config, k, v = profiles[model, method]
            total = math.fsum(values.values())
            mean = total / (DOCS * TARGETS)
            ppls[method] = math.exp(mean)
            losses[method] = np.array([values[f] for f in sorted(docs)]) / TARGETS
            summary.append(
                dict(
                    model=model,
                    method=method,
                    documents=DOCS,
                    scored_tokens=DOCS * TARGETS,
                    nll_sum=total,
                    mean_nll=mean,
                    ppl=ppls[method],
                    k_mean=k,
                    v_mean=v,
                    cache_bytes=sizes[model],
                    config_hash=config,
                )
            )
        for method, control in PAIRS:
            delta = losses[method] - losses[control]
            lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
            diff = ppls[method] - ppls[control]
            paired.append(
                dict(
                    model=model,
                    method=method,
                    control=control,
                    delta_nll=delta.mean(),
                    lower_95=lo,
                    upper_95=hi,
                    better_docs=int((delta < 0).sum()),
                    worse_docs=int((delta > 0).sum()),
                    equal_docs=int((delta == 0).sum()),
                    delta_ppl=diff,
                    ppl_reduction_pct=-100 * diff / ppls[control],
                )
            )
    return summary, paired


def _export(path: Path, rows: list[dict]) -> None:
    """Atomically freeze a CSV without importing the CUDA evaluation stack."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    payload = stream.getvalue().encode("utf-8")
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(payload)
        tmp.flush()
        try:
            path.hardlink_to(tmp.name)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"Existing results differ: {path}") from None


def publish(folder: Path) -> None:
    summary, paired = _tables(folder / "document_nll.csv")
    _export(folder / "summary.csv", summary)
    _export(folder / "paired.csv", paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    publish(parser.parse_args().folder)
