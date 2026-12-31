# SPDX-License-Identifier: BSD-3-Clause
"""Build the offline DC-KV report from archived per-token GPU losses."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import dc_kv_covariance
import dc_kv_variance
import numpy as np
from boks_archive import Replay
from boks_design import BITS
from boks_report import coordinates
from cfkv_controls import hashes
from compare_cross_model_budgets import digest
from cross_model_plans import _freeze_json
from dc_kv_contrasts import evaluate
from dc_kv_figures import plot
from dc_kv_gpu import CODES, OUT, PRIOR_SHA, ROLES, ROOT, SIZES, check_archive
from dp_placement_report import _export
from refinement_data import publish


def _copy(r: Replay, dst: Path) -> str:
    files = ["protocol.json", "complete.json"]
    files.extend(rec["label"] + ext for rec in r.records for ext in (".json", ".npz"))
    for f in files:
        publish(dst / r.model / f, (r.folder / f).read_bytes())
    return digest(r.folder / "complete.json")


def historical(mid: str, panel: dict[int, np.ndarray], out: dict) -> None:
    """Use only DCKV-era calibration observations, before filling in code 216."""
    dc_kv_variance.analyze(mid, panel, out)
    dc_kv_covariance.analyze(mid, panel, out)
    _, change, background, endpoint = CODES[mid]
    out["target_predictions"].extend(
        dc_kv_covariance.target_predictions(
            mid, {c: v for c, v in panel.items() if c != endpoint}, change, background
        )
    )


def _placements(r: Replay, out: dict) -> dict:
    plans = {}
    for role, c in zip(ROLES, CODES[r.model], strict=True):
        p = dict(role=role, **coordinates(r, c))
        if (
            p["k_bits"] + p["v_bits"] != 8
            or p["cache_bytes"] != r.cache["0"]["cache_bytes"]
        ):
            raise ValueError("Unequal cache budgets")
        plans[c] = p
        for layer, tier in enumerate(r.masks[c]):
            k, v = BITS[tier]
            out["layers"].append(
                dict(
                    model=r.model,
                    code=c,
                    role=role,
                    layer=layer,
                    baseline=r.masks[0][layer],
                    tier=tier,
                    k_bits=k,
                    v_bits=v,
                    changed=tier != r.masks[0][layer],
                    config_hash=p["config_hash"],
                )
            )
    return plans


def _cost(r: Replay, original: dict, out: dict) -> None:
    codes = CODES[r.model]
    out["batches"].extend(r.batches)
    for s, n in SIZES.items():
        fresh = [c for c in codes if c not in original[s]]
        jobs = [b for b in r.batches if b["split"] == s]
        if n * len(fresh) != sum(b["forwards"] for b in jobs):
            raise ValueError("Duplicated or missing score")
        out["search_cost"].append(
            dict(
                model=r.model,
                split=s,
                documents=n,
                requested=len(codes) * n,
                reused=(len(codes) - len(fresh)) * n,
                new=len(fresh) * n,
                new_codes=" ".join(map(str, fresh)),
                reused_codes=" ".join(str(c) for c in codes if c in original[s]),
                batches=len(jobs),
                seconds=sum(b["seconds"] for b in jobs),
                peak_bytes=max((b["peak_bytes"] for b in jobs), default=None),
                reserved_bytes=max((b["reserved_bytes"] for b in jobs), default=None),
                cache_bytes=r.cache["0"]["cache_bytes"],
            )
        )


def _documents(r: Replay, original: dict, out: dict) -> dict:
    panel = {}
    for s, n in SIZES.items():
        values = {}
        for c in CODES[r.model]:
            tokens = r.data[s][c]
            if tokens.shape != (n, 1023):
                raise ValueError("Context size or document count changed")
            values[c] = tokens.mean(axis=1, dtype=np.float64)
            for i, (d, x) in enumerate(zip(r.docs[s], values[c], strict=True)):
                out["document_nll"].append(
                    dict(
                        model=r.model,
                        split=s,
                        code=c,
                        config_hash=r.cache[str(c)]["config_hash"],
                        reused=c in original[s],
                        batch=r.origin[s, c],
                        **{
                            k: d[k]
                            for k in (
                                "file",
                                "title",
                                "offset",
                                "document_sha256",
                                "tokens_sha256",
                            )
                        },
                        scored_tokens=1023,
                        nll_sum=tokens[i].sum(dtype=np.float64),
                        nll=x,
                        ppl=math.exp(x),
                    )
                )
        base, left, right, joint = values.values()
        for i, d in enumerate(r.docs[s]):
            z = left[i] - base[i]
            y = joint[i] - right[i]
            out["interaction_documents"].append(
                dict(
                    model=r.model,
                    split=s,
                    file=d["file"],
                    title=d["title"],
                    tokens_sha256=d["tokens_sha256"],
                    delta_base=z,
                    delta_other=y,
                    interaction=y - z,
                    delta_background=right[i] - base[i],
                    delta_combined=joint[i] - base[i],
                    same_sign=bool(np.sign(z) == np.sign(y)),
                    both_win=bool(z < 0 and y < 0),
                )
            )
        panel[s] = values
    panel["combined"] = {
        c: np.r_[panel["heldout"][c], panel["new"][c]] for c in CODES[r.model]
    }
    return panel


def tables(r: Replay, original: dict, out: dict) -> None:
    plans = _placements(r, out)
    _cost(r, original, out)
    for s, values in _documents(r, original, out).items():
        evaluate(r.model, s, values, plans, out)
    historical(
        r.model,
        {
            c: r.data["calibration"][c].mean(axis=1, dtype=np.float64)
            for c in sorted(original["calibration"])
        },
        out,
    )


def report(root: Path, dst: Path) -> None:
    dst.mkdir(exist_ok=True, parents=True)
    out = defaultdict(list)
    archives = {}
    for mid in CODES:
        r, original, _ = check_archive(root, mid)
        tables(r, original, out)
        archives[mid] = _copy(r, dst)
    for name, data in out.items():
        _export(dst / (name + ".csv"), data)
    files = [name + ".csv" for name in out] + plot(dst, out)
    _freeze_json(
        dst / "outputs.json",
        dict(
            prior=PRIOR_SHA,
            archives=archives,
            scripts=hashes(
                "dc_kv_contrasts",
                "dc_kv_variance",
                "dc_kv_covariance",
                "dc_kv_report",
                "dc_kv_figures",
            ),
            files={name: digest(dst / name) for name in files},
        ),
    )
    for row in out["summary"]:
        if row["split"] == "combined":
            print(
                row["model"],
                row["code"],
                row["nll"],
                row["ppl"],
                row["ppl_improvement_pct"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    report(args.root, args.out)
