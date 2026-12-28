# SPDX-License-Identifier: BSD-3-Clause
"""Check archived W4A16 CUDA identities before scoring additional placements."""

from __future__ import annotations

import argparse
from pathlib import Path

from adjacent_kv_inputs import checked
from compare_cross_model_budgets import digest, read
from cross_model_plans import MODELS, _freeze_json
from flexible_gain_kv_evaluate import verified_inputs
from gain_kv_evaluate import REPORTS, TOOLS
from refinement_data import ARCHIVE

OUT = REPORTS / "dp_placement_gpu"
DP = REPORTS / "dp_sweep_gpu"
DATA = ARCHIVE / "flexible_gain_kv_20261206"
ROOT = ARCHIVE / "dp_placement_20261228"


def verify(mid: str, root: Path) -> None:
    source = DATA / mid
    prior = DP / mid
    cohorts, identity, _ = verified_inputs(
        source, ARCHIVE, mid, read(source / "plans.json")
    )
    meta = read(prior / "evaluation_identity.json")
    checked(prior / "windows.json", meta["windows_sha256"])
    checked(prior / "plans.json", meta["plans_sha256"])
    checked(DP / "protocol.json", meta["protocol_sha256"])
    for name, sha in meta["scripts"].items():
        checked(TOOLS / name, sha)
    windows = read(prior / "windows.json")
    if identity != meta["source"] or any(
        cohorts[s] != windows[s] for s in ("validation", "test")
    ):
        raise ValueError(f"Changed CUDA evaluator or split for {mid}")
    _freeze_json(
        root / mid / "source.json",
        dict(
            cuda_source=identity,
            dp_identity=digest(prior / "evaluation_identity.json"),
            windows_sha256=meta["windows_sha256"],
            verification_sha256=digest(Path(__file__)),
        ),
    )
    print(mid, "verified GPU and data", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    verify(args.model, args.root)
