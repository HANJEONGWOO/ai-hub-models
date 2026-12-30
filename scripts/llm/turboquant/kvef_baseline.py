# SPDX-License-Identifier: BSD-3-Clause
"""Reproduce all independent-KV scores before running any feedback method."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from cross_model_plans import _freeze_json
from dp_sweep_replay import replay
from kvef_inputs import MODELS, ROOT, controls, inputs
from projection_scoring import scoring_model
from tree_replay import stage_weights


@torch.inference_mode()
def run(mid: str, root: Path) -> None:
    folder = root / mid
    if (folder / "baseline.json").exists():
        raise FileExistsError(folder)
    identity, ids = inputs(mid)
    identity.update(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
    )
    plan = identity["plan"]
    sha = _freeze_json(folder / "identity.json", identity)
    print("Confirmed", mid, plan["config_hash"], time.ctime(), flush=True)
    scores = {}
    with scoring_model(mid, None, len(plan["bits"])) as model:
        stage_weights(model)
        for split in ("validation", "test"):
            docs = ids[split]
            reference = controls(mid, plan["config_hash"], split)
            scores[split] = {
                f: row["nll_sum"]
                for (_, f), row in replay(
                    model, {"ctf": plan}, docs, [("ctf", f) for f in docs]
                )
            }
            if set(scores[split]) != set(reference) or len(reference) != 8:
                raise ValueError("Incomplete baseline")
            np.testing.assert_allclose(
                list(scores[split].values()),
                [reference[f] for f in docs],
                rtol=1e-12,
                atol=0,
            )
            print(
                mid,
                split,
                "reproduced",
                np.exp(sum(scores[split].values()) / 8184),
                time.ctime(),
                flush=True,
            )
    _freeze_json(folder / "baseline.json", dict(identity=sha, scores=scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.model, args.root)
