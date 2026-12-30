# SPDX-License-Identifier: BSD-3-Clause
"""Stream the W4A16 FP16-KV teacher and score local V-LUT perturbations."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from adjacent_kv_inputs import checked
from allocation_offline_model import codec, rotation, rounded
from cfkv_controls import JKQ, MODELS, SPLITS, hashes
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_sweep_replay import resident
from jkq_inputs import inputs
from jkq_measure import cost, restore, save, start
from placement_centroid_attention import probabilities, tiled_output
from projection_calibration import load
from rqcal_codec import GAINS, decode, fields
from rqcal_prefix import ROOT, common, embed, layer, logits, previous
from tree_replay import fragments, stage_weights

ALL = (*SPLITS, "heldout")


def documents(mid: str, root: Path) -> tuple:
    from rqcal_data import load as heldout

    plan, ids, source = inputs(mid)
    prior = read(root / mid / "identity.json")
    if any(prior[k] != v for k, v in source.items()):
        raise ValueError("Changed source windows or masks")
    ids["heldout"], meta = heldout(root / "data")
    if (
        len(ids["heldout"]) != 32
        or len(
            {
                d["document_sha256"]
                for w in [*source["windows"].values(), meta]
                for d in w
            }
        )
        != 56
    ):
        raise ValueError("Invalid heldout")
    for s in ALL:
        for file, tokens in ids[s].items():
            if tokens.shape != (1024,) or hashlib.sha256(
                tokens.tobytes()
            ).hexdigest() != (
                next(
                    d["tokens_sha256"]
                    for d in source["windows"][s]
                    if d["file"] == file
                )
                if s != "heldout"
                else next(d["tokens_sha256"] for d in meta if d["file"] == file)
            ):
                raise ValueError("Changed token hash")
    return plan, ids


class Teacher:
    """Only the unmodified reference AV is propagated to the next block."""

    def __init__(self, base: Any, bits: list[int], observe: bool) -> None:
        self.base = base
        self.kb, self.vb = bits
        self.observe = observe
        self.local = []

    def __call__(self, values: list, k8: set, v4: set) -> list:
        base = self.base
        q = torch.cat(values[:-2], 0).squeeze(1).float()
        k = values[-2].squeeze(1).transpose(1, 2).float()
        v = values[-1].squeeze(1).float()
        groups = q.size(0) // 8
        divide = hasattr(base, "divisor")
        kr = rounded(k / float(np.float16(base.divisor))) if divide else k
        out = base.reference_av(
            rounded(q) if divide else q,
            kr.repeat_interleave(groups, 0),
            v.repeat_interleave(groups, 0),
        )
        if self.observe:
            qr = rounded(
                (rounded(q / base.divisor) if divide else q)
                @ rotation(42, base.device).T
            )
            key = codec(k, self.kb, 42, structured=self.kb == 8)
            prob = probabilities(base, qr, key)
            ix, scale = fields(v, self.vb, 542)
            inv = rotation(542, base.device)
            ref = out.double()
            self.local.append(
                torch.stack(
                    [
                        ref.square().sum(),
                        *(
                            (
                                tiled_output(
                                    prob, decode(ix, scale, self.vb, g), inv
                                ).double()
                                - ref
                            )
                            .square()
                            .sum()
                            for g in GAINS
                        ),
                    ]
                )
            )
        return list(out.unsqueeze(1).split(1, 0))


def y_path(tmp: Path, mid: str, s: str, file: str) -> Path:
    return tmp / mid / s / (file + ".npy")


def compute(model: Any, plan: dict, docs: dict, tmp: Path, mid: str, s: str) -> tuple:
    states = embed(model, docs)
    shared = common(model)
    blocks, head = fragments(model)
    stats = []
    for i, b in enumerate(blocks):
        module = Teacher(b.macros[i], plan["bits"][i], i >= len(blocks) - 2)
        b.macros[i] = module
        with resident(b):
            for f in docs:
                states[f] = layer(b, states[f], shared, plan)
        if module.observe:
            stats.append(torch.stack(module.local))
    losses = []
    checks = {}
    with resident(head):
        for f, t in docs.items():
            y = logits(head, states.pop(f)).float()
            labels = torch.as_tensor(t[1:], device="cuda", dtype=torch.long)
            losses.append(
                torch.nn.functional.cross_entropy(y, labels, reduction="none")
                .cpu()
                .numpy()
            )
            path = y_path(tmp, mid, s, f)
            path.parent.mkdir(parents=True, exist_ok=True)
            a = y.cpu().numpy()
            if not np.isfinite(a).all():
                raise ValueError("Non-finite teacher logits")
            if path.exists():
                np.testing.assert_array_equal(np.load(path, mmap_mode="r"), a)
            else:
                with path.open("xb") as stream:
                    np.save(stream, a, allow_pickle=False)
            checks[f] = digest(path)
            del y, a
    return dict(
        loss=np.stack(losses), local=torch.stack(stats, 1).cpu().numpy()
    ), checks


@torch.inference_mode()
def run(mid: str, root: Path, tmp: Path) -> None:
    folder = root / mid
    sha = digest(folder / "identity.json")
    for s in SPLITS:
        np.testing.assert_array_equal(
            previous(mid, s), restore(folder, "baseline_" + s, sha)[0]["loss"][:8]
        )
    plan, ids = documents(mid, root)
    print(mid, "loading reference", flush=True)
    model, metadata = load(mid)
    if metadata != read(JKQ / mid / "identity.json")["reference"]:
        raise ValueError("Different W4A16 teacher")
    stage_weights(model)
    ident = _freeze_json(
        folder / "reference.json",
        dict(
            identity=sha,
            reference=metadata,
            manifest=digest(root / "data" / "manifest.json"),
            scripts=hashes("rqcal_teacher", "rqcal_codec", "rqcal_data"),
        ),
    )
    for s in ALL:
        name = "teacher_" + s
        if not (folder / (name + ".json")).exists():
            begin = start()
            values, checks = compute(model, plan, ids[s], tmp, mid, s)
            if s == "calibration":
                np.testing.assert_allclose(
                    values["loss"].sum(1, dtype=np.float64),
                    read(JKQ / mid / "calibration.json")["reference"],
                    rtol=1e-12,
                    atol=0,
                )
            save(
                folder,
                name,
                values,
                dict(
                    identity=ident, documents=list(ids[s]), logits=checks, **cost(begin)
                ),
            )
        values, meta = restore(folder, name, ident)
        for f, h in meta["logits"].items():
            checked(y_path(tmp, mid, s, f), h)
        print(
            mid,
            s,
            "teacher PPL",
            np.exp(values["loss"].mean(dtype=np.float64)),
            meta["seconds"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--tmp", type=Path, required=True)
    a = parser.parse_args()
    run(a.model, a.root, a.tmp)
