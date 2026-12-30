# SPDX-License-Identifier: BSD-3-Clause
"""Run the 25-pair GPU grid and freeze all selections before scoring other splits."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from adjacent_kv_inputs import checked
from cfkv_controls import MODELS, hashes
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from dp_sweep_replay import resident
from jkq_measure import cost, restore, save, start
from projection_scoring import authenticate, scoring_model
from rqcal_codec import GAINS, lut
from rqcal_prefix import MUTATION, ROOT, cache, common
from rqcal_replay import DIAGNOSTICS, PATHS, PROBE, Tail, independent
from rqcal_stats import WEIGHT, select
from rqcal_teacher import ALL, documents, y_path
from tree_replay import fragments, stage_weights

SCRIPTS = (
    "rqcal_measure",
    "rqcal_stats",
    "rqcal_replay",
    "rqcal_codec",
    "rqcal_prefix",
    "rqcal_data",
    "rqcal_teacher",
    "cfkv_attention",
    "tree_replay",
    "jkq_replay",
    "value_centroid_codec",
    "allocation_offline_model",
)


def protocol(root: Path, mid: str) -> dict:
    folder = root / mid
    reference = read(folder / "reference.json")
    for name, sha in reference["scripts"].items():
        if hashes(name)[name] != sha:
            raise ValueError("Teacher script changed")
    checked(root / "data" / "manifest.json", reference["manifest"])
    checked(folder / "identity.json", reference["identity"])
    return dict(
        base="d53fe0045e35188ff50b519f6e2456a281a5fbb5",
        model=mid,
        identity=reference["identity"],
        teacher=digest(folder / "reference.json"),
        teacher_splits={s: digest(folder / ("teacher_" + s + ".json")) for s in ALL},
        data=reference["manifest"],
        scripts=hashes(*SCRIPTS),
        grid_percent=list(GAINS),
        probe=list(PROBE),
        metric_axes=["alpha", "beta", "path", "metric", "target"],
        paths=list(PATHS),
        metrics=["forward_kl", "nll"],
        diagnostics=list(DIAGNOSTICS),
        calibration_documents=8,
        weight=WEIGHT,
        ddof=0,
        attention="mean of two local layer SSE/energy ratios per document",
        scored_tokens=1023,
        cl=1024,
        tile=256,
        ar=128,
        precision="W4A16",
        kv_bits_per_scalar=4,
    )


def rows(mid: str, s: str, files: list, values: dict, local: np.ndarray) -> list[dict]:
    table = []
    ns = values["means"]
    if (
        ns.shape != (len(files), 5, 5, 4, 2)
        or local.shape != (len(files), 2, 6)
        or (local[:, :, 0] <= 0).any()
    ):
        raise ValueError("Incomplete grid or reference energies")
    for d, f in enumerate(files):
        for i, a in enumerate(GAINS):
            for j, b in enumerate(GAINS):
                path = ns[d, i, j]
                ratios = local[d, (0, 1), (1 + i, 1 + j)] / local[d, :, 0]
                table.append(
                    dict(
                        model=mid,
                        split=s,
                        file=f,
                        alpha=a,
                        beta=b,
                        attention=float(ratios.mean()),
                        nll=float(path[-1, 1]),
                        **dict(zip(PATHS, path[:, 0].tolist(), strict=True)),
                    )
                )
    return table


def freeze(folder: Path, ident: str, cal: list[dict], bits: list) -> None:
    selected = select(cal)
    tables = {}
    for method, (a, b) in selected.items():
        for i, g in enumerate((a, b)):
            tables[method + "_" + ("alpha" if not i else "beta")] = lut(
                bits[i][1], g, "cpu"
            ).numpy()
    save(
        folder,
        "selected",
        tables,
        dict(
            identity=ident,
            method_gain_percent=selected,
            calibration=digest(folder / "grid_calibration.json"),
        ),
    )
    print(folder.name, "frozen selection", selected, flush=True)


def check_split(folder: Path, ident: str, s: str, docs: dict) -> tuple:
    proto = read(folder / "protocol.json")
    teacher, tmeta = restore(folder, "teacher_" + s, proto["teacher"])
    base, bmeta = restore(folder, "baseline_" + s, proto["identity"])
    if (
        list(docs) != tmeta["documents"]
        or list(docs) != bmeta["documents"][: len(docs)]
    ):
        raise ValueError("Changed document order")
    if s != "calibration":
        restore(folder, "selected", ident)
    return teacher, tmeta, base, bmeta


def run_split(
    model: Any, folder: Path, ident: str, s: str, plan: dict, docs: dict, tmp: Path
) -> list:
    mid = folder.name
    teacher, tmeta, base, bmeta = check_split(folder, ident, s, docs)
    name = "grid_" + s
    if not (folder / (name + ".json")).exists():
        prefix = folder / "cache" / (s + ".npy")
        checked(prefix, bmeta["prefix_sha256"])
        x = np.load(prefix, allow_pickle=False)
        audit = {}
        probe = s == "calibration"
        if probe:
            begin = start()
            full, signature = independent(model, plan, next(iter(docs.values())))
            audit["independent"] = cost(begin)
        blocks, head = fragments(model)
        tail = Tail(blocks, head, common(model), plan)
        raw = folder / "raw" / s
        checks = {}
        means = []
        diagnostics = []
        times = []
        peaks = []
        with resident(tail.first), resident(tail.last), resident(head):
            if probe:
                begin = start()
                results = [
                    tail.future(torch.as_tensor(x[i], device="cuda"), MUTATION)
                    for i in (0, -1)
                ]
                for k, v in results[0].items():
                    torch.testing.assert_close(v, results[1][k], rtol=0, atol=0)
                audit["future"] = dict(
                    cut=MUTATION, earlier_outputs_equal=True, **cost(begin)
                )
                del results
            for d, (f, tokens) in enumerate(docs.items()):
                label = f"doc{d:02d}"
                control = probe and d == 0
                if not (raw / (label + ".json")).exists():
                    path = y_path(tmp, mid, s, f)
                    checked(path, tmeta["logits"][f])
                    begin = start()
                    y = torch.as_tensor(
                        np.load(path, allow_pickle=False), device="cuda"
                    )
                    labels = torch.as_tensor(
                        tokens[1:], dtype=torch.long, device="cuda"
                    )
                    loss = (
                        torch.nn.functional.cross_entropy(y, labels, reduction="none")
                        .cpu()
                        .numpy()
                    )
                    np.testing.assert_array_equal(teacher["loss"][d], loss)
                    values = tail.sweep(
                        torch.as_tensor(x[d], device="cuda"), y, labels, control
                    )
                    vocab = y.size(1)
                    del y
                    meta = cost(begin)
                    np.testing.assert_array_equal(
                        values["paths"][2, 2, 3, 1], base["loss"][d]
                    )
                    if control:
                        np.testing.assert_array_equal(values["direct"], signature)
                        np.testing.assert_array_equal(
                            values["paths"][
                                GAINS.index(PROBE[0]), GAINS.index(PROBE[1]), 3, 1
                            ],
                            full,
                        )
                    save(
                        raw,
                        label,
                        values,
                        dict(identity=ident, split=s, file=f, vocab=vocab, **meta),
                    )
                data, meta = restore(raw, label, ident)
                if (meta["split"], meta["file"]) != (s, f):
                    raise ValueError("Unexpected cache entry")
                p = data["paths"]
                np.testing.assert_array_equal(p[2, 2, 3, 1], base["loss"][d])
                np.testing.assert_array_equal(p[2, :, ::2], p[2, :, 1::2])
                np.testing.assert_array_equal(
                    p[:, :, :, :, 0],
                    np.broadcast_to(p[:, :, :1, :, 0], p[:, :, :, :, 0].shape),
                )
                if control:
                    np.testing.assert_array_equal(
                        p[GAINS.index(PROBE[0]), GAINS.index(PROBE[1]), 3, 1], full
                    )
                    np.testing.assert_array_equal(data["direct"], signature)
                    audit["independent"].update(
                        logits_sha256=signature.tobytes().hex(),
                        identical_nll=1023,
                        alpha=PROBE[0],
                        beta=PROBE[1],
                    )
                checks[f] = digest(raw / (label + ".json"))
                means.append(p.mean(-1, dtype=np.float64))
                diagnostics.append(data["diagnostics"])
                times.append(meta["seconds"])
                peaks.append(meta["peak_bytes"])
                print(
                    mid,
                    s,
                    d + 1,
                    len(docs),
                    round(times[-1], 2),
                    "s",
                    time.ctime(),
                    flush=True,
                )
        save(
            folder,
            name,
            dict(
                means=np.stack(means),
                diagnostics=np.stack(diagnostics),
                times=np.array(times),
                peaks=np.array(peaks),
            ),
            dict(
                identity=ident,
                documents=list(docs),
                raw=checks,
                baseline=digest(folder / ("baseline_" + s + ".json")),
                vocab=meta["vocab"],
                audit=audit,
                forward_count=len(docs) * 90 + 10 * probe,
            ),
        )
    values, meta = restore(folder, name, ident)
    checked(folder / ("baseline_" + s + ".json"), meta["baseline"])
    if meta["documents"] != list(docs):
        raise ValueError("Grid order changed")
    return rows(mid, s, list(docs), values, teacher["local"])


@torch.inference_mode()
def run(mid: str, root: Path, tmp: Path) -> None:
    folder = root / mid
    plan, ids = documents(mid, root)
    if (
        authenticate(mid) != read(folder / "identity.json")["runtime"]
        or torch.backends.cuda.matmul.allow_tf32
    ):
        raise ValueError("Unexpected student evaluator")
    record = protocol(root, mid)
    print(mid, "loading student", flush=True)
    with scoring_model(mid, None, len(plan["bits"])) as model:
        stage_weights(model)
        ident = _freeze_json(folder / "protocol.json", record)
        for s in ALL:
            if s == "heldout":
                cache(model, plan, ids[s], root, mid, s, record["identity"])
            result = run_split(model, folder, ident, s, plan, ids[s], tmp)
            if s == "calibration":
                freeze(folder, ident, result, plan["bits"][-2:])
        _freeze_json(
            folder / "complete.json",
            dict(
                model=mid,
                identity=ident,
                hashes={
                    p.name: digest(p)
                    for p in sorted(folder.glob("*"))
                    if p.is_file() and p.name != "complete.json"
                },
            ),
        )
        print(mid, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--tmp", type=Path, required=True)
    a = parser.parse_args()
    run(a.model, a.root, a.tmp)
