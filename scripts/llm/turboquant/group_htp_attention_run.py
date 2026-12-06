# SPDX-License-Identifier: BSD-3-Clause
"""Run one real, resumable all-document SM8850 local attention measurement per layer."""

from __future__ import annotations

import argparse
import fcntl
import subprocess
import time
from pathlib import Path

import numpy as np
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from htp_codec_validation import DEFAULT_ADB, windows_path
from local_kv_attention_scores import ARCHIVE

DEVICE = "/data/local/tmp/qaihm_turboquant/group_kv_htp_20261204/attention"
RUNTIME = "/data/local/tmp/qaihm_turboquant/group_kv_htp_20261204/bin"
SERIAL = "R5KYB0654BW"


def adb(*args: str, check: bool = True) -> str:
    result = subprocess.run(
        [str(DEFAULT_ADB), "-s", SERIAL, *map(str, args)],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    output = result.stdout.decode(errors="replace").replace("\r", "")
    if check and result.returncode:
        raise RuntimeError(output)
    return output


def publish(source: Path, name: str) -> str:
    expected = digest(source)
    remote = f"{DEVICE}/{name}"
    if adb("shell", f"sha256sum {remote}", check=False).split()[:1] != [expected]:
        adb("push", windows_path(source), remote + ".partial")
        if adb("shell", f"sha256sum {remote}.partial").split()[0] != expected:
            raise ValueError(f"Device transfer mismatch: {source}")
        adb("shell", f"mv {remote}.partial {remote}")
    return expected


def run(study: Path, model_id: str, layer: int, first: int = 0, count: int = 8) -> None:
    model = study / model_id
    base = model / "attention"
    sub = f"layer_{layer:02d}"
    if first < 0 or count < 1 or first + count > 8:
        raise ValueError("Invalid calibration window range")
    dest = base / "results" / f"{sub}_{first}_{count}.json"
    large = model_id != "qwen3_1_7b"
    runner = (
        study / "attention_tools" / ("group-probe-grid" if large else "group-probe")
    )
    ci = read(base / "graphs" / "codec" / "identity.json")
    ai = read(base / "graphs" / sub / "identity.json")
    docs = read(model / "data_manifest.json")["windows"]["calibration"][
        first : first + count
    ]
    payload = base / "transfer" / f"{sub}_{first}_{count}.raw"
    payload.parent.mkdir(parents=True, exist_ok=True)
    rt = read(study / "device/frozen_htp_runtime.json")
    libs = {n: x["sha256"] for n, x in rt["runtime_files"].items() if n.endswith(".so")}
    native = (
        ARCHIVE
        / "uniform_k8_baseline_20261020/native/hexagon-v81/libTurboQuantNative.so"
    )
    if dest.exists():
        old = read(dest)
        if (
            old.get("qairt_sha256") != libs
            or old["device_sha256"]["libTurboQuantNative.so"] != digest(native)
            or old["device_sha256"]["codec.bin"] != ci["context_sha256"]
            or old["device_sha256"]["layer.bin"] != ai["context_sha256"]
            or old["device_sha256"]["group-probe"] != digest(runner)
            or old["log_sha256"] != digest(dest.with_suffix(".log"))
            or [row["tokens_sha256"] for row in old["rows"]]
            != [row["tokens_sha256"] for row in docs]
        ):
            raise ValueError(f"Stale device result {dest}")
        return
    hashes = []
    with payload.open("wb") as w:
        for d in docs:
            stem = Path(d["file"]).stem
            identity = read(base / "inputs" / (stem + ".json"))
            source = base / "inputs" / sub / (stem + ".npz")
            if (
                digest(source)
                != identity["layer_file_sha256"][
                    str(source.relative_to(base / "inputs"))
                ]
                or identity["tokens_sha256"] != d["tokens_sha256"]
            ):
                raise ValueError("Reference trajectory identity mismatch")
            hashes.append(digest(source))
            with np.load(source) as data:
                for field in ("q", "k", "v"):
                    np.ascontiguousarray(
                        data[field], dtype="<f4" if large and field == "q" else "<f2"
                    ).tofile(w)
    logfile = base / "results" / f"{sub}_{first}_{count}.log"
    logfile.parent.mkdir(parents=True, exist_ok=True)
    lock = Path(f"/tmp/qaihm_group_htp_{SERIAL}.lock")
    with lock.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        adb("shell", "mkdir", "-p", DEVICE)
        actual_qairt = adb(
            "shell", "sha256sum " + " ".join(f"{RUNTIME}/{n}" for n in libs)
        )
        if {
            Path(p).name: h
            for h, p in (line.split() for line in actual_qairt.strip().splitlines())
        } != libs:
            raise ValueError("Phone QAIRT differs from full-model runtime identity")
        blobs = {
            "group-probe": runner,
            "libTurboQuantNative.so": ARCHIVE
            / "uniform_k8_baseline_20261020/native/hexagon-v81/libTurboQuantNative.so",
            "codec.bin": base / "graphs/codec/codec.bin",
            "layer.bin": base / "graphs" / sub / (sub + ".bin"),
            "qkv.raw": payload,
        }
        # These shared names only hold the current probe's verified, replaceable
        # inputs. Release the previous payload before the next transfer.
        adb("shell", f"rm -f {DEVICE}/qkv.raw {DEVICE}/qkv.raw.partial")
        verified = {n: publish(p, n) for n, p in blobs.items()}
        if (
            verified["codec.bin"] != ci["context_sha256"]
            or verified["layer.bin"] != ai["context_sha256"]
        ):
            raise ValueError("Device context differs from expected build")
        adb("shell", "chmod", "+x", f"{DEVICE}/group-probe")
        command = (
            f"cd {DEVICE} && export LD_LIBRARY_PATH={RUNTIME}:/vendor/lib64 && "
            f"export ADSP_LIBRARY_PATH='{DEVICE};{RUNTIME};/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp' "
            f"&& ./group-probe codec.bin layer.bin {sub} qkv.raw {count}"
        )
        start = time.monotonic()
        try:
            log = adb("shell", command)
        except RuntimeError as exc:
            logfile.write_text(str(exc))
            raise
        finally:
            adb("shell", f"rm -f {DEVICE}/qkv.raw")
        elapsed = time.monotonic() - start
        logfile.write_text(log)
    if layer == 0 and first == 0:
        vectors = {}
        for line in log.splitlines():
            if line.startswith("VECTOR "):
                _, state, *values = line.split()
                vectors[state] = [float(x) for x in values]
        if set(vectors) != {"ref", "e42", "e44", "e82", "e84"} or any(
            len(x) != 128 or not np.isfinite(x).all() for x in vectors.values()
        ):
            raise ValueError("Incomplete FP16 attention vector")
        _freeze_json(
            base / "results" / "example_vector.json",
            dict(
                model_id=model_id,
                layer=0,
                token=1023,
                query_head=0,
                doc=docs[0]["file"],
                tokens_sha256=docs[0]["tokens_sha256"],
                source_sha256=hashes[0],
                vectors=vectors,
            ),
        )
    rows = []
    layer_energy = []
    for line in log.splitlines():
        if not line.startswith("ATTN "):
            continue
        _, doc, n, energy, *errors = line.split()
        idx = int(doc)
        if idx != len(rows) or len(errors) != 4:
            raise ValueError("Invalid device result")
        d = docs[idx]
        old = read(base / "inputs" / (Path(d["file"]).stem + ".json"))
        layer_energy.append(float(energy) / old["reference_energy"][layer] - 1)
        rows.append(
            dict(
                file=d["file"],
                tokens_sha256=d["tokens_sha256"],
                input_sha256=hashes[idx],
                n=int(n),
                reference_energy=float(energy),
                error_sums=list(map(float, errors)),
            )
        )
    if len(rows) != count:
        raise ValueError("Incomplete probe")
    _freeze_json(
        dest,
        dict(
            model_id=model_id,
            layer=layer,
            serial=SERIAL,
            htp_elapsed_s=elapsed,
            states=["K4/V2", "K4/V4", "K8/V2", "K8/V4"],
            device_sha256=verified,
            qairt_sha256=libs,
            device_reference_energy_vs_host_relative_delta=layer_energy,
            rows=rows,
            log_sha256=digest(logfile),
        ),
    )
    payload.unlink()
    print(
        model_id,
        sub,
        count,
        round(elapsed, 2),
        [
            round(x, 4)
            for x in np.sum([r["error_sums"] for r in rows], axis=0)
            / sum(r["reference_energy"] for r in rows)
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--count", type=int, default=8)
    a = p.parse_args()
    run(a.root, a.model, a.layer, a.first, a.count)
