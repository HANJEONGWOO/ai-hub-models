# SPDX-License-Identifier: BSD-3-Clause
"""Check all reference outputs of the 1.7B layer-0 probe against an archived full-model HTP tap."""

from __future__ import annotations

import argparse
import fcntl
import math
from pathlib import Path

import numpy as np
from compare_cross_model_budgets import digest, read
from cross_model_plans import _freeze_json
from group_htp_attention_run import DEVICE, RUNTIME, SERIAL, adb, publish
from local_kv_attention_scores import ARCHIVE


def validate(study: Path) -> dict:
    archive = ARCHIVE / "k_rotation_quality_20261006"
    src = archive / "samples/train_0_layer00.npz"
    out = study / "attention_tools/archive_control"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").is_file():
        return read(out / "result.json")
    with np.load(src) as data:
        with (out / "input.raw").open("wb") as f:
            for n in ("q", "k", "v"):
                data[n].astype("<f2", copy=False).tofile(f)
        data["o"].astype("<f2", copy=False).tofile(out / "tap.raw")
    root = study / "qwen3_1_7b/attention/graphs"
    files = {
        "archive-input": out / "input.raw",
        "archive-tap": out / "tap.raw",
        "archive-control": study / "attention_tools/group-probe-control",
        "archive-codec.bin": root / "codec/codec.bin",
        "archive-l0.bin": root / "layer_00/layer_00.bin",
        "libTurboQuantNative.so": ARCHIVE
        / "uniform_k8_baseline_20261020/native/hexagon-v81/libTurboQuantNative.so",
    }
    with Path(f"/tmp/qaihm_group_htp_{SERIAL}.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        adb("shell", "mkdir", "-p", DEVICE)
        hashes = {name: publish(path, name) for name, path in files.items()}
        adb("shell", f"chmod +x {DEVICE}/archive-control")
        command = (
            f"cd {DEVICE} && export LD_LIBRARY_PATH={RUNTIME}:/vendor/lib64 && "
            f"export ADSP_LIBRARY_PATH='{DEVICE};{RUNTIME};/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp' "
            "&& ./archive-control archive-codec.bin archive-l0.bin layer_00 archive-input 1 archive-tap"
        )
        log = adb("shell", command)
        (out / "device.log").write_text(log)
        adb("shell", f"rm -f {DEVICE}/archive-input {DEVICE}/archive-tap")
    (item,) = [l for l in log.splitlines() if l.startswith("CONTROL ")]
    _, err, energy, maxabs = item.split()
    relative = math.sqrt(float(err) / float(energy))
    record = {
        "layer": 0,
        "model": "qwen3_1_7b",
        "queries": 1024,
        "coordinates": 16 * 1024 * 128,
        "archived_source": str(src),
        "source_sha256": digest(src),
        "capture_identity_sha256": digest(archive / "capture_identity.json"),
        "device_log_sha256": digest(out / "device.log"),
        "phone_sha256": hashes,
        "squared_error_sum": float(err),
        "reference_energy_sum": float(energy),
        "max_abs_error": float(maxabs),
        "relative_l2": relative,
        "historical_relative_l2_tolerance": 0.02,
        "meets_historical_control": bool(np.isfinite(relative) and relative < 0.02),
    }
    _freeze_json(out / "result.json", record)
    print(record, flush=True)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    a = p.parse_args()
    if not validate(a.root)["meets_historical_control"]:
        raise SystemExit(2)
