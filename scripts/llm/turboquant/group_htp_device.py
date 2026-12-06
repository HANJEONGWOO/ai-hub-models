# SPDX-License-Identifier: BSD-3-Clause
"""Run the twelve frozen group allocations on one Galaxy HTP and pool document NLL."""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import fcntl
import hashlib
import io
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import run_device_llm as runner

ARCHIVE = Path("/mnt/d/ai-hub-models/binaries/turboquant")
DEFAULT_ROOT = ARCHIVE / "group_kv_htp_20261204"
RUNNER = ARCHIVE / "structured_k8_nll_allocation_20261013/runner/qnn-llm-runner"
SDK = Path.home() / "qairt/2.48.0.260626"
SERIAL = "R5KYB0654BW"
GPU_WINNERS = {"qwen3_1_7b": "H1_M2", "qwen3_4b": "H1_M2", "qwen3_8b": "H1_M3"}
REMOTE = "/data/local/tmp/qaihm_turboquant/group_kv_htp_20261204"
LOCK = Path(f"/tmp/qaihm_group_htp_{SERIAL}.lock")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)


def save(path: Path, value: dict, *, replace: bool = False) -> None:
    data = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    if path.exists() and not replace:
        if path.read_bytes() != data:
            raise ValueError(f"Frozen file changed: {path}")
    else:
        atomic(path, data)


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def adb(*args: str) -> str:
    return subprocess.check_output(
        [str(runner.DEFAULT_ADB), "-s", SERIAL, *args], text=True
    ).strip()


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def space() -> int:
    return int(adb("shell", "df -k /data/local/tmp").splitlines()[-1].split()[3]) * 1024


def runtime_assets(model_dir: Path) -> Path:
    model = model_dir.name
    base = (
        ARCHIVE / "device_assets_cl1024"
        if model == "qwen3_1_7b"
        else ARCHIVE / "structured_k8_model_scaling_20261026" / model / "assets"
    )
    source = read(base / "assets.json")
    windows = read(model_dir / "data_manifest.json")["windows"]
    target = model_dir / "htp_assets"
    target.mkdir(exist_ok=True)
    files = [
        (base / source[k], source["sha256"][source[k]])
        for k in ("boundary_prompt", "rope")
    ]
    if (base / source["boundary_prompt"]).stat().st_size != 897 * 4:
        raise ValueError("Incorrect generation prompt")
    if any(len(windows[k]) != 8 for k in ("validation", "test")):
        raise ValueError("Incomplete data splits")
    for split in ("validation", "test"):
        for doc in windows[split]:
            f = model_dir / "assets" / doc["file"]
            if doc["scored_tokens"] != 1023 or f.stat().st_size != 4096:
                raise ValueError(f"Unexpected target count or file format: {f}")
            files.append((f, doc["tokens_sha256"]))
    for f, expected in files:
        if digest(f) != expected:
            raise ValueError(f"Changed token/RoPE input {f}")
        dest = target / f.name
        if not dest.exists():
            dest.symlink_to(f.resolve())
        elif digest(dest) != expected:
            raise ValueError(f"Unexpected staged asset {dest}")
    source["sha256"] = {f.name: sha for f, sha in files}
    save(target / "assets.json", source)
    return target


def restore_space_for(root: Path, required: int) -> None:
    # Only confirmed historical deployment copies may be released. This external
    # audit tool is specific to this device and records an inverse command/file.
    # Give Android time to reclaim the outgoing slot's deleted contexts.
    for _ in range(3):
        if space() >= required:
            return
        time.sleep(10)
    if space() < required:
        script = root / "device/verified_space.py"
        if not script.is_file():
            raise RuntimeError(f"Need {required} device bytes, available {space()}")
        subprocess.run(
            [
                "python3",
                str(script),
                "--available-mib",
                str(math.ceil(required / 2**20)),
            ],
            check=True,
        )


def build_identity(model_dir: Path, plan_id: str) -> dict:
    bundle = model_dir / "bundles" / plan_id
    metadata = read(bundle / "convert_report.json")
    plan = read(model_dir / "plans" / f"{plan_id}.json")
    if (
        metadata["config_hash"] != plan["config_hash"]
        or metadata["config"] != plan["config"]
        or metadata["context_length"] != 1024
        or not metadata["quantize_current_kv"]
        or metadata.get("model", {}).get("model_id", model_dir.name) != model_dir.name
    ):
        raise ValueError(f"Context bundle differs from the frozen plan {bundle}")
    native = metadata["native_decoder"]
    lib = native["libraries"]["hexagon-v81"]
    if digest(Path(lib["path"])) != lib["sha256"]:
        raise ValueError(f"Changed native library {lib}")
    count = len(metadata["parts"])
    files = [bundle / f"part{i}_of_{count}.bin" for i in range(1, count + 1)]
    if len(list(bundle.glob("part*_of_*.bin"))) != count:
        raise ValueError(f"Context parts mismatch {bundle}")
    parts = {}
    for f in files:
        sha = digest(f)
        if sha != metadata["partition_provenance"][f.stem]["binary_sha256"]:
            raise ValueError(
                f"Compiled context differs from the frozen build receipt: {f}"
            )
        parts[f.name] = {
            "local": str(f.resolve()),
            "sha256": sha,
            "bytes": f.stat().st_size,
        }
    return {
        "model": model_dir.name,
        "plan_id": plan_id,
        "config_hash": plan["config_hash"],
        "parts": parts,
        "native_library_sha256": lib["sha256"],
        "runner_sha256": digest(RUNNER),
        "data_manifest_sha256": digest(model_dir / "data_manifest.json"),
        "convert_report_sha256": digest(bundle / "convert_report.json"),
        "qairt_sha256": {Path(p).name: digest(SDK / p) for p in runner.DEVICE_LIBS},
        "sdk": str(SDK),
        "serial": SERIAL,
    }


def reuse_deployed_parts(model: str, slot: str, current: dict, existing: dict) -> None:
    """Link only byte-identical historical device contexts into this study's slot."""
    if model == "qwen3_1_7b":
        roots = [ARCHIVE / "structured_k8_nll_allocation_20261013"]
    else:
        roots = [
            ARCHIVE / "structured_k8_model_scaling_20261026" / model,
            ARCHIVE
            / (
                "qwen3_4b_20260922"
                if model == "qwen3_4b"
                else "qwen3_8b_fp16_turboquant_20261003"
            ),
        ]
    missing = {n: v["sha256"] for n, v in current.items() if n not in existing}
    if not missing:
        return
    adb("shell", f"mkdir -p {slot}")
    for source in roots:
        for manifest in sorted(source.glob("*/device_push_*.json")):
            m = read(manifest)
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", m["name"]):
                raise ValueError(manifest)
            for part in m["bins"]:
                name, checksum = part["name"], part["sha256"]
                if missing.get(name) != checksum:
                    continue
                old = f"/data/local/tmp/qaihm_turboquant/llm/bundles/{m['name']}/{name}"
                sha = adb(
                    "shell",
                    f"if test -f {old} && ! test -L {old}; then sha256sum {old}; fi",
                ).split()
                if sha and sha[0] == checksum:
                    # cmd_push is explicitly prohibited from overwriting a linked file.
                    linked = adb(
                        "shell",
                        f"if ln -s {old} {slot}/{name} 2>/dev/null; then echo linked; fi",
                    )
                    if linked == "linked":
                        existing[name] = missing.pop(name)
                        print(f"Reusing verified device context {old}", flush=True)
            if not missing:
                return


def deploy(root: Path, model_dir: Path, identity: dict) -> int:
    """Drop obsolete copies from this study's private slot, then reuse standard push."""
    slot = REMOTE + "/bundles/slot"
    previous_path = root / "device" / "slot.json"
    previous = read(previous_path).get("parts", {}) if previous_path.exists() else {}
    current = identity["parts"]
    listing = adb("shell", f"if test -d {slot}; then ls {slot}; fi").splitlines()
    existing = {}
    for name in listing:
        if not name.endswith(".bin"):
            continue
        if not re.fullmatch(r"part[1-9]_of_[1-9]\.bin", name):
            raise ValueError(f"Unexpected file in private slot: {name}")
        path = f"{slot}/{name}"
        target = adb("shell", f"if test -L {path}; then readlink {path}; fi")
        if target and not re.fullmatch(
            r"/data/local/tmp/qaihm_turboquant/llm/bundles/[A-Za-z0-9_.-]+/"
            + re.escape(name),
            target,
        ):
            raise ValueError(f"Unexpected private-slot link target {target}")
        hashes = adb("shell", f"if test -f {path}; then sha256sum {path}; fi").split()
        sha = hashes[0] if hashes else None
        if current.get(name, {}).get("sha256") == sha and sha is not None:
            existing[name] = sha
        elif target:
            # Unlink only the private alias. Its historical source stays intact.
            adb("shell", "rm " + path)
        else:
            backup = previous.get(name)
            if not backup or digest(Path(backup["local"])) != backup["sha256"]:
                raise ValueError(f"Unverified backup for private slot file {path}")
            if sha != backup["sha256"]:
                # An interrupted adb push can leave a prefix of the exact file.
                # Delete it only if every present byte matches the preserved source.
                length = int(adb("shell", "stat -c %s " + path))
                if length >= backup["bytes"]:
                    raise ValueError(f"Unrecognized private slot file {path}")
                prefix = hashlib.sha256()
                with Path(backup["local"]).open("rb") as source:
                    left = length
                    while left:
                        block = source.read(min(left, 1 << 20))
                        prefix.update(block)
                        left -= len(block)
                if prefix.hexdigest() != sha:
                    raise ValueError(f"Unverified incomplete upload {path}")
            adb("shell", "rm " + path)
    reuse_deployed_parts(model_dir.name, slot, current, existing)
    need = (
        sum(v["bytes"] for n, v in current.items() if n not in existing) + 192 * 2**20
    )
    if space() < need:
        return need
    save(previous_path, identity, replace=True)
    runner.cmd_push(
        SimpleNamespace(
            bundle_dir=model_dir / "bundles" / identity["plan_id"],
            name="slot",
            adb=runner.DEFAULT_ADB,
            sdk=SDK,
            runner=RUNNER,
            read_only_files={f"{slot}/{name}" for name in existing},
        )
    )
    paths = {f"{slot}/{n}": i["sha256"] for n, i in current.items()}
    paths[f"{REMOTE}/bin/qnn-llm-runner"] = identity["runner_sha256"]
    paths.update(
        {f"{REMOTE}/bin/{n}": sha for n, sha in identity["qairt_sha256"].items()}
    )
    for line in adb("shell", "sha256sum " + " ".join(paths)).splitlines():
        sha, path = line.split()
        if paths.pop(path) != sha:
            raise ValueError(f"Device SHA mismatch: {path}")
    if paths:
        raise ValueError(f"Unverified device paths: {paths}")
    return 0


def verify(data: dict, identity: dict, plan: dict, token_sha: str, gen: bool) -> None:
    if (
        data["assets"]["tokens_sha256"] != token_sha
        or data["config_hash"] != identity["config_hash"]
        or data["native_decoder"]["sha256"] != identity["native_library_sha256"]
        or not data["quantize_current_kv"]
        or data["kv_store_bytes"] != plan["allocated_cache_bytes"]
        or "htp" not in data["backend_api"].lower()
        or not data["burst_power"]
        or data["op_profiles"]
        or data["context_length"] != 1024
        or len(data["sessions"]) != 1
        or data["sessions"][0]["cached_tokens_at_end"] != 1024
    ):
        raise ValueError(
            f"Runner execution identity mismatch: {identity['model']}/{identity['plan_id']}"
        )
    streams = {s["name"]: s for s in data["kv_streams"]}
    dims = data.get("model", {}).get("architecture", {})
    heads, dim = dims.get("num_key_value_heads", 8), dims.get("head_dim", 128)
    if len(streams) != 4 * len(plan["bits"]):
        raise ValueError("Unexpected number of physical KV streams")
    for layer, bits in enumerate(plan["bits"]):
        for kind, b in zip(("key", "value"), bits, strict=True):
            for suffix, dtype, byte_count in (
                ("scale", "float16", heads * 2),
                ("packed", "uint8", heads * dim * b // 8),
            ):
                s = streams[f"tq_{kind}_{layer}_{suffix}"]
                if (s["dtype"], s["bytes_per_token"]) != (dtype, byte_count):
                    raise ValueError(
                        f"Wrong KV runtime precision at layer {layer}: {s}"
                    )
    if gen:
        if (
            data["mode"] != "generate"
            or data["prompt_tokens"] != 897
            or len(data["decode_step_s"]) != 127
            or len(data["generated"]) != 128
            or data["stop_reason"] != "length"
            or any(
                not math.isfinite(data[k]) or data[k] <= 0
                for k in ("ttft_s", "prefill_tok_per_s", "decode_tok_per_s")
            )
        ):
            raise ValueError("Incorrect generation token accounting or timing")
    elif (
        data["mode"] != "score"
        or data["scored_tokens"] != 1023
        or not math.isfinite(data["nll_sum"])
    ):
        raise ValueError("Incorrect teacher-forced NLL")


def thermal() -> str:
    return adb(
        "shell",
        "date -u; dumpsys battery | grep -E '^[[:space:]]*temperature:'; dumpsys thermalservice | grep -iE '^[[:space:]]*Thermal Status:' || true",
    )


def measure(model_dir: Path, plan: dict, identity: dict, split: str) -> None:
    out = model_dir / "htp_runs" / plan["plan_id"]
    assets_dir = runtime_assets(model_dir)
    assets = read(assets_dir / "assets.json")
    out.mkdir(parents=True, exist_ok=True)
    save(out / "identity.json", identity)
    windows = read(model_dir / "data_manifest.json")["windows"]
    cases = (
        [("performance", assets["boundary_prompt"])] if split == "validation" else []
    )
    cases += [(Path(d["file"]).stem, d["file"]) for d in windows[split]]
    for label, tokens in cases:
        gen = label == "performance"
        final = out / f"{label}.json"
        if final.exists():
            verify(read(final), identity, plan, assets["sha256"][tokens], gen)
            continue
        prior = sorted((out / "attempts").glob(f"{label}_*/start.json"))
        recovered = False
        for start in prior:
            record = read(start)
            raw = start.parent / "raw.json"
            tag = record.get("remote_tag")
            if not raw.exists() and tag:
                remote = REMOTE + "/reports/" + tag + ".json"
                if (
                    adb("shell", f"if test -s {remote}; then echo exists; fi")
                    == "exists"
                ):
                    adb("pull", remote, runner.windows_path(raw))
            if not raw.exists():
                continue
            data = read(raw)
            if "config_hash" not in data:
                # The process may have completed during USB disconnection, before
                # cmd_run enriched the raw device report. The start receipt binds
                # this unique path to already-verified deployment and input bytes.
                if (
                    record.get("identity_sha256") != digest(out / "identity.json")
                    or record.get("token_sha256") != assets["sha256"][tokens]
                ):
                    raise ValueError(f"Unverified prior raw result {raw}")
                runtime = read(
                    model_dir
                    / "bundles"
                    / identity["plan_id"]
                    / "runtime_manifest.json"
                )
                data.update(
                    {
                        key: runtime[key]
                        for key in (
                            "model",
                            "context_buckets",
                            "config_hash",
                            "native_decoder",
                            "num_parts",
                            "split_manifest_sha256",
                            "quantize_current_kv",
                        )
                        if key in runtime
                    }
                )
                data["device"] = {
                    "soc_model": adb("shell", "getprop ro.soc.model"),
                    "fingerprint": adb("shell", "getprop ro.build.fingerprint"),
                }
                data["assets"] = {
                    "tokens_file": tokens,
                    "tokens_sha256": assets["sha256"][tokens],
                    "rope_sha256": assets["sha256"][assets["rope"]],
                    "context_length": 1024,
                }
                data.update(bundle_name="slot", runner_name="qnn-llm-runner")
            verify(data, identity, plan, assets["sha256"][tokens], gen)
            data["group_htp_run"] = {
                **record,
                "report_recovered_utc": now(),
                "thermal_after": None,
            }
            save(final, data)
            recovered = True
            break
        if recovered:
            continue
        t = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        attempt = out / "attempts" / f"{label}_{t}"
        attempt.mkdir(parents=True)
        temp = attempt / "raw.json"
        tag = f"{model_dir.name}_{plan['plan_id']}_{label}_{t}"
        record = {
            "remote_tag": tag,
            "token_sha256": assets["sha256"][tokens],
            "identity_sha256": digest(out / "identity.json"),
            "start_utc": now(),
            "model": model_dir.name,
            "plan_id": plan["plan_id"],
            "label": label,
            "thermal_before": thermal() if gen else None,
            "raw_report": str(temp),
        }
        save(attempt / "start.json", record)
        print(f"{now()} start {model_dir.name} {plan['plan_id']} {label}", flush=True)
        args = SimpleNamespace(
            adb=runner.DEFAULT_ADB,
            assets=assets_dir,
            name="slot",
            mode="generate" if gen else "score",
            tokens=tokens,
            report=temp,
            n_gen=128,
            stop_on_eos=False,
            sessions=1,
            context_buckets=[],
            dump_logits=False,
            profile_decode_step=-1,
            profile_prefill=False,
            graph_suffix="",
            remote_report_tag=tag,
        )
        with (attempt / "host.log").open("w") as f, contextlib.redirect_stdout(f):
            try:
                runner.cmd_run(args)
            except RuntimeError as exc:
                trace = temp.with_suffix(".log")
                if trace.is_file() and "__RC__" not in trace.read_text():
                    raise RuntimeError(
                        f"ADB connection ended before runner exit status: {trace}"
                    ) from exc
                raise
        data = read(temp)
        verify(data, identity, plan, assets["sha256"][tokens], gen)
        record.update(end_utc=now(), thermal_after=thermal() if gen else None)
        data["group_htp_run"] = record
        save(final, data)


def totals(out: Path, split: str) -> tuple[float, int]:
    docs = [read(out / f"{split}_{i:02d}.json") for i in range(8)]
    n = sum(d["scored_tokens"] for d in docs)
    if n != 8184:
        raise ValueError("Incomplete quality split")
    return math.fsum(d["nll_sum"] for d in docs) / n, n


def finished(out: Path, split: str) -> bool:
    return all((out / f"{split}_{i:02d}.json").exists() for i in range(8)) and (
        split == "test" or (out / "performance.json").exists()
    )


def selection(model_dir: Path) -> dict | None:
    plans = read(model_dir / "plans.json")
    if not all(finished(model_dir / "htp_runs" / k, "validation") for k in plans):
        return None
    scores = {k: totals(model_dir / "htp_runs" / k, "validation")[0] for k in plans}
    winner = min(scores, key=lambda p: (scores[p], p != "H1_M2", p))
    fixed = {
        "validation_nll": scores,
        "winner": winner,
        "selected_test_plans": list(
            dict.fromkeys(["H1_M2", winner, GPU_WINNERS[model_dir.name]])
        ),
    }
    save(model_dir / "htp_validation_selection.json", fixed)
    return fixed


def summary(model_dir: Path) -> None:
    rows = []
    for p in sorted((model_dir / "htp_runs").glob("*/performance.json")):
        d = read(p)
        row = dict(
            model_id=model_dir.name,
            plan_id=p.parent.name,
            config_hash=d["config_hash"],
            ttft_ms=1000 * d["ttft_s"],
            prefill_tok_per_s=d["prefill_tok_per_s"],
            decode_tok_per_s=d["decode_tok_per_s"],
            kv_store_bytes=d["kv_store_bytes"],
            io_buffer_bytes=d["io_buffer_bytes"],
        )
        for s in ("validation", "test"):
            row[s + "_nll"] = row[s + "_ppl"] = ""
            if finished(p.parent, s):
                row[s + "_nll"], _ = totals(p.parent, s)
                row[s + "_ppl"] = math.exp(row[s + "_nll"])
        rows.append(row)
    if rows:
        buf = io.StringIO(newline="")
        w = csv.DictWriter(buf, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
        atomic(model_dir / "htp_perf_nll.csv", buf.getvalue().encode())


def worker(root: Path, wait: bool) -> None:
    os.environ["ANDROID_SERIAL"] = SERIAL
    runner.DEVICE_ROOT = REMOTE
    if adb("shell", "getprop ro.product.model") != "SM-S948N":
        raise ValueError("Incorrect device")
    for model in GPU_WINNERS:
        runtime_assets(root / model)
    while True:
        work = None
        incomplete = False
        slot = root / "device/slot.json"
        resident = read(slot).get("model") if slot.exists() else None
        for model in sorted(GPU_WINNERS, key=lambda name: name != resident):
            md = root / model
            fixed = selection(md)
            split = "test" if fixed else "validation"
            masks = (
                fixed["selected_test_plans"] if fixed else list(read(md / "plans.json"))
            )
            for mask in masks:
                if finished(md / "htp_runs" / mask, split):
                    continue
                incomplete = True
                if (
                    work is None
                    and (md / "bundles" / mask / "convert_report.json").is_file()
                ):
                    work = (md, mask, split)
        if work is None:
            if not incomplete or not wait:
                return
            time.sleep(15)
            continue
        md, mask, split = work
        identity = build_identity(md, mask)
        plan = read(md / "plans" / f"{mask}.json")
        with LOCK.open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            while adb("shell", "pidof qnn-llm-runner || true"):
                time.sleep(5)
            need = deploy(root, md, identity)
            if not need:
                measure(md, plan, identity, split)
                summary(md)
        if need:
            restore_space_for(root, need)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--wait", action="store_true", help="Wait for upcoming frozen bundles."
    )
    args = parser.parse_args()
    with (args.root / "device/score_worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                worker(args.root, args.wait)
                break
            except (subprocess.CalledProcessError, RuntimeError) as err:
                message = str(err).lower()
                transient = any(
                    t in message
                    for t in (
                        "adb",
                        "device offline",
                        "transport error",
                        "no space left on device",
                    )
                )
                if not args.wait or not transient:
                    raise
                print(
                    f"{now()} USB/deployment interruption; preserving attempts and retrying in 30 s: {err}",
                    flush=True,
                )
                time.sleep(30)
