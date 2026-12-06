# SPDX-License-Identifier: BSD-3-Clause
"""Build the encoded graphs and stream independent layer measurements under the shared device lock."""

from __future__ import annotations

import argparse
import fcntl
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from group_htp_attention_graph import build
from group_htp_attention_run import run
from local_kv_attention_scores import ARCHIVE


def wait_file(file: Path, seconds: int = 14400) -> None:
    since = time.monotonic()
    while not file.is_file():
        if time.monotonic() - since > seconds:
            raise TimeoutError(f"Waiting for {file} exceeded {seconds}s")
        time.sleep(5)


def process(study: Path, workers: int, mode: str) -> None:
    pkg = ARCHIVE / "uniform_k8_baseline_20261020/native"
    for model, n in (("qwen3_1_7b", 28), ("qwen3_4b", 36), ("qwen3_8b", 36)):
        base = study / model / "attention"
        if mode == "inputs":
            script = Path(__file__).with_name("group_htp_attention_inputs.py")
            subprocess.run(
                [sys.executable, str(script), "--root", str(study), "--model", model],
                check=True,
            )
        elif mode == "build":
            wait_file(base / "inputs/layer_00/graph.json")
            build(study, model, 0, True, pkg)

            def compile_layer(i: int, base: Path = base, model: str = model) -> None:
                wait_file(base / "inputs" / f"layer_{i:02d}" / "graph.json")
                build(study, model, i, False, pkg)
                print("Built", model, i, flush=True)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(compile_layer, range(n)))
        else:
            wait_file(base / "inputs/calibration_07.json")
            wait_file(base / "graphs/codec/identity.json")
            for i in range(n):
                wait_file(base / "graphs" / f"layer_{i:02d}" / "identity.json")
                run(study, model, i)
                print("Measured", model, i, flush=True)
            from group_htp_attention_report import report

            report(study, study / "attention_report")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["build", "measure", "inputs"])
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    lock = a.root / "attention_tools" / f"{a.action}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        process(a.root, a.workers, a.action)
