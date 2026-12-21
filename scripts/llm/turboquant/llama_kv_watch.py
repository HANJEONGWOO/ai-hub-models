# SPDX-License-Identifier: BSD-3-Clause
"""Poll approved Meta sources and run the frozen Llama attention experiment."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import requests
from huggingface_hub import get_token

BRANCH = "exp/llama-kv-attention-error"
UNIT = "llama-kv-attention-20261208"
MODELS = ("llama_v3_2_3b_instruct", "llama_v3_1_8b_instruct")


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def active_branch(repo: Path) -> str:
    result = subprocess.run(
        ["git", "branch", "--show-current"],
        check=False,
        cwd=repo,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def probe(spec: dict) -> dict:
    """Only record the public access state, never request or response credentials."""
    url = (
        f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/config.json"
    )
    token = get_token()
    try:
        response = requests.head(
            url,
            headers={"Authorization": f"Bearer {token}"} if token else {},
            allow_redirects=True,
            timeout=15,
        )
        code = response.status_code
        if code == 200:
            state = "authorized"
        elif "awaiting a review" in response.headers.get("X-Error-Message", ""):
            state = "awaiting_review"
        elif code in (401, 403):
            state = "access_required"
        else:
            state = "check_again"
        return {"at": now(), "http": code, "state": state}
    except requests.RequestException as exc:
        return {
            "at": now(),
            "http": None,
            "state": "check_again",
            "error": type(exc).__name__,
        }


def run(repo: Path, root: Path, export_deps: Path) -> None:
    path = root / "watch_status.json"
    state = json.loads(path.read_text()) if path.exists() else {"models": {}}
    tools = repo / "scripts/llm/turboquant"
    reports = tools / "experiments/llama_kv_attention_gpu"

    def save() -> None:
        state["updated"] = now()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
        tmp.replace(path)

    branch = active_branch(repo)
    state.update({"branch": branch, "schedule": "Every 10 minutes", "checked": now()})
    if branch != BRANCH:
        state["state"] = "waiting_for_experiment_branch"
        save()
        logging.warning("Paused while branch is %s; expected %s", branch, BRANCH)
        return
    lock = json.loads((reports / "source-lock.json").read_text())
    env = {
        **os.environ,
        "PYTHONPATH": str(repo / "src"),
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "1",
    }
    python = str(repo / "venv/bin/python")
    files = [*tools.glob("llama_kv_*.py"), reports / "source-lock.json"]
    files.extend(
        (repo / "src/qai_hub_models/models/templates/llm/turboquant").glob("*.py")
    )
    signature = hashlib.sha256(
        b"".join(p.read_bytes() for p in sorted(files))
    ).hexdigest()

    def step(
        model: str, stage: str, name: str, args: list[str], *outputs: Path
    ) -> bool:
        data = state["models"][model].setdefault("stages", {})
        record = data.get(stage, {})
        if record.get("state") == "done" and all(p.is_file() for p in outputs):
            return True
        attempts = (
            record.get("failures", 0) if record.get("signature") == signature else 0
        )
        retry_after = record.get("retry_after") if attempts else None
        if retry_after and datetime.now().astimezone() < datetime.fromisoformat(
            retry_after
        ):
            return False
        if active_branch(repo) != BRANCH:
            logging.warning("Branch changed; postponing %s/%s", model, stage)
            return False
        log_path = root / model / f"watch-{stage}.log"
        data[stage] = {
            "at": now(),
            "state": "running",
            "signature": signature,
            "failures": attempts,
            "log": str(log_path),
        }
        save()
        stage_env = env.copy()
        if stage in ("split", "pilot", "score"):
            stage_env["PYTHONPATH"] = f"{export_deps}:{env['PYTHONPATH']}"
            scratch = root / model / "tmp"
            scratch.mkdir(exist_ok=True)
            stage_env["TMPDIR"] = str(scratch)
        with log_path.open("a", buffering=1) as log:
            print(f"\n[{now()}] {model} {stage}", file=log)
            result = subprocess.run(
                [python, "-u", str(tools / name), "--root", str(root), *args],
                check=False,
                cwd=repo,
                env=stage_env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        success = result.returncode == 0 and all(p.is_file() for p in outputs)
        failures = 0 if success else attempts + 1
        data[stage].update(
            at=now(),
            state="done"
            if success
            else ("needs_attention" if failures >= 2 else "retry_next_tick"),
            code=result.returncode,
            failures=failures,
        )
        if failures >= 2:
            delay = timedelta(hours=2 ** min(failures - 2, 2))
            data[stage]["retry_after"] = (
                datetime.now().astimezone() + delay
            ).isoformat(timespec="seconds")
        save()
        logging.log(
            logging.INFO if success else logging.ERROR,
            "%s/%s %s; log %s",
            model,
            stage,
            data[stage]["state"],
            log_path,
        )
        return success

    state["state"] = "checking_access_and_inputs"
    for model in MODELS:
        record = state["models"].setdefault(model, {})
        record["access"] = probe(lock[model])
        logging.info(
            "%s HTTP %s %s", model, record["access"]["http"], record["access"]["state"]
        )
    save()
    for i, model in enumerate(MODELS):
        record = state["models"][model]
        folder = root / model
        folder.mkdir(exist_ok=True)
        manifest = folder / "split/split_manifest.json"
        local = folder / "meta"
        has_source = all((local / key).is_file() for key in lock[model]["files"])
        allowed = record["access"]["state"] == "authorized"
        if not allowed and not has_source and not manifest.is_file():
            continue
        source_args = ["--hf-source", str(local)] if has_source else []
        split = step(
            model,
            "split",
            "llama_kv_assets.py",
            ["--model-id", model, *source_args],
            manifest,
        )
        # Input preparation can proceed independently of the graph export.
        tok = local / "tokenizer.json"
        token_args = ["--tokenizer", str(tok)] if tok.is_file() else []
        docs = step(
            model,
            "data",
            "llama_kv_data.py",
            ["--model", model, "--short-window", "shift-start", *token_args],
            folder / "data_manifest.json",
        )
        if (
            i
            and state["models"][MODELS[0]]
            .get("stages", {})
            .get("report", {})
            .get("state")
            != "done"
        ):
            continue
        if not split or not docs:
            continue
        args = ["--model-id", model]
        if not step(
            model,
            "pilot",
            "llama_kv_attention.py",
            [*args, "--pilot-only"],
            folder / "pilot.json",
        ):
            continue
        if not step(
            model,
            "score",
            "llama_kv_attention.py",
            args,
            folder / "relative_scores.json",
        ):
            continue
        step(
            model,
            "report",
            "llama_kv_report.py",
            args,
            reports / model / "attention_output_error.png",
            reports / model / "layers.csv",
            reports / model / "depth_groups.csv",
            *([reports / "results.md"] if i else []),
        )

    records = [state["models"][m].get("stages", {}) for m in MODELS]
    if all(s.get("report", {}).get("state") == "done" for s in records):
        state["state"] = "completed"
    elif any(r["state"] == "needs_attention" for s in records for r in s.values()):
        state["state"] = "stage_needs_attention"
    else:
        state["state"] = "waiting_or_processing"
    save()
    if state["state"] == "completed":
        subprocess.run(
            ["systemctl", "--user", "disable", "--now", f"{UNIT}.timer"], check=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--export-deps", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    with (root / ".watch.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another local monitor is already running") from None
        run(a.repo.resolve(), root, a.export_deps.resolve())
