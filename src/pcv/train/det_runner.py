"""Run det_worker jobs as subprocesses: a queue, one running job per GPU slot, live log tailing.

    run_jobs(jobs, slots=["0", "1"], on_event=..., on_finish=...)

Every job gets its own log file (<out_dir>/<job_name>.log, stdout + stderr). The parent polls the
logs, forwards ``PCV|{json}`` lines to ``on_event(job, payload)`` (epoch lines, live chart) and calls
``on_finish(job, returncode)`` in the parent's thread when a job ends (evaluation, figures), while the
other GPU keeps training.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ..paths import REPO_ROOT


def _env(slot: str | None) -> dict:
    env = dict(os.environ)
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    env["MPLBACKEND"] = "Agg"
    if slot is not None:
        env["CUDA_VISIBLE_DEVICES"] = slot  # "" hides every GPU (CPU benchmarks)
    return env


def launch(job: dict, slot: str | None, extra_env: dict | None = None):
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    name = job.get("job_name", job["mode"])
    jp = out / f"{name}.job.json"
    jp.write_text(json.dumps(job, indent=1, default=str), encoding="utf-8")
    for suffix in (".result.json", ".error.json"):
        (out / f"{name}{suffix}").unlink(missing_ok=True)
    log = out / f"{name}.log"
    fh = open(log, "w", encoding="utf-8")
    env = _env(slot)
    env.update(extra_env or {})
    proc = subprocess.Popen([sys.executable, "-m", "pcv.train.det_worker", str(jp)], stdout=fh,
                            stderr=subprocess.STDOUT, env=env, cwd=str(REPO_ROOT))
    return proc, fh, log


def result(job: dict) -> dict | None:
    p = Path(job["out_dir"]) / f"{job.get('job_name', job['mode'])}.result.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def error(job: dict) -> dict | None:
    p = Path(job["out_dir"]) / f"{job.get('job_name', job['mode'])}.error.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def tail(path: Path, n: int = 25) -> str:
    try:
        return "\n".join(Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def run_jobs(jobs: list[dict], slots: list[str | None], on_event=None, on_finish=None, poll: float = 3.0,
             extra_env: dict | None = None, on_tick=None) -> dict:
    """Run jobs, at most one per slot at a time. Returns {job_name: returncode}."""
    todo = list(jobs)
    running: dict = {}  # slot -> (job, proc, fh, log, offset, partial)
    codes = {}
    free = list(slots)
    while todo or running:
        while todo and free:
            slot = free.pop(0)
            job = todo.pop(0)
            proc, fh, log = launch(job, slot, extra_env)
            running[slot] = [job, proc, fh, log, 0, ""]
        time.sleep(poll)
        for slot in list(running):
            job, proc, fh, log, off, part = running[slot]
            rc = proc.poll()  # poll BEFORE reading so the last lines of a finished job are not lost
            try:
                with open(log, "rb") as f:
                    f.seek(off)
                    data = f.read()
            except OSError:
                data = b""
            text = part + data.decode("utf-8", errors="replace")
            lines = text.split("\n")
            running[slot][4] = off + len(data)
            running[slot][5] = lines[-1]
            for ln in lines[:-1]:
                if ln.startswith("PCV|") and on_event:
                    try:
                        on_event(job, json.loads(ln[4:]))
                    except Exception as e:  # never let a display problem kill the run
                        print(f"[runner] event handler error: {e!r}")
            if rc is not None:
                fh.close()
                if running[slot][5].startswith("PCV|") and on_event:
                    try:
                        on_event(job, json.loads(running[slot][5][4:]))
                    except Exception:
                        pass
                del running[slot]
                free.append(slot)
                codes[job.get("job_name", job["mode"])] = rc
                if on_finish:
                    on_finish(job, rc)
        if on_tick:
            on_tick()
    return codes
