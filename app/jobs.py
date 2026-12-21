"""Background pipeline runs started from the dashboard ("New area" page).

One run at a time: the crop-type stage needs a lot of memory, so a second run is refused while one
is alive. Each run keeps its state in runs/<area>/job.json and its output in
runs/<area>/pipeline_log.txt, so progress survives page reloads and dashboard restarts.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
CONFIGS = ROOT / "configs"
JOB = "job.json"
LOG = "pipeline_log.txt"

# Pipeline stages in run order (cropacre.pipeline.STAGES), with the names the dashboard shows.
STAGES = [("ingest", "Satellite images"), ("boundaries", "Field boundaries"), ("crop", "Growth patterns"),
          ("croptype", "Crop types"), ("sample", "Field-check sample")]
FINAL_OUTPUT = "reference_sample.csv"   # written by the last stage
LOW_MEMORY_GB = 2.0

# Handles of runs started by this dashboard process, to read their exit code.
_PROCS: dict[int, subprocess.Popen] = {}


def read_job(rd: Path) -> dict | None:
    p = rd / JOB
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except (OSError, json.JSONDecodeError):
        return None


def _write_job(rd: Path, job: dict) -> None:
    (rd / JOB).write_text(json.dumps(job, indent=2), encoding="utf-8")


def _alive(job: dict) -> bool:
    """True while the run's process exists. The creation time guards against a reused PID."""
    try:
        p = psutil.Process(job["pid"])
        return abs(p.create_time() - job["create_time"]) < 1.0 and p.status() != psutil.STATUS_ZOMBIE
    except (KeyError, psutil.Error):
        return False


def refresh(rd: Path) -> dict | None:
    """Read the job and, if its process has ended, record whether it finished or failed."""
    job = read_job(rd)
    if job and job.get("state") == "running" and not _alive(job):
        out = rd / FINAL_OUTPUT
        done = out.exists() and out.stat().st_mtime >= job["started"]
        proc = _PROCS.pop(job["pid"], None)
        job.update(state="done" if done else "failed", finished=time.time(),
                   returncode=proc.poll() if proc else None)
        _write_job(rd, job)
    return job


def active() -> tuple[Path, dict] | None:
    """The run that is still going, if any."""
    if not RUNS.exists():
        return None
    for rd in RUNS.iterdir():
        job = refresh(rd) if (rd / JOB).exists() else None
        if job and job.get("state") == "running":
            return rd, job
    return None


def latest() -> tuple[Path, dict] | None:
    """The most recently started run that has ended and was not dismissed."""
    found = []
    if RUNS.exists():
        for rd in RUNS.iterdir():
            job = refresh(rd) if (rd / JOB).exists() else None
            if job and job.get("state") != "running" and not job.get("dismissed"):
                found.append((job.get("started", 0), rd, job))
    if not found:
        return None
    _, rd, job = max(found, key=lambda t: t[0])
    return rd, job


def is_running(name: str) -> bool:
    job = read_job(RUNS / name)
    return bool(job and job.get("state") == "running" and _alive(job))


def start(config_path: Path, name: str) -> dict:
    """Start `python -m cropacre.pipeline --config <config_path>` in the background."""
    if active():
        raise RuntimeError("Another area is still being processed.")
    config_path = (ROOT / config_path).resolve()
    rel = str(config_path.relative_to(ROOT)).replace("\\", "/")   # checked before anything starts
    rd = RUNS / name
    rd.mkdir(parents=True, exist_ok=True)
    flags = 0
    if os.name == "nt":   # own process group and no console window; it keeps running if the dashboard stops
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with open(rd / LOG, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, "-m", "cropacre.pipeline", "--config", str(config_path)],
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=env, creationflags=flags)
    _PROCS[proc.pid] = proc
    job = dict(state="running", pid=proc.pid, create_time=psutil.Process(proc.pid).create_time(),
               config=rel, started=time.time())
    _write_job(rd, job)
    return job


def stop(rd: Path) -> None:
    """Stop a run and every process it started."""
    job = read_job(rd)
    if not job or not _alive(job):
        return
    try:
        p = psutil.Process(job["pid"])
        for child in p.children(recursive=True):
            child.kill()
        p.kill()
    except psutil.Error:
        pass
    job.update(state="stopped", finished=time.time())
    _write_job(rd, job)


def dismiss(rd: Path) -> None:
    job = read_job(rd)
    if job:
        job["dismissed"] = True
        _write_job(rd, job)


def free_memory_gb() -> float:
    return psutil.virtual_memory().available / 2**30


_NETWORK = re.compile(r"timed out|ConnectionError|ConnectTimeout|RemoteDisconnected|Max retries|APIError|"
                      r"CURL error|HTTP response code|got \d+ bytes, expected|IReadBlock failed", re.I)


def failure_kind(rd: Path) -> str:
    """'network' (a download or catalogue request failed), 'silent' (no Python error: the process was killed
    from outside, typically when memory ran out) or 'error' (any other Python error)."""
    p = rd / LOG
    text = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
    if "Traceback" not in text:
        return "silent"
    error = "\n".join(text.splitlines()[-120:])   # the final error with the exceptions chained before it
    return "network" if _NETWORK.search(error) else "error"


def log_tail(rd: Path, n: int = 12) -> list[str]:
    p = rd / LOG
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return [ln for ln in lines if ln.strip()][-n:]


_STAGE_LINE = re.compile(r"===== stage: (\w+) =====")


def stage_progress(rd: Path, job: dict) -> list[tuple[str, str]]:
    """[(dashboard name, 'done' | 'running' | 'waiting' | 'failed')] from the log's stage markers."""
    text = (rd / LOG).read_text(encoding="utf-8", errors="replace") if (rd / LOG).exists() else ""
    seen = _STAGE_LINE.findall(text)
    current = seen[-1] if seen else None
    order = [s for s, _ in STAGES]
    cur_i = order.index(current) if current in order else -1
    out = []
    for i, (key, label) in enumerate(STAGES):
        if job.get("state") == "done" or i < cur_i:
            status = "done"
        elif i == cur_i:
            status = {"running": "running", "failed": "failed", "stopped": "failed"}.get(job.get("state"), "done")
        else:
            status = "waiting"
        out.append((label, status))
    return out
