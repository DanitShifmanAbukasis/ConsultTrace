"""Two-lane job queue for the final milestone's GPU work (one job at a time per lane).

Lane A runs PyTorch jobs (Bio_ClinicalBERT on MPS); lane B runs MLX jobs (LoRA, prompted LLMs, data generation).
The queue file is re-read before every job, so jobs can be appended while the lane runs. Each line:

    name | command                                  # runs when reached
    name | command | after=B:job1,A:job2           # waits until those jobs are done
    name | command | excl                           # waits until the other lane is idle and blocks it meanwhile

Blank lines and lines starting with '#' are ignored. A job whose `logs/queue/<lane>/<name>.done` exists is skipped
(resume-safe); a failed job writes `<name>.failed` and the lane continues with the next job. Create
`logs/queue/<lane>/PAUSE` to pause a lane before its next job; create `logs/queue/<lane>/STOP` to end it.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/run_queue.py --lane A --queue scripts/queues/laneA.txt
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QDIR = ROOT / "logs" / "queue"
ENV = {**os.environ, "PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1",
       "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}", "PYTHONUNBUFFERED": "1"}
MIN_FREE_GB = 6.0


def now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def parse(queue: Path) -> list[dict]:
    jobs = []
    for line in queue.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(" | ")]
        job = {"name": parts[0], "cmd": parts[1], "after": [], "excl": False}
        for opt in parts[2:]:
            if opt == "excl":
                job["excl"] = True
            elif opt.startswith("after="):
                job["after"] = [x.strip() for x in opt[len("after="):].split(",") if x.strip()]
        jobs.append(job)
    return jobs


def done(lane: str, name: str) -> bool:
    return (QDIR / lane / f"{name}.done").exists()


def other(lane: str) -> str:
    return "B" if lane == "A" else "A"


def wait_until(pred, what: str, lane: str) -> None:
    said = False
    while not pred():
        if (QDIR / lane / "STOP").exists():
            raise SystemExit(f"[{now()}] lane {lane}: STOP while waiting for {what}")
        if not said:
            print(f"[{now()}] lane {lane}: waiting for {what}", flush=True)
            said = True
        time.sleep(30)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True, choices=["A", "B"])
    ap.add_argument("--queue", required=True, type=Path)
    a = ap.parse_args()
    lane, ldir = a.lane, QDIR / a.lane
    ldir.mkdir(parents=True, exist_ok=True)
    print(f"[{now()}] lane {lane} started on {a.queue}", flush=True)
    while True:
        if (ldir / "STOP").exists():
            print(f"[{now()}] lane {lane}: STOP file found, exiting", flush=True)
            return
        jobs = [j for j in parse(a.queue) if not done(lane, j["name"]) and not (ldir / f"{j['name']}.failed").exists()]
        if not jobs:
            print(f"[{now()}] lane {lane}: queue empty, idle (append jobs or create STOP)", flush=True)
            while not [j for j in parse(a.queue) if not done(lane, j["name"]) and not (ldir / f"{j['name']}.failed").exists()]:
                if (ldir / "STOP").exists():
                    return
                time.sleep(30)
            continue
        job = jobs[0]
        wait_until(lambda: not (ldir / "PAUSE").exists(), "PAUSE to be removed", lane)
        for dep in job["after"]:
            dl, dn = dep.split(":", 1)
            wait_until(lambda dl=dl, dn=dn: done(dl, dn), f"{dep}", lane)
        if job["excl"]:
            wait_until(lambda: not (QDIR / other(lane) / "RUNNING").exists(), f"lane {other(lane)} to be idle (excl)", lane)
            (QDIR / "EXCLUSIVE").write_text(f"{lane}:{job['name']}")
        else:
            wait_until(lambda: not (QDIR / "EXCLUSIVE").exists() or (QDIR / "EXCLUSIVE").read_text().startswith(lane),
                       "an exclusive job on the other lane", lane)
        free = shutil.disk_usage(ROOT).free / 1e9
        if free < MIN_FREE_GB:
            wait_until(lambda: shutil.disk_usage(ROOT).free / 1e9 >= MIN_FREE_GB, f"free disk ≥ {MIN_FREE_GB} GB (now {free:.1f})", lane)
        (ldir / "RUNNING").write_text(json.dumps({"job": job["name"], "started": now(), "cmd": job["cmd"]}))
        t0 = time.time()
        print(f"[{now()}] lane {lane}: START {job['name']}: {job['cmd']}", flush=True)
        with open(ldir / f"{job['name']}.log", "a") as fh:
            fh.write(f"\n=== {now()} START {job['cmd']}\n")
            fh.flush()
            rc = subprocess.call(["bash", "-c", job["cmd"]], cwd=ROOT, env=ENV, stdout=fh, stderr=subprocess.STDOUT)
            fh.write(f"=== {now()} END rc={rc} ({(time.time() - t0) / 60:.1f} min)\n")
        (ldir / "RUNNING").unlink(missing_ok=True)
        if job["excl"]:
            (QDIR / "EXCLUSIVE").unlink(missing_ok=True)
        rec = {"job": job["name"], "cmd": job["cmd"], "rc": rc, "minutes": round((time.time() - t0) / 60, 1), "ended": now()}
        (ldir / (f"{job['name']}.done" if rc == 0 else f"{job['name']}.failed")).write_text(json.dumps(rec))
        with open(QDIR / "history.jsonl", "a") as fh:
            fh.write(json.dumps({"lane": lane, **rec}) + "\n")
        print(f"[{now()}] lane {lane}: {'DONE' if rc == 0 else 'FAILED'} {job['name']} ({rec['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
