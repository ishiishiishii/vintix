#!/usr/bin/env python3
"""Bounded morph-vector content ablation on #30 obs-concat ckpt.

Mass axis: true / zero / mismatch (mass_only≡true, size_only≡mismatch on mass).
Size axis: true / zero / mismatch / mass_only / size_only at 1.0 and 1.1 (cliff).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

EXP_DIR = Path(__file__).resolve().parent
VINTIX_ROOT = EXP_DIR.parent
RB_DIR = VINTIX_ROOT / "robot_body_scale_zeroshot"
sys.path.insert(0, str(RB_DIR))
sys.path.insert(0, str(EXP_DIR / "scripts"))

from robots import scale_tag  # noqa: E402

STATUS_PATH = EXP_DIR / "status.json"
STOP_PATH = EXP_DIR / "STOP"
LOG_DIR = EXP_DIR / "logs" / "eval"
RESULTS = EXP_DIR / "results"
# One Genesis eval per GPU: parallel>1 makes each job ~10× slower (observed
# 2026-12-16: 4-wide ≈59 min/job vs ~6–8 min alone), so wall clock gets worse.
MAX_PARALLEL = 1
SEEDS = (0, 1, 2, 3, 4)
METRICS_NAME = "go1_10envs_10episodes_metrics.json"

# (axis, scale, ablation)
GRID: List[Tuple[str, float, str]] = []
for scale in (1.0, 1.15, 1.25):
    for abl in ("true", "zero", "mismatch"):
        GRID.append(("mass", scale, abl))
for scale in (1.0, 1.1):
    for abl in ("true", "zero", "mismatch", "mass_only", "size_only"):
        GRID.append(("size", scale, abl))


@dataclass
class Job:
    axis: str
    scale: float
    ablation: str
    seed: int

    @property
    def id(self) -> str:
        return f"{self.ablation}:{self.axis}:{scale_tag(self.scale)}:seed{self.seed}"

    def out_dir(self) -> Path:
        return (
            RESULTS
            / "go1"
            / "vintix"
            / self.ablation
            / self.axis
            / f"{scale_tag(self.scale)}_seed{self.seed}"
        )

    def done(self) -> bool:
        return (self.out_dir() / METRICS_NAME).exists()

    def log_path(self) -> Path:
        d = LOG_DIR / self.ablation / self.axis
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{scale_tag(self.scale)}_seed{self.seed}.log"

    def cmd(self) -> List[str]:
        return [
            sys.executable,
            "-u",
            str(EXP_DIR / "eval_worker.py"),
            "--ablation",
            self.ablation,
            "--axis",
            self.axis,
            "--scale",
            str(self.scale),
            "--seed",
            str(self.seed),
        ]


def all_jobs() -> List[Job]:
    jobs: List[Job] = []
    for axis, scale, abl in GRID:
        for seed in SEEDS:
            jobs.append(Job(axis, scale, abl, seed))
    return jobs


def write_status(extra: Optional[Dict] = None) -> None:
    jobs = all_jobs()
    done = [j.id for j in jobs if j.done()]
    pending = [j.id for j in jobs if not j.done()]
    payload = {
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "grid": [{"axis": a, "scale": s, "ablation": b} for a, s, b in GRID],
        "seeds": list(SEEDS),
        "total": len(jobs),
        "done": len(done),
        "pending": len(pending),
        "done_ids_sample": done[:10],
        "pending_ids_sample": pending[:10],
        "stop_file": STOP_PATH.exists(),
    }
    if extra:
        payload.update(extra)
    STATUS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in all_jobs() if not j.done()]
    write_status({"phase": "start", "queued": len(jobs)})
    print(f"queued {len(jobs)} / {len(all_jobs())} jobs (max_parallel={MAX_PARALLEL})")

    running: Dict[subprocess.Popen, Tuple[Job, object]] = {}
    idx = 0
    failed: Dict[str, int] = {}
    stop_noted = False

    while idx < len(jobs) or running:
        if STOP_PATH.exists() and not stop_noted:
            print("STOP file present; draining running only", flush=True)
            jobs = jobs[:idx]
            stop_noted = True
        while idx < len(jobs) and len(running) < MAX_PARALLEL:
            job = jobs[idx]
            idx += 1
            if job.done():
                continue
            log_f = open(job.log_path(), "w", encoding="utf-8")
            proc = subprocess.Popen(
                job.cmd(),
                stdout=log_f,
                stderr=subprocess.STDOUT,
                cwd=str(EXP_DIR),
            )
            running[proc] = (job, log_f)
            print(f"start {job.id} pid={proc.pid}", flush=True)
        time.sleep(5)
        finished = [p for p in running if p.poll() is not None]
        for proc in finished:
            job, log_f = running.pop(proc)
            log_f.close()
            rc = proc.returncode
            if rc != 0:
                failed[job.id] = rc
                print(f"FAIL {job.id} rc={rc}", flush=True)
            else:
                print(f"done {job.id}", flush=True)
        write_status({"running": [j.id for j, _ in running.values()], "failed": failed})

    write_status({"phase": "complete", "failed": failed})
    print(f"complete failed={failed}", flush=True)


if __name__ == "__main__":
    run()
