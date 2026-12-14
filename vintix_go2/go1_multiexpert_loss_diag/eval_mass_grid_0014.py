#!/usr/bin/env python3
"""Mass-scale eval for #36 15-epoch ckpt (0014_epoch).

Order (user): start at 1.0× and go UP to the high cliff / grid max,
then from 1.0× go DOWN to the low cliff / grid min.

Reuses #31/#30 mass grid + early-stop. 10 seeds × 10 envs × 10 episodes.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

EXP_DIR = Path(__file__).resolve().parent
VINTIX_ROOT = EXP_DIR.parent
RB_DIR = VINTIX_ROOT / "robot_body_scale_zeroshot"
GO1_DIR = VINTIX_ROOT / "go1_body_scale_zeroshot"
sys.path.insert(0, str(GO1_DIR))
sys.path.insert(0, str(RB_DIR))

import run_experiment as rx  # noqa: E402
from body_scale import FULL_GRID  # noqa: E402
from robots import EVAL_SEEDS, ROBOTS, scale_tag  # noqa: E402

MODEL = (
    EXP_DIR
    / "models"
    / "go1_multiexpert_300_15epochs"
    / "go1_multiexpert_300_15epochs"
    / "0014_epoch"
)

rx.RESULTS_DIR = EXP_DIR / "results"
rx.LOGS_DIR = EXP_DIR / "logs" / "eval_mass_grid_0014"
rx.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
rx.LOGS_DIR.mkdir(parents=True, exist_ok=True)
ROBOTS["go1"]["vintix"] = MODEL

STATUS_PATH = EXP_DIR / "logs" / "eval_mass_grid_0014_status.json"
STOP_PATH = EXP_DIR / "STOP_MASS_GRID"
MAX_PARALLEL = 2
DEAD_COMPLETION = 0.01
MIN_SEEDS_FOR_CLIFF = 5
METRICS_NAME = "go1_10envs_10episodes_metrics.json"
AXIS = "mass"
MASS_SCALES = tuple(FULL_GRID["mass"])


def ordered_scales() -> List[float]:
    """1.0 → ascending >1 → descending <1 (exclude 1.0 from the down pass)."""
    ones = [s for s in MASS_SCALES if abs(s - 1.0) < 1e-9]
    up = sorted([s for s in MASS_SCALES if s > 1.0 + 1e-12])
    down = sorted([s for s in MASS_SCALES if s < 1.0 - 1e-12], reverse=True)
    out: List[float] = []
    out.extend(ones or [1.0])
    out.extend(up)
    out.extend(down)
    return out


@dataclass
class Job:
    scale: float
    seed: int

    @property
    def id(self) -> str:
        return f"mass:{scale_tag(self.scale)}:seed{self.seed}"

    def csv_path(self) -> Path:
        return rx.episodes_csv("go1", "vintix", AXIS, self.scale, self.seed)

    def done(self) -> bool:
        return self.csv_path().exists()


def _completion_rates(scale: float) -> List[float]:
    rates: List[float] = []
    tag = scale_tag(scale)
    root = rx.RESULTS_DIR / "go1" / "vintix" / AXIS
    for seed in EVAL_SEEDS:
        mp = root / f"{tag}_seed{seed}" / METRICS_NAME
        if not mp.exists():
            # fall back: derive from episodes csv if metrics missing
            csv = rx.episodes_csv("go1", "vintix", AXIS, scale, seed)
            if not csv.exists():
                continue
            try:
                import pandas as pd

                df = pd.read_csv(csv)
                rates.append(float((df["episode_length"] >= 1000).mean()))
            except Exception:
                continue
            continue
        try:
            rates.append(float(json.loads(mp.read_text())["completion_rate"]))
        except (KeyError, ValueError, json.JSONDecodeError):
            continue
    return rates


def cliff_bounds() -> Dict[str, Optional[float]]:
    rates1 = _completion_rates(1.0)
    if len(rates1) >= MIN_SEEDS_FOR_CLIFF and (sum(rates1) / len(rates1)) <= DEAD_COMPLETION:
        return {"lo": 1.0, "hi": 1.0}
    lo_cliff: Optional[float] = None
    hi_cliff: Optional[float] = None
    for s in sorted(MASS_SCALES):
        if abs(s - 1.0) < 1e-9:
            continue
        rates = _completion_rates(s)
        if len(rates) < MIN_SEEDS_FOR_CLIFF:
            continue
        if sum(rates) / len(rates) > DEAD_COMPLETION:
            continue
        if s < 1.0:
            lo_cliff = s if lo_cliff is None else max(lo_cliff, s)
        else:
            hi_cliff = s if hi_cliff is None else min(hi_cliff, s)
    return {"lo": lo_cliff, "hi": hi_cliff}


def should_skip(job: Job, cliffs: Dict[str, Optional[float]]) -> bool:
    if job.done():
        return False
    if job.scale < 1.0:
        lo = cliffs.get("lo")
        return lo is not None and job.scale < lo - 1e-12
    if job.scale > 1.0:
        hi = cliffs.get("hi")
        return hi is not None and job.scale > hi + 1e-12
    return False


def maybe_import_mass1_results() -> None:
    """Reuse already-evaluated mass=1.0 seeds from mass1_0014/ if present."""
    src_root = EXP_DIR / "results" / "mass1_0014" / "go1" / "vintix" / "mass"
    if not src_root.is_dir():
        return
    for seed in EVAL_SEEDS:
        src = src_root / f"s1p000_seed{seed}"
        dst = rx.RESULTS_DIR / "go1" / "vintix" / "mass" / f"s1p000_seed{seed}"
        if dst.exists() or not src.is_dir():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        print(f"imported mass1.0 seed{seed} from mass1_0014", flush=True)


def launch(job: Job) -> subprocess.Popen:
    log = rx.LOGS_DIR / f"mass_{scale_tag(job.scale)}_seed{job.seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    lf = open(log, "w")
    cmd = [
        sys.executable,
        "-u",
        "-c",
        (
            "import sys; from pathlib import Path;"
            f"sys.path.insert(0, {str(RB_DIR)!r});"
            "import run_experiment as rx; from robots import ROBOTS;"
            f"rx.RESULTS_DIR=Path({str(rx.RESULTS_DIR)!r});"
            f"rx.LOGS_DIR=Path({str(rx.LOGS_DIR)!r});"
            f"ROBOTS['go1']['vintix']=Path({str(MODEL)!r});"
            f"rx.worker_eval('go1','vintix','{AXIS}',{job.scale},{job.seed},10,10)"
        ),
    ]
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    loco = str(VINTIX_ROOT.parent / "Genesis" / "examples" / "locomotion")
    env["PYTHONPATH"] = (
        f"{VINTIX_ROOT}:{VINTIX_ROOT / 'scripts'}:{loco}:{env.get('PYTHONPATH', '')}"
    )
    return subprocess.Popen(
        cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(VINTIX_ROOT), env=env
    )


def write_status(jobs: List[Job], running: Dict[str, subprocess.Popen], cliffs: Dict[str, Optional[float]], skipped: Set[str]) -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(
        json.dumps(
            {
                "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                "model": str(MODEL),
                "order": "1.0 then up then down",
                "total": len(jobs),
                "done": sum(j.done() for j in jobs),
                "n_skipped": len(skipped),
                "cliffs": cliffs,
                "running": list(running),
                "stop_file": STOP_PATH.exists(),
            },
            indent=2,
        )
        + "\n"
    )


def summarize() -> Path:
    import pandas as pd
    import numpy as np

    rows = []
    for s in ordered_scales():
        comps, rets = [], []
        for seed in EVAL_SEEDS:
            csv = rx.episodes_csv("go1", "vintix", AXIS, s, seed)
            if not csv.exists():
                continue
            df = pd.read_csv(csv)
            comps.append(float((df["episode_length"] >= 1000).mean()))
            rets.append(float(df["cumulative_reward"].mean()))
        if not comps:
            continue
        rows.append(
            {
                "scale": s,
                "n_seeds": len(comps),
                "completion_mean": float(np.mean(comps)),
                "completion_std": float(np.std(comps, ddof=1)) if len(comps) > 1 else 0.0,
                "return_mean": float(np.mean(rets)),
                "return_std": float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0,
            }
        )
    out = EXP_DIR / "results" / "mass_grid_0014_summary.json"
    out.write_text(
        json.dumps(
            {
                "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "model": str(MODEL),
                "cliffs": cliff_bounds(),
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print("wrote", out, flush=True)
    for r in rows:
        print(
            f"mass={r['scale']:.3f}  comp={r['completion_mean']:.3f}±{r['completion_std']:.3f}  "
            f"ret={r['return_mean']:.2f}±{r['return_std']:.2f}  n={r['n_seeds']}",
            flush=True,
        )
    return out


def main() -> None:
    if not (MODEL / "model.pth").is_file():
        raise SystemExit(f"missing {MODEL}/model.pth")
    maybe_import_mass1_results()
    scales = ordered_scales()
    jobs = [Job(s, seed) for s in scales for seed in EVAL_SEEDS]
    print(f"pending scales order={scales}", flush=True)
    print(f"jobs={len(jobs)} model={MODEL}", flush=True)

    running: Dict[str, subprocess.Popen] = {}
    qi = 0
    # process in scale order: finish a scale's seeds preference by iterating jobs list order
    while qi < len(jobs) or running:
        if STOP_PATH.exists():
            print("STOP_MASS_GRID present; waiting for running to finish", flush=True)
        cliffs = cliff_bounds()
        skipped = {j.id for j in jobs if should_skip(j, cliffs)}
        while (
            qi < len(jobs)
            and len(running) < MAX_PARALLEL
            and not STOP_PATH.exists()
        ):
            job = jobs[qi]
            qi += 1
            if job.done():
                continue
            if job.id in skipped:
                print(f"skip {job.id} (beyond cliff {cliffs})", flush=True)
                continue
            running[job.id] = launch(job)
            print(f"start {job.id} pid={running[job.id].pid}", flush=True)
        time.sleep(5)
        finished = []
        for jid, proc in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            finished.append(jid)
            print(f"done {jid} rc={rc}", flush=True)
        for jid in finished:
            running.pop(jid)
        write_status(jobs, running, cliffs, skipped)
        if STOP_PATH.exists() and not running:
            break
    summarize()
    date_path = EXP_DIR / "logs" / "EVAL_MASS_GRID_0014_DONE"
    date_path.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    print("EVAL_MASS_GRID_0014_DONE", flush=True)


if __name__ == "__main__":
    main()
