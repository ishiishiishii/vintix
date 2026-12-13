#!/usr/bin/env python3
"""Evaluate #36 15-epoch checkpoints at Go1 mass=1.0 (epochs 5/10/15, 10 seeds).

Reuses robot_body_scale_zeroshot/run_experiment worker. Writes under results/
so paths stay inside this experiment directory.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
VINTIX_ROOT = EXP_DIR.parent
RB_DIR = VINTIX_ROOT / "robot_body_scale_zeroshot"
sys.path.insert(0, str(RB_DIR))

import run_experiment as rx  # noqa: E402
from robots import ROBOTS  # noqa: E402

CKPT_ROOT = (
    EXP_DIR / "models" / "go1_multiexpert_300_15epochs" / "go1_multiexpert_300_15epochs"
)
# save_every=1 → 0004_epoch is after epoch 5, etc.
CHECKPOINTS = {
    5: CKPT_ROOT / "0004_epoch",
    10: CKPT_ROOT / "0009_epoch",
    15: CKPT_ROOT / "0014_epoch",
}
SEEDS = list(range(10))
SCALE = 1.0
AXIS = "mass"
MAX_PARALLEL = 3
STATUS = EXP_DIR / "eval_mass1_epochs_status.json"
SUMMARY = EXP_DIR / "results" / "mass1_epochs_summary.json"
DONE_FLAG = EXP_DIR / "logs" / "EVAL_MASS1_EPOCHS_DONE"

# #31 original / #18 same-body reference (from #31 README).
BASELINES = {
    "original_#31_5epoch_mass1": {"completion": 0.142, "return": 4.08},
    "#18_go1_only_mass1": {"completion": 0.912, "return": 20.50},
}


def point_results_dir(epoch: int) -> Path:
    return EXP_DIR / "results" / f"epoch{epoch:02d}"


def episodes_csv(epoch: int, seed: int) -> Path:
    # Mirror run_experiment layout under per-epoch results root.
    tag = f"s{SCALE:.3f}".replace(".", "p")
    return (
        point_results_dir(epoch)
        / "go1"
        / "vintix"
        / AXIS
        / tag
        / f"seed{seed}"
        / "episodes.csv"
    )


def metrics_path(epoch: int, seed: int) -> Path:
    d = episodes_csv(epoch, seed).parent
    cands = list(d.glob("*metrics.json"))
    return cands[0] if cands else d / "go1_10envs_10episodes_metrics.json"


def launch(epoch: int, seed: int, model: Path) -> subprocess.Popen:
    results_dir = point_results_dir(epoch)
    logs_dir = EXP_DIR / "logs" / "eval" / f"epoch{epoch:02d}"
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    log = logs_dir / f"mass_s1p000_seed{seed}.log"
    cmd = [
        sys.executable,
        "-u",
        "-c",
        (
            "import sys; from pathlib import Path;"
            f"sys.path.insert(0, {str(RB_DIR)!r});"
            "import run_experiment as rx; from robots import ROBOTS;"
            f"rx.RESULTS_DIR=Path({str(results_dir)!r});"
            f"rx.LOGS_DIR=Path({str(logs_dir)!r});"
            f"ROBOTS['go1']['vintix']=Path({str(model)!r});"
            f"rx.worker_eval('go1','vintix','{AXIS}',{SCALE},{seed},10,10)"
        ),
    ]
    lf = open(log, "w")
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    loco = str(VINTIX_ROOT.parent / "Genesis" / "examples" / "locomotion")
    env["PYTHONPATH"] = f"{VINTIX_ROOT}:{VINTIX_ROOT / 'scripts'}:{loco}:{env.get('PYTHONPATH', '')}"
    return subprocess.Popen(
        cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(VINTIX_ROOT), env=env
    )


def summarize() -> dict:
    rows = []
    for epoch, model in CHECKPOINTS.items():
        comps, rets = [], []
        for seed in SEEDS:
            mj = metrics_path(epoch, seed)
            if not mj.exists():
                continue
            m = json.loads(mj.read_text())
            comps.append(float(m["completion_rate"]))
            rets.append(float(m["mean_reward_per_episode"]))
        import statistics as st

        row = {
            "epoch": epoch,
            "ckpt": str(model),
            "n_seeds": len(comps),
            "completion_mean": (sum(comps) / len(comps)) if comps else None,
            "completion_std": st.stdev(comps) if len(comps) > 1 else None,
            "return_mean": (sum(rets) / len(rets)) if rets else None,
            "return_std": st.stdev(rets) if len(rets) > 1 else None,
            "completion_per_seed": comps,
            "return_per_seed": rets,
        }
        rows.append(row)
    out = {
        "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "axis": AXIS,
        "scale": SCALE,
        "seeds": SEEDS,
        "baselines": BASELINES,
        "rows": rows,
    }
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(out, indent=2) + "\n")
    return out


def main() -> None:
    jobs = []
    for epoch, model in CHECKPOINTS.items():
        if not model.is_dir():
            raise SystemExit(f"missing ckpt: {model}")
        for seed in SEEDS:
            if not episodes_csv(epoch, seed).exists():
                jobs.append((epoch, seed, model))
    print(f"[eval] pending={len(jobs)} ({jobs[:5]}...)", flush=True)
    running: dict[tuple[int, int], subprocess.Popen] = {}
    qi = 0
    while qi < len(jobs) or running:
        while qi < len(jobs) and len(running) < MAX_PARALLEL:
            epoch, seed, model = jobs[qi]
            qi += 1
            proc = launch(epoch, seed, model)
            running[(epoch, seed)] = proc
            print(f"[eval] start ep{epoch} seed{seed} pid={proc.pid}", flush=True)
        time.sleep(5)
        finished = []
        for key, proc in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            finished.append(key)
            print(f"[eval] done ep{key[0]} seed{key[1]} rc={rc}", flush=True)
        for key in finished:
            running.pop(key)
        STATUS.write_text(
            json.dumps(
                {
                    "pending_left": len(jobs) - qi,
                    "running": [f"ep{e}_s{s}" for e, s in running],
                    "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=2,
            )
            + "\n"
        )
    summary = summarize()
    print(json.dumps(summary, indent=2), flush=True)
    DONE_FLAG.parent.mkdir(parents=True, exist_ok=True)
    DONE_FLAG.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ") + "\n")
    print(f"[eval] DONE → {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
