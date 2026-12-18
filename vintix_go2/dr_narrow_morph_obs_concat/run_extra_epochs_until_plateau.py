#!/usr/bin/env python3
"""#30 obs-concat: resume from 0004 (5ep), +5 epochs, eval Go1 mass=1.0, plateau rule.

Same Issue #30. Plateau = 2 consecutive non-improvements on completion
(or return if completion tied), or max_epochs.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
VINTIX_ROOT = EXP.parent
BASE_NAME = "dr_narrow_morph_obs_concat_5epochs"
BASE_CKPT_ROOT = EXP / "models" / BASE_NAME / BASE_NAME
CONT_NAME = "dr_narrow_morph_obs_concat_cont"
CONT_ROOT = EXP / "models" / CONT_NAME / CONT_NAME
PY = os.environ.get("PY", "/opt/conda/bin/python")

STEP_EPOCHS = 5
START_DONE_EPOCHS = 5
MAX_EPOCHS = int(os.environ.get("EXTRA_MAX_EPOCHS", "25"))
SEEDS = list(range(10))
SCALE = 1.0
AXIS = "mass"
MAX_PARALLEL = 2
STATUS = EXP / "logs" / "extra_epochs_status.json"
SUMMARY = EXP / "results" / "extra_epochs_mass1_summary.json"
LOG = EXP / "logs" / "extra_epochs_until_plateau.out"


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def epoch_folder(n: int) -> str:
    return f"{n - 1:04d}_epoch"


def resolve_ckpt(n: int) -> Path:
    p = (BASE_CKPT_ROOT if n <= START_DONE_EPOCHS else CONT_ROOT) / epoch_folder(n)
    if not (p / "model.pth").exists():
        raise FileNotFoundError(p)
    return p


def write_status(**kwargs) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(
        json.dumps({"updated": time.strftime("%Y-%m-%d %H:%M:%S"), **kwargs}, indent=2)
        + "\n"
    )


def train_to(n_epochs_target: int, load_ckpt: Path, start_epoch: int) -> None:
    out = EXP / "models" / CONT_NAME
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{VINTIX_ROOT}:{VINTIX_ROOT / 'scripts'}:{env.get('PYTHONPATH', '')}"
    if not env.get("WANDB_MODE"):
        env["WANDB_MODE"] = "online" if env.get("WANDB_API_KEY") else "offline"
    env["WANDB_DIR"] = str(EXP)
    build = VINTIX_ROOT / "dr_narrow_vintix_bodyscale" / "build_dataset.py"
    if build.exists():
        subprocess.run([PY, "-u", str(build)], cwd=str(VINTIX_ROOT), check=False)

    cmd = [
        PY, "-u", str(VINTIX_ROOT / "scripts" / "train_vintix.py"),
        "--data_dir", str(VINTIX_ROOT / "data"),
        "--dataset_config_paths",
        '["dr_narrow_vintix_bodyscale/configs/dr_narrow_success_dataset.yaml"]',
        "--context_len", "2048",
        "--trajectory_sparsity", "128",
        "--lr", "0.0003",
        "--weight_decay", "0.1",
        "--precision", "bf16",
        "--grad_accum_steps", "8",
        "--warmup_ratio", "0.005",
        "--batch_size", "8",
        "--seed", "5",
        "--epochs", str(n_epochs_target),
        "--start_epoch", str(start_epoch),
        "--save_every", "1",
        "--load_ckpt", str(load_ckpt),
        "--stats_path", str(EXP / "stats.json"),
        "--project", "Vintix_Go2",
        "--group", "dr_narrow_morph_obs_concat",
        "--name", CONT_NAME,
        "--save_dir", str(out),
        "--obs_body_concat", "true",
        "--body_params_path", str(EXP / "configs" / "body_params.json"),
    ]
    log(f"train start_epoch={start_epoch} epochs={n_epochs_target} load={load_ckpt}")
    write_status(phase="train", start_epoch=start_epoch, epochs=n_epochs_target)
    train_log = EXP / "logs" / f"train_cont_to_{n_epochs_target}.log"
    with open(train_log, "w") as lf:
        rc = subprocess.run(
            cmd, cwd=str(VINTIX_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT
        )
    if rc.returncode != 0:
        raise RuntimeError(f"train failed rc={rc.returncode}; see {train_log}")
    ckpt = CONT_ROOT / epoch_folder(n_epochs_target)
    if not (ckpt / "model.pth").exists():
        raise FileNotFoundError(ckpt)
    log(f"train done → {ckpt}")


def eval_mass1(n_epochs_done: int) -> dict:
    folder = epoch_folder(n_epochs_done)
    tag = folder.replace("_epoch", "")
    model = resolve_ckpt(n_epochs_done)
    results = EXP / "results" / f"mass1_{tag}"
    logs = EXP / "logs" / f"eval_mass1_{tag}"
    results.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(VINTIX_ROOT / "robot_body_scale_zeroshot"))
    from robots import scale_tag as st

    def csv_path(seed: int) -> Path:
        return (
            results
            / "go1"
            / "vintix"
            / AXIS
            / f"{st(SCALE)}_seed{seed}"
            / "go1_10envs_10episodes_episodes.csv"
        )

    pending = [s for s in SEEDS if not csv_path(s).exists()]
    log(f"eval mass1.0 ep={n_epochs_done} pending={len(pending)} model={model}")
    write_status(phase="eval", n_epochs_done=n_epochs_done, pending=len(pending))

    # Transient Genesis segfaults (rc=-11) are common; retry before failing the wave.
    max_attempts = int(os.environ.get("EVAL_SEED_MAX_ATTEMPTS", "3"))
    attempts: dict[int, int] = {s: 0 for s in pending}
    running = []
    idx = 0
    worker = EXP / "eval_go1_worker.py"
    while idx < len(pending) or running:
        while idx < len(pending) and len(running) < MAX_PARALLEL:
            seed = pending[idx]
            idx += 1
            attempts[seed] = attempts.get(seed, 0) + 1
            logf = logs / f"mass_s1p000_seed{seed}.log"
            lf = open(logf, "w")
            env = os.environ.copy()
            loco = str(VINTIX_ROOT.parent / "Genesis" / "examples" / "locomotion")
            env["PYTHONPATH"] = (
                f"{VINTIX_ROOT}:{VINTIX_ROOT / 'scripts'}:{loco}:{env.get('PYTHONPATH', '')}"
            )
            cmd = [
                PY, "-u", str(worker),
                "--axis", AXIS,
                "--scale", str(SCALE),
                "--seed", str(seed),
                "--model", str(model),
                "--results_dir", str(results),
                "--logs_dir", str(logs),
            ]
            running.append(
                (
                    seed,
                    subprocess.Popen(
                        cmd,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        cwd=str(EXP),
                        env=env,
                    ),
                    lf,
                )
            )
        time.sleep(5)
        still = []
        for seed, proc, lf in running:
            rc = proc.poll()
            if rc is None:
                still.append((seed, proc, lf))
            else:
                lf.close()
                if rc != 0:
                    n_try = attempts.get(seed, 1)
                    if n_try < max_attempts:
                        log(
                            f"eval seed={seed} rc={rc} — retry {n_try}/{max_attempts}"
                        )
                        pending.append(seed)
                    else:
                        raise RuntimeError(
                            f"eval seed={seed} rc={rc} after {n_try} attempts"
                        )
        running = still

    comps, rets = [], []
    for seed in SEEDS:
        df = pd.read_csv(csv_path(seed))
        comps.append(float((df["episode_length"] >= 1000).mean()))
        rets.append(float(df["cumulative_reward"].mean()))
    row = {
        "n_epochs": n_epochs_done,
        "ckpt": folder,
        "n_seeds": len(comps),
        "completion_mean": float(sum(comps) / len(comps)),
        "completion_std": float(pd.Series(comps).std(ddof=0)),
        "return_mean": float(sum(rets) / len(rets)),
        "return_std": float(pd.Series(rets).std(ddof=0)),
        "model": str(model),
    }
    log(
        f"eval done ep={n_epochs_done} "
        f"comp={row['completion_mean']*100:.1f}% ret={row['return_mean']:.2f}"
    )
    return row


def load_baseline() -> list[dict]:
    return [
        {
            "n_epochs": 5,
            "ckpt": "0004_epoch",
            "n_seeds": 10,
            "completion_mean": 1.0,
            "completion_std": 0.0,
            "return_mean": 7.65,
            "return_std": 0.0,
            "model": str(BASE_CKPT_ROOT / "0004_epoch"),
            "baseline": True,
        }
    ]


def improved(prev: dict, cur: dict) -> bool:
    if cur["completion_mean"] > prev["completion_mean"] + 1e-12:
        return True
    if abs(cur["completion_mean"] - prev["completion_mean"]) < 1e-12:
        return cur["return_mean"] > prev["return_mean"] + 0.05
    return False


def pick_best(rows: list[dict]) -> dict:
    return max(rows, key=lambda r: (r["completion_mean"], r["return_mean"]))


def finalize(rows: list[dict], no_improve: int, stop_reason: str, adopted: dict) -> None:
    out = {
        "stop_reason": stop_reason,
        "adopted": adopted,
        "rows": rows,
        "no_improve": no_improve,
    }
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    (EXP / "logs" / "EXTRA_EPOCHS_PLATEAU_DONE").write_text(
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} {stop_reason} {adopted['ckpt']}\n"
    )
    write_status(phase="done", stop_reason=stop_reason, adopted=adopted)
    log(f"DONE {stop_reason} adopted={adopted['ckpt']}")


def run_loop(rows: list[dict], no_improve: int, current: int) -> None:
    adopted = None
    stop_reason = None
    while current < MAX_EPOCHS:
        next_n = current + STEP_EPOCHS
        if next_n > MAX_EPOCHS:
            stop_reason = "max_epochs"
            adopted = pick_best(rows)
            break
        ckpt = resolve_ckpt(next_n)
        if (ckpt / "model.pth").exists():
            log(f"train skip (ckpt exists) ep={next_n} → {ckpt}")
        else:
            train_to(next_n, resolve_ckpt(current), start_epoch=current)
        row = eval_mass1(next_n)
        # replace row if re-eval of same epoch
        rows = [r for r in rows if r["n_epochs"] != next_n] + [row]
        prev = [r for r in rows if r["n_epochs"] == current][0]
        if improved(prev, row):
            no_improve = 0
            log("improved")
        else:
            no_improve += 1
            log(f"no improve ({no_improve}/2)")
        current = next_n
        SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY.write_text(
            json.dumps({"rows": rows, "no_improve": no_improve}, indent=2) + "\n"
        )
        if no_improve >= 2:
            adopted = pick_best(rows)
            stop_reason = "plateau_2_points"
            break
    if adopted is None:
        adopted = pick_best(rows)
        stop_reason = stop_reason or "loop_end"
    finalize(rows, no_improve, stop_reason, adopted)


def main() -> None:
    rows = load_baseline()
    log(f"baseline: {[r['n_epochs'] for r in rows]}")
    run_loop(rows, no_improve=0, current=START_DONE_EPOCHS)


def resume_from_summary() -> None:
    """Resume after crash: keep finished rows, skip existing ckpts, re-eval pending seeds."""
    if not SUMMARY.exists():
        raise FileNotFoundError(SUMMARY)
    data = json.loads(SUMMARY.read_text())
    rows = list(data["rows"])
    no_improve = int(data.get("no_improve", 0))
    current = max(int(r["n_epochs"]) for r in rows)
    log(
        f"resume from summary: epochs={[r['n_epochs'] for r in rows]} "
        f"no_improve={no_improve} current={current}"
    )
    run_loop(rows, no_improve=no_improve, current=current)


if __name__ == "__main__":
    try:
        if "--resume" in sys.argv:
            resume_from_summary()
        else:
            main()
    except Exception as e:
        log(f"FATAL: {e}")
        write_status(phase="error", error=str(e))
        raise
