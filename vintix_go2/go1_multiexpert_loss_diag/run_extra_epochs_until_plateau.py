#!/usr/bin/env python3
"""Resume multi-expert Vintix from 0014_epoch; train +5 epochs, eval mass=1.0, repeat.

Plateau: completion mean does not improve for 2 consecutive eval points.
Also stop if completion reaches 100%, or max_epochs is hit.

Adopted ckpt = best completion among evaluated points (tie-break: higher return).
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
SRC_DATA = VINTIX_ROOT / "go1_multiexpert_noise_ad" / "data"
BASE_CKPT_ROOT = (
    EXP
    / "models"
    / "go1_multiexpert_300_15epochs"
    / "go1_multiexpert_300_15epochs"
)
CONT_NAME = "go1_multiexpert_300_cont"
CONT_ROOT = EXP / "models" / CONT_NAME / CONT_NAME
PY = os.environ.get("PY", "/opt/conda/bin/python")
RB_DIR = VINTIX_ROOT / "robot_body_scale_zeroshot"

STEP_EPOCHS = 5
START_DONE_EPOCHS = 15  # 0014_epoch == after 15 epochs
MAX_EPOCHS = int(os.environ.get("EXTRA_MAX_EPOCHS", "50"))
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


def epoch_folder(n_epochs_done: int) -> str:
    """Folder name after completing n_epochs_done epochs (0-indexed last ep)."""
    return f"{n_epochs_done - 1:04d}_epoch"


def resolve_ckpt(n_epochs_done: int) -> Path:
    if n_epochs_done <= START_DONE_EPOCHS:
        p = BASE_CKPT_ROOT / epoch_folder(n_epochs_done)
    else:
        p = CONT_ROOT / epoch_folder(n_epochs_done)
    if not (p / "model.pth").exists():
        raise FileNotFoundError(p)
    return p


def write_status(**kwargs) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    payload = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), **kwargs}
    STATUS.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def train_to(n_epochs_target: int, load_ckpt: Path, start_epoch: int) -> None:
    """Train epochs [start_epoch, n_epochs_target)."""
    out = EXP / "models" / CONT_NAME
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{VINTIX_ROOT}:{VINTIX_ROOT / 'scripts'}:{env.get('PYTHONPATH', '')}"
    if not env.get("WANDB_MODE"):
        env["WANDB_MODE"] = "online" if env.get("WANDB_API_KEY") else "offline"
    env["WANDB_DIR"] = str(EXP)

    cmd = [
        PY,
        "-u",
        str(VINTIX_ROOT / "scripts" / "train_vintix.py"),
        "--data_dir",
        str(VINTIX_ROOT / "go1_multiexpert_noise_ad" / "data"),
        "--dataset_config_paths",
        '["go1_multiexpert_noise_ad/configs/go1_multiexpert_300_dataset.yaml"]',
        "--context_len",
        "2048",
        "--trajectory_sparsity",
        "128",
        "--lr",
        "0.0003",
        "--weight_decay",
        "0.1",
        "--precision",
        "bf16",
        "--grad_accum_steps",
        "8",
        "--warmup_ratio",
        "0.005",
        "--batch_size",
        "8",
        "--seed",
        "5",
        "--epochs",
        str(n_epochs_target),
        "--start_epoch",
        str(start_epoch),
        "--save_every",
        "1",
        "--load_ckpt",
        str(load_ckpt),
        "--stats_path",
        str(EXP / "stats.json"),
        "--project",
        "Vintix_Go2",
        "--group",
        "go1_multiexpert_loss_diag",
        "--name",
        CONT_NAME,
        "--save_dir",
        str(out),
    ]
    log(f"train start_epoch={start_epoch} epochs={n_epochs_target} load={load_ckpt}")
    write_status(
        phase="train",
        start_epoch=start_epoch,
        epochs=n_epochs_target,
        load_ckpt=str(load_ckpt),
    )
    train_log = EXP / "logs" / f"train_cont_to_{n_epochs_target}.log"
    with open(train_log, "w") as lf:
        proc = subprocess.run(
            cmd,
            cwd=str(VINTIX_ROOT),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"train failed rc={proc.returncode}; see {train_log}")
    ckpt = CONT_ROOT / epoch_folder(n_epochs_target)
    if not (ckpt / "model.pth").exists():
        raise FileNotFoundError(f"missing ckpt after train: {ckpt}")
    log(f"train done → {ckpt}")


def episodes_csv(tag: str, seed: int) -> Path:
    scale_tag = f"s{SCALE:.3f}".replace(".", "p")
    return (
        EXP
        / "results"
        / f"mass1_{tag}"
        / "go1"
        / "vintix"
        / AXIS
        / f"{scale_tag}_seed{seed}"
        / "go1_10envs_10episodes_episodes.csv"
    )


def eval_mass1(n_epochs_done: int) -> dict:
    folder = epoch_folder(n_epochs_done)
    tag = folder.replace("_epoch", "")
    model = resolve_ckpt(n_epochs_done)
    results = EXP / "results" / f"mass1_{tag}"
    logs = EXP / "logs" / f"eval_mass1_{tag}"
    results.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    pending = [s for s in SEEDS if not episodes_csv(tag, s).exists()]
    log(f"eval mass1.0 epochs_done={n_epochs_done} ckpt={model} pending={len(pending)}")
    write_status(phase="eval", n_epochs_done=n_epochs_done, pending=len(pending))

    running: list[tuple[int, subprocess.Popen, object]] = []
    loco = str(VINTIX_ROOT.parent / "Genesis" / "examples" / "locomotion")

    def launch(seed: int) -> tuple[int, subprocess.Popen, object]:
        logf = logs / f"mass_s1p000_seed{seed}.log"
        lf = open(logf, "w")
        env = os.environ.copy()
        env["PYTHONPATH"] = (
            f"{VINTIX_ROOT}:{VINTIX_ROOT / 'scripts'}:{loco}:{env.get('PYTHONPATH', '')}"
        )
        cmd = [
            PY,
            "-u",
            "-c",
            (
                "import sys; from pathlib import Path;"
                f"sys.path.insert(0, {str(RB_DIR)!r});"
                "import run_experiment as rx; from robots import ROBOTS;"
                f"rx.RESULTS_DIR=Path({str(results)!r});"
                f"rx.LOGS_DIR=Path({str(logs)!r});"
                f"ROBOTS['go1']['vintix']=Path({str(model)!r});"
                f"rx.worker_eval('go1','vintix','{AXIS}',{SCALE},{seed},10,10)"
            ),
        ]
        return seed, subprocess.Popen(
            cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(VINTIX_ROOT), env=env
        ), lf

    idx = 0
    while idx < len(pending) or running:
        while idx < len(pending) and len(running) < MAX_PARALLEL:
            running.append(launch(pending[idx]))
            idx += 1
        time.sleep(5)
        still = []
        for seed, proc, lf in running:
            rc = proc.poll()
            if rc is None:
                still.append((seed, proc, lf))
            else:
                lf.close()
                if rc != 0:
                    raise RuntimeError(f"eval seed={seed} failed rc={rc}")
        running = still

    comps, rets = [], []
    for seed in SEEDS:
        csv = episodes_csv(tag, seed)
        df = pd.read_csv(csv)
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
        f"eval done ep={n_epochs_done} comp={row['completion_mean']*100:.1f}%±{row['completion_std']*100:.1f} "
        f"ret={row['return_mean']:.2f}±{row['return_std']:.2f}"
    )
    return row


def load_baseline_rows() -> list[dict]:
    """Include existing 5/10/15 results so plateau uses prior curve."""
    src = EXP / "results" / "mass1_epochs_summary.json"
    rows = []
    if src.exists():
        data = json.loads(src.read_text())
        for r in data.get("rows", []):
            if r.get("completion_mean") is None:
                continue
            if "epoch_num" in r:
                n = int(r["epoch_num"])
                ckpt = r.get("epoch_ckpt") or f"{n-1:04d}_epoch"
            else:
                ep_name = r.get("epoch") or r.get("ckpt")
                if not ep_name:
                    continue
                n = int(str(ep_name).replace("_epoch", "")) + 1
                ckpt = f"{n-1:04d}_epoch"
            rows.append(
                {
                    "n_epochs": n,
                    "ckpt": ckpt,
                    "n_seeds": r.get("n_seeds", 10),
                    "completion_mean": float(r["completion_mean"]),
                    "completion_std": float(r.get("completion_std") or 0.0),
                    "return_mean": float(r["return_mean"]),
                    "return_std": float(r.get("return_std") or 0.0),
                    "model": str(BASE_CKPT_ROOT / ckpt),
                    "baseline": True,
                }
            )
    if not rows:
        known = [
            ("0004_epoch", 5, 0.394, 0.141, 8.87, 2.89),
            ("0009_epoch", 10, 0.775, 0.046, 16.38, 0.91),
            ("0014_epoch", 15, 0.895, 0.018, 19.22, 0.39),
        ]
        for ckpt, n, cm, cs, rm, rs in known:
            rows.append(
                {
                    "n_epochs": n,
                    "ckpt": ckpt,
                    "n_seeds": 10,
                    "completion_mean": cm,
                    "completion_std": cs,
                    "return_mean": rm,
                    "return_std": rs,
                    "model": str(BASE_CKPT_ROOT / ckpt),
                    "baseline": True,
                }
            )
    return sorted(rows, key=lambda x: x["n_epochs"])

def improved(prev: dict, cur: dict) -> bool:
    """Strict improvement on completion mean."""
    return cur["completion_mean"] > prev["completion_mean"]


def pick_best(rows: list[dict]) -> dict:
    return max(rows, key=lambda r: (r["completion_mean"], r["return_mean"]))


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    rows = load_baseline_rows()
    log(f"baseline points: {[r['n_epochs'] for r in rows]}")

    # Ensure 15 is present
    if not any(r["n_epochs"] == START_DONE_EPOCHS for r in rows):
        rows.append(eval_mass1(START_DONE_EPOCHS))
        rows = sorted(rows, key=lambda x: x["n_epochs"])

    no_improve_streak = 0
    current = START_DONE_EPOCHS
    adopted = None
    stop_reason = None

    while current < MAX_EPOCHS:
        # Check 100% on latest
        latest = [r for r in rows if r["n_epochs"] == current][0]
        if latest["completion_mean"] >= 1.0 - 1e-12:
            adopted = latest
            stop_reason = "reached_100pct"
            break

        next_n = current + STEP_EPOCHS
        if next_n > MAX_EPOCHS:
            stop_reason = "max_epochs"
            adopted = pick_best(rows)
            break

        load_ckpt = resolve_ckpt(current)
        train_to(next_n, load_ckpt=load_ckpt, start_epoch=current)
        row = eval_mass1(next_n)
        rows.append(row)
        rows = sorted(rows, key=lambda x: x["n_epochs"])

        prev = [r for r in rows if r["n_epochs"] == current][0]
        if improved(prev, row):
            no_improve_streak = 0
            log(f"improved: {prev['completion_mean']:.4f} → {row['completion_mean']:.4f}")
        else:
            no_improve_streak += 1
            log(
                f"no improve ({no_improve_streak}/2): "
                f"{prev['completion_mean']:.4f} → {row['completion_mean']:.4f}"
            )

        current = next_n
        SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY.write_text(
            json.dumps({"rows": rows, "no_improve_streak": no_improve_streak}, indent=2)
            + "\n"
        )

        if row["completion_mean"] >= 1.0 - 1e-12:
            adopted = row
            stop_reason = "reached_100pct"
            break
        if no_improve_streak >= 2:
            adopted = pick_best(rows)
            stop_reason = "plateau_2_points"
            break

    if adopted is None:
        adopted = pick_best(rows)
        stop_reason = stop_reason or "loop_end"

    out = {
        "stop_reason": stop_reason,
        "adopted": adopted,
        "rows": rows,
        "plateau_rule": "no completion improvement for 2 consecutive +5-epoch evals",
        "max_epochs": MAX_EPOCHS,
    }
    SUMMARY.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    (EXP / "logs" / "EXTRA_EPOCHS_PLATEAU_DONE").write_text(
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} reason={stop_reason} "
        f"adopted={adopted['ckpt']} comp={adopted['completion_mean']}\n"
    )
    write_status(phase="done", stop_reason=stop_reason, adopted=adopted)
    log(f"DONE reason={stop_reason} adopted={adopted['ckpt']} "
        f"comp={adopted['completion_mean']*100:.1f}% ret={adopted['return_mean']:.2f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        write_status(phase="error", error=str(e))
        raise
