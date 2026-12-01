#!/usr/bin/env python3
"""CPU diagnosis for #29 Go1 1.0x collapse vs #21.

Compares teacher-forced action MSE / norms on a training trajectory slice,
and simulates the eval-time first-token body replacement on short contexts.
Does not touch GPU training jobs or common code.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from embodiment_schema import task_body_vector  # noqa: E402
from vintix.vintix import Vintix  # noqa: E402

EXP = Path(__file__).resolve().parents[1]
MORPH_CKPT = EXP / "models/dr_narrow_morph_5epochs/dr_narrow_morph_5epochs/0004_epoch"
BASE_CKPT = ROOT / (
    "dr_narrow_vintix_bodyscale/models/dr_narrow_success_5epochs/"
    "dr_narrow_success_5epochs/0004_epoch"
)
BODY_PARAMS = EXP / "configs/body_params.json"
H5 = ROOT / "data/dr_narrow_success/dr_narrow_seed001/trajectories_env_0000.h5"
TASK = "dr_narrow_seed001"
SEQ = 256
OUT = EXP / "results/diagnose_baseline_collapse.json"


def load_slice(path: Path, seq: int):
    with h5py.File(path, "r") as f:
        g0 = f[list(f.keys())[0]]
        # AD h5 layout: proprio_observation (T+1), action/reward/step_num (T)
        obs_full = np.asarray(g0["proprio_observation"], dtype=np.float32)
        act = np.asarray(g0["action"], dtype=np.float32)
        rew = np.asarray(g0["reward"], dtype=np.float32)
        step_full = np.asarray(g0["step_num"], dtype=np.int32)
    # align to action length: obs_t with action_t
    t = min(seq, len(act))
    obs = obs_full[:t]
    act = act[:t]
    rew = rew[:t]
    step = step_full[:t]
    prev_a = np.zeros_like(act)
    prev_a[1:] = act[:-1]
    prev_r = np.zeros((t, 1), dtype=np.float32)
    prev_r[1:, 0] = rew[:-1]
    return obs, prev_a, prev_r, step, act


def load_model(path: Path) -> Vintix:
    m = Vintix()
    m.load_model(str(path))
    m.eval()
    m.to(torch.device("cpu"))
    return m


@torch.no_grad()
def predict(model: Vintix, task: str, obs, prev_a, prev_r, step, body=None):
    batch = [{
        "observation": torch.tensor(obs),
        "prev_action": torch.tensor(prev_a),
        "prev_reward": torch.tensor(prev_r),
        "step_num": torch.tensor(step),
        "task_name": task,
    }]
    if body is not None:
        batch[0]["body_param"] = torch.tensor(np.asarray(body, dtype=np.float32))
    preds, meta = model(batch)
    pred = preds[0].detach().cpu().numpy()
    return pred, meta[0]


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def main():
    obs, prev_a, prev_r, step, target_a = load_slice(H5, SEQ)
    bp = json.loads(BODY_PARAMS.read_text())
    body_train = task_body_vector(bp, TASK)
    body_go1 = task_body_vector(bp, "go1_walking_ad")
    body_raw = bp["tasks"][TASK]["body_param_vector"]

    morph = load_model(MORPH_CKPT)
    base = load_model(BASE_CKPT)

    report = {
        "task": TASK,
        "seq": int(len(obs)),
        "obs_shape": list(obs.shape),
        "action_shape": list(target_a.shape),
        "body_train_norm": body_train,
        "body_go1_norm": body_go1,
    }

    # --- ID teacher forcing ---
    pred_m, meta_m = predict(morph, TASK, obs, prev_a, prev_r, step, body_train)
    pred_b, meta_b = predict(base, TASK, obs, prev_a, prev_r, step, body=None)

    # morph loss skips index 0
    report["morph_meta_body_prefix"] = bool(meta_m.get("body_token_prefix"))
    report["morph_mse_full"] = mse(pred_m, target_a)
    report["morph_mse_from1"] = mse(pred_m[1:], target_a[1:])
    report["base_mse_full"] = mse(pred_b, target_a)
    report["base_mse_from1"] = mse(pred_b[1:], target_a[1:])
    report["morph_pred_norm_mean"] = float(np.linalg.norm(pred_m, axis=-1).mean())
    report["base_pred_norm_mean"] = float(np.linalg.norm(pred_b, axis=-1).mean())
    report["target_norm_mean"] = float(np.linalg.norm(target_a, axis=-1).mean())
    report["morph_vs_base_mse"] = mse(pred_m, pred_b)

    # wrong body / raw body / zero
    pred_raw, _ = predict(morph, TASK, obs, prev_a, prev_r, step, body_raw)
    pred_go1b, _ = predict(morph, TASK, obs, prev_a, prev_r, step, body_go1)
    pred_zero, _ = predict(morph, TASK, obs, prev_a, prev_r, step, np.zeros(8, np.float32))
    report["morph_mse_from1_raw_body"] = mse(pred_raw[1:], target_a[1:])
    report["morph_mse_from1_go1_body_on_train_traj"] = mse(pred_go1b[1:], target_a[1:])
    report["morph_mse_from1_zero_body"] = mse(pred_zero[1:], target_a[1:])

    # short-context first actions (eval start)
    short = {}
    for T in (1, 2, 4, 8, 16):
        pm, _ = predict(morph, TASK, obs[:T], prev_a[:T], prev_r[:T], step[:T], body_train)
        pb, _ = predict(base, TASK, obs[:T], prev_a[:T], prev_r[:T], step[:T], None)
        short[str(T)] = {
            "morph_last_action": pm[-1].tolist(),
            "base_last_action": pb[-1].tolist(),
            "morph_last_norm": float(np.linalg.norm(pm[-1])),
            "base_last_norm": float(np.linalg.norm(pb[-1])),
            "target_last_norm": float(np.linalg.norm(target_a[T - 1])),
            "morph_last_mse_vs_target": mse(pm[-1], target_a[T - 1]),
            "base_last_mse_vs_target": mse(pb[-1], target_a[T - 1]),
        }
    report["short_context"] = short

    # go1 unknown-task path: add_task with averaged stats, predict on train obs (proxy)
    # (does not prove go1 walking; checks whether unknown-task+body still yields finite actions)
    stats_inner = {
        "observation_shape": {"proprio": [int(obs.shape[-1])]},
        "action_dim": int(target_a.shape[-1]),
        "action_type": "continuous",
        "obs_mean": np.mean(
            [np.asarray(v["obs_mean"], dtype=np.float32) for v in morph.metadata.values()],
            axis=0,
        ).tolist(),
        "obs_std": np.mean(
            [np.asarray(v["obs_std"], dtype=np.float32) for v in morph.metadata.values()],
            axis=0,
        ).tolist(),
        "acs_mean": np.mean(
            [np.asarray(v["acs_mean"], dtype=np.float32) for v in morph.metadata.values()],
            axis=0,
        ).tolist(),
        "acs_std": np.mean(
            [np.asarray(v["acs_std"], dtype=np.float32) for v in morph.metadata.values()],
            axis=0,
        ).tolist(),
    }
    # add_task expects {task_name: stats_dict}
    morph.add_task(
        "go1_walking_ad",
        "quadruped_locomotion",
        {"go1_walking_ad": stats_inner},
        rew_scale=1.0,
    )
    pred_g, _ = predict(
        morph, "go1_walking_ad", obs[:16], prev_a[:16], prev_r[:16], step[:16], body_go1
    )
    report["go1_unknown_task_short16"] = {
        "pred_norm_mean": float(np.linalg.norm(pred_g, axis=-1).mean()),
        "last_norm": float(np.linalg.norm(pred_g[-1])),
        "finite": bool(np.isfinite(pred_g).all()),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in report if k != "short_context"}, indent=2))
    print("short_context:")
    for k, v in report["short_context"].items():
        print(
            f"  T={k}: morph_n={v['morph_last_norm']:.3f} base_n={v['base_last_norm']:.3f} "
            f"morph_mse={v['morph_last_mse_vs_target']:.4f} base_mse={v['base_last_mse_vs_target']:.4f}"
        )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
