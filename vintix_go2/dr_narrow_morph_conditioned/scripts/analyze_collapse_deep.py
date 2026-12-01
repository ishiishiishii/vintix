#!/usr/bin/env python3
"""Deep CPU analysis for #29 closed-loop collapse vs #21.

Focus:
1) T=1 first-action uses body slot (loss-masked in training)
2) Self-fed action drift on a training trajectory (proxy closed loop)
3) Body vector OOD of Go1 vs train 65
4) Token L2: body vs SAR
5) Eval episode-length stats already on disk

Does not touch GPU / collect jobs.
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
OUT = EXP / "results/analyze_collapse_deep.json"


def load_slice(path: Path, seq: int):
    with h5py.File(path, "r") as f:
        g0 = f[list(f.keys())[0]]
        obs_full = np.asarray(g0["proprio_observation"], dtype=np.float32)
        act = np.asarray(g0["action"], dtype=np.float32)
        rew = np.asarray(g0["reward"], dtype=np.float32)
        step_full = np.asarray(g0["step_num"], dtype=np.int32)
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


@torch.no_grad()
def encode_tokens(model: Vintix, task: str, obs, prev_a, prev_r, step, body=None):
    batch = [{
        "observation": torch.tensor(obs),
        "prev_action": torch.tensor(prev_a),
        "prev_reward": torch.tensor(prev_r),
        "step_num": torch.tensor(step),
        "task_name": task,
    }]
    if body is not None:
        batch[0]["body_param"] = torch.tensor(np.asarray(body, dtype=np.float32))
    out = model.encoder.forward(batch)
    return out["input_tokens"][0].detach().cpu().numpy()


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def corr(a, b):
    a = a.reshape(-1)
    b = b.reshape(-1)
    if a.std() < 1e-8 or b.std() < 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def self_feed(model, task, obs, step, target_a, body, horizon: int):
    """Eval-like: use last pred as next prev_action; keep GT obs (proxy)."""
    preds = []
    prev_a = np.zeros((1, target_a.shape[-1]), dtype=np.float32)
    prev_r = np.zeros((1, 1), dtype=np.float32)
    for t in range(horizon):
        o = obs[: t + 1]
        sn = step[: t + 1]
        # grow prev buffers
        if t == 0:
            pa, pr = prev_a, prev_r
        else:
            pa = np.zeros((t + 1, target_a.shape[-1]), dtype=np.float32)
            pr = np.zeros((t + 1, 1), dtype=np.float32)
            pa[1:] = np.asarray(preds)
            # rewards unknown in proxy: zeros after first
        pred, _ = predict(model, task, o, pa, pr, sn, body)
        a = pred[-1]
        preds.append(a)
    preds = np.stack(preds, axis=0)
    return {
        "mse_vs_target": mse(preds, target_a[:horizon]),
        "corr_vs_target": corr(preds, target_a[:horizon]),
        "norm_mean": float(np.linalg.norm(preds, axis=-1).mean()),
        "first_norm": float(np.linalg.norm(preds[0])),
        "first_mse": mse(preds[0], target_a[0]),
        "step16_mse": mse(preds[min(15, horizon - 1)], target_a[min(15, horizon - 1)]),
        "cum_mse": [mse(preds[:k], target_a[:k]) for k in (1, 2, 4, 8, 16, 32, 64) if k <= horizon],
    }


def main():
    obs, prev_a, prev_r, step, target_a = load_slice(H5, 128)
    bp = json.loads(BODY_PARAMS.read_text())
    body_train = np.asarray(task_body_vector(bp, TASK), dtype=np.float32)
    body_go1 = np.asarray(task_body_vector(bp, "go1_walking_ad"), dtype=np.float32)

    # --- body OOD ---
    train_vecs = []
    for name, meta in bp["tasks"].items():
        if meta.get("role") == "eval_holdout":
            continue
        train_vecs.append(task_body_vector(bp, name))
    train_vecs = np.asarray(train_vecs, dtype=np.float32)
    go1 = body_go1
    # mahalanobis with diag std (already z-scored so cov~I if train)
    d2 = float(np.sum(go1 ** 2))
    train_d2 = np.sum(train_vecs ** 2, axis=1)
    ood = {
        "go1_zscore": go1.tolist(),
        "go1_l2": float(np.linalg.norm(go1)),
        "go1_sq_mahal_approx": d2,
        "train_l2_mean": float(np.linalg.norm(train_vecs, axis=1).mean()),
        "train_l2_p95": float(np.percentile(np.linalg.norm(train_vecs, axis=1), 95)),
        "go1_max_abs_z": float(np.max(np.abs(go1))),
        "go1_argmax_abs_z_name": bp["body_param_names"][int(np.argmax(np.abs(go1)))],
        "n_train": int(len(train_vecs)),
        "fraction_train_farther_than_go1": float(np.mean(train_d2 > d2)),
    }

    morph = load_model(MORPH_CKPT)
    base = load_model(BASE_CKPT)

    report: dict = {"ood_go1": ood}

    # --- token L2 ---
    tok = encode_tokens(morph, TASK, obs[:64], prev_a[:64], prev_r[:64], step[:64], body_train)
    report["token_l2"] = {
        "body_l2": float(np.linalg.norm(tok[0])),
        "sar_l2_mean": float(np.linalg.norm(tok[1:], axis=-1).mean()),
        "sar_l2_std": float(np.linalg.norm(tok[1:], axis=-1).std()),
        "body_over_sar_mean": float(
            np.linalg.norm(tok[0]) / max(1e-8, np.linalg.norm(tok[1:], axis=-1).mean())
        ),
        "seq_len_after_replace": int(tok.shape[0]),
    }
    # T=1 token is body only
    tok1 = encode_tokens(morph, TASK, obs[:1], prev_a[:1], prev_r[:1], step[:1], body_train)
    report["token_l2"]["T1_len"] = int(tok1.shape[0])
    report["token_l2"]["T1_is_body_only"] = bool(tok1.shape[0] == 1)

    # --- first actions (eval uses pred[-1] at each T) ---
    first = {}
    for T in (1, 2, 3, 4, 8, 16):
        pm, _ = predict(morph, TASK, obs[:T], prev_a[:T], prev_r[:T], step[:T], body_train)
        pb, _ = predict(base, TASK, obs[:T], prev_a[:T], prev_r[:T], step[:T], None)
        # what eval takes
        am, ab = pm[-1], pb[-1]
        # alignment: for morph, pred[i] for i>=1 trained vs target[i]; pred[0] untrained
        first[f"T{T}"] = {
            "morph_used_action_norm": float(np.linalg.norm(am)),
            "base_used_action_norm": float(np.linalg.norm(ab)),
            "target_norm": float(np.linalg.norm(target_a[T - 1])),
            "morph_mse_used_vs_target": mse(am, target_a[T - 1]),
            "base_mse_used_vs_target": mse(ab, target_a[T - 1]),
            "morph_vs_base_mse_used": mse(am, ab),
            "morph_corr_full_vs_target": corr(pm, target_a[:T]),
            "base_corr_full_vs_target": corr(pb, target_a[:T]),
            "morph_pred0_norm": float(np.linalg.norm(pm[0])),
            "n_preds": int(len(pm)),
        }
    report["first_actions"] = first

    # Teacher-forced vs self-fed drift
    H = 64
    report["teacher_forced"] = {
        "morph": {
            "mse": mse(
                predict(morph, TASK, obs[:H], prev_a[:H], prev_r[:H], step[:H], body_train)[0],
                target_a[:H],
            ),
            "mse_from1": mse(
                predict(morph, TASK, obs[:H], prev_a[:H], prev_r[:H], step[:H], body_train)[0][1:],
                target_a[1:H],
            ),
        },
        "base": {
            "mse": mse(
                predict(base, TASK, obs[:H], prev_a[:H], prev_r[:H], step[:H], None)[0],
                target_a[:H],
            ),
        },
    }
    report["self_feed_gt_obs"] = {
        "morph_train_body": self_feed(morph, TASK, obs, step, target_a, body_train, H),
        "morph_go1_body": self_feed(morph, TASK, obs, step, target_a, body_go1, H),
        "morph_zero_body": self_feed(morph, TASK, obs, step, target_a, np.zeros(8, np.float32), H),
        "base": self_feed(base, TASK, obs, step, target_a, None, H),
    }

    # Go1 unknown-task self-feed (add_task once)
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
    morph.add_task("go1_walking_ad", "quadruped_locomotion", {"go1_walking_ad": stats_inner}, 1.0)
    base.add_task("go1_walking_ad", "quadruped_locomotion", {"go1_walking_ad": stats_inner}, 1.0)
    report["self_feed_go1_task_gt_obs_proxy"] = {
        "morph": self_feed(morph, "go1_walking_ad", obs, step, target_a, body_go1, H),
        "base": self_feed(base, "go1_walking_ad", obs, step, target_a, None, H),
        "note": "GT obs from dr_narrow_seed001 — not real Go1 dynamics; compares policy reaction only",
    }

    # Disk eval lengths
    eval_rows = []
    for p in sorted((EXP / "results/go1").rglob("*_metrics.json")):
        md = json.loads(p.read_text())
        parts = p.parts
        i = parts.index("vintix")
        eval_rows.append(
            {
                "axis": parts[i + 1],
                "tag": parts[i + 2],
                "completion_rate": md.get("completion_rate"),
                "mean_episode_length": md.get("mean_episode_length"),
                "mean_reward_per_episode": md.get("mean_reward_per_episode"),
            }
        )
    report["eval_on_disk"] = {
        "n": len(eval_rows),
        "mean_ep_len": float(np.mean([r["mean_episode_length"] for r in eval_rows])),
        "max_ep_len": float(np.max([r["mean_episode_length"] for r in eval_rows])),
        "mean_completion": float(np.mean([r["completion_rate"] for r in eval_rows])),
        "rows": eval_rows,
    }

    # #21 baseline at mass 1.0 for contrast
    b21 = []
    root21 = ROOT / "dr_narrow_vintix_bodyscale/results/go1/vintix/mass"
    for seed in range(10):
        mp = root21 / f"s1p000_seed{seed}" / "go1_10envs_10episodes_metrics.json"
        if mp.exists():
            md = json.loads(mp.read_text())
            b21.append(md.get("completion_rate"))
    report["baseline21_mass1_completion"] = b21

    # Mechanism summary flags
    report["mechanism_flags"] = {
        "T1_eval_uses_loss_masked_body_slot": True,
        "encoder_replaces_first_SAR_not_true_prepend": True,
        "body_dropout_train": float(morph.conf.get("body_dropout", 0.0)),
        "param_delta_vs_base": 1301082 - 1231706,
        "hypothesis": (
            "At eval T=1 the only token is body; head pred[0] is never trained "
            "(loss skips index 0). That first action seeds the history and can "
            "collapse closed-loop even when teacher-forced MSE from index 1 looks OK."
        ),
    }

    OUT.write_text(json.dumps(report, indent=2))
    # compact print
    print("=== OOD Go1 ===")
    print(json.dumps(ood, indent=2))
    print("=== token_l2 ===")
    print(json.dumps(report["token_l2"], indent=2))
    print("=== first_actions ===")
    for k, v in first.items():
        print(
            f"{k}: morph_mse={v['morph_mse_used_vs_target']:.4f} "
            f"base_mse={v['base_mse_used_vs_target']:.4f} "
            f"morph_n={v['morph_used_action_norm']:.3f} base_n={v['base_used_action_norm']:.3f}"
        )
    print("=== self_feed cum_mse ===")
    for name, block in report["self_feed_gt_obs"].items():
        print(name, "first_mse", round(block["first_mse"], 4), "cum", [round(x, 4) for x in block["cum_mse"]])
    print("=== eval_on_disk ===")
    print(
        "n", report["eval_on_disk"]["n"],
        "mean_len", report["eval_on_disk"]["mean_ep_len"],
        "comp", report["eval_on_disk"]["mean_completion"],
    )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
