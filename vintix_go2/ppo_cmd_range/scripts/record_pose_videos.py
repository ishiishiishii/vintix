#!/usr/bin/env python3
"""Record eval videos for pose-override ckpt using that run's cfgs.pkl (joints/height)."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import torch

LOCO = Path("/workspace/Genesis/examples/locomotion")
sys.path.insert(0, str(LOCO))

import genesis as gs  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from train import get_train_cfg, resolve_robot_type  # noqa: E402
from go1_env import Go1Env  # noqa: E402


def _apply_cmd(command_cfg: dict, mode: str) -> dict:
    c = dict(command_cfg)
    if mode == "random_pm1":
        c["lin_vel_x_range"] = [-1.0, 1.0]
        c["lin_vel_y_range"] = [-1.0, 1.0]
        c["ang_vel_range"] = [-1.0, 1.0]
    elif mode == "forward_1":
        c["lin_vel_x_range"] = [1.0, 1.0]
        c["lin_vel_y_range"] = [0.0, 0.0]
        c["ang_vel_range"] = [0.0, 0.0]
    else:
        raise ValueError(mode)
    return c


def record_one(
    env_cfg: dict,
    obs_cfg: dict,
    reward_cfg: dict,
    command_cfg: dict,
    model_path: Path,
    out_mp4: Path,
    mode: str,
    steps: int,
    seed: int,
) -> dict:
    command_cfg = _apply_cmd(command_cfg, mode)
    log_dir = str(out_mp4.parent / f"_runner_{mode}")
    os.makedirs(log_dir, exist_ok=True)
    env = Go1Env(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=False,
    )
    train_cfg = get_train_cfg(f"video-{mode}", steps, seed=seed)
    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)
    runner.load(str(model_path))
    policy = runner.get_inference_policy(device=gs.device)

    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    if hasattr(env, "_resample_commands"):
        env._resample_commands(torch.tensor([0], device=gs.device, dtype=torch.long))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(env, "cam"):
        env.cam.set_pose(pos=(2.2, -2.0, 1.1), lookat=(0.0, 0.0, 0.35))
        env.cam.start_recording()

    for _ in range(steps):
        with torch.no_grad():
            act = policy(obs)
        obs, _rew, _reset, _extras = env.step(act)
        if isinstance(obs, tuple):
            obs = obs[0]
        if hasattr(env, "cam") and hasattr(env, "base_pos"):
            p = env.base_pos[0].detach().float().cpu().numpy()
            env.cam.set_pose(
                pos=(float(p[0]) + 2.2, float(p[1]) - 2.0, float(p[2]) + 0.9),
                lookat=(float(p[0]), float(p[1]), float(p[2]) + 0.25),
            )
            env.cam.render()

    if hasattr(env, "cam"):
        env.cam.stop_recording(save_to_filename=str(out_mp4), fps=int(1.0 / env.dt))

    cmd = env.commands[0].detach().float().cpu().tolist() if hasattr(env, "commands") else None
    return {
        "robot": "go1",
        "model": str(model_path),
        "mode": mode,
        "video": str(out_mp4),
        "steps": steps,
        "final_command_xyz_yaw": cmd,
        "command_cfg": command_cfg,
        "base_height_target": reward_cfg.get("base_height_target"),
        "base_init_pos": env_cfg.get("base_init_pos"),
        "default_joint_angles": env_cfg.get("default_joint_angles"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--stem", default="go1_pose_morfic")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    resolve_robot_type("go1")
    with open(args.log_dir / "cfgs.pkl", "rb") as f:
        env_cfg, obs_cfg, reward_cfg, command_cfg, _train = pickle.load(f)

    gs.init(logging_level="warning", precision="64")
    metas = []
    for mode, name in [
        ("random_pm1", f"{args.stem}_random_cmd_pm1.mp4"),
        ("forward_1", f"{args.stem}_forward_1p0.mp4"),
    ]:
        metas.append(
            record_one(
                dict(env_cfg),
                dict(obs_cfg),
                dict(reward_cfg),
                dict(command_cfg),
                args.model,
                args.out_dir / name,
                mode,
                args.steps,
                args.seed,
            )
        )
    summary = args.out_dir / f"{args.stem}_video_summary.json"
    summary.write_text(json.dumps(metas, indent=2))
    print(json.dumps(metas, indent=2))


if __name__ == "__main__":
    main()
