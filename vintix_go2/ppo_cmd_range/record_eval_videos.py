#!/usr/bin/env python3
"""Record two eval videos for a PPO ckpt: random cmd ranges vs forward 1.0 m/s only."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

LOCO = Path("/workspace/Genesis/examples/locomotion")
sys.path.insert(0, str(LOCO))

import genesis as gs  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from train import (  # noqa: E402
    get_aliengo_cfgs,
    get_anymalb_cfgs,
    get_anymalc_cfgs,
    get_b1_cfgs,
    get_go1_cfgs,
    get_go2_cfgs,
    get_minicheetah_cfgs,
    get_train_cfg,
    get_unitreea1_cfgs,
    resolve_robot_type,
)
from go2_env import Go2Env  # noqa: E402
from go1_env import Go1Env  # noqa: E402
from minicheetah_env import MiniCheetahEnv  # noqa: E402
from a1_env import A1Env  # noqa: E402
from aliengo_env import AliengoEnv  # noqa: E402
from b1_env import B1Env  # noqa: E402
from anymalb_env import ANYmalBEnv  # noqa: E402
from anymalc_env import ANYmalCEnv  # noqa: E402

CFGS = {
    "go2": get_go2_cfgs,
    "go1": get_go1_cfgs,
    "minicheetah": get_minicheetah_cfgs,
    "unitreea1": get_unitreea1_cfgs,
    "a1": get_unitreea1_cfgs,
    "aliengo": get_aliengo_cfgs,
    "b1": get_b1_cfgs,
    "anymalb": get_anymalb_cfgs,
    "anymalc": get_anymalc_cfgs,
}
ENVS = {
    "go2": Go2Env,
    "go1": Go1Env,
    "minicheetah": MiniCheetahEnv,
    "unitreea1": A1Env,
    "a1": A1Env,
    "aliengo": AliengoEnv,
    "b1": B1Env,
    "anymalb": ANYmalBEnv,
    "anymalc": ANYmalCEnv,
}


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


def record_one(robot: str, model_path: Path, out_mp4: Path, mode: str, steps: int, seed: int) -> dict:
    robot = resolve_robot_type(robot)
    env_cfg, obs_cfg, reward_cfg, command_cfg = CFGS[robot]()
    command_cfg = _apply_cmd(command_cfg, mode)
    EnvCls = ENVS[robot]
    log_dir = str(out_mp4.parent / f"_runner_{mode}")
    os.makedirs(log_dir, exist_ok=True)

    env = EnvCls(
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
    # force a fresh command sample for env 0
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
    meta = {
        "robot": robot,
        "model": str(model_path),
        "mode": mode,
        "video": str(out_mp4),
        "steps": steps,
        "final_command_xyz_yaw": cmd,
        "command_cfg": command_cfg,
    }
    out_mp4.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    gs.init(logging_level="warning", precision="64")
    stem = args.robot
    metas = []
    for mode, name in [
        ("random_pm1", f"{stem}_random_cmd_pm1.mp4"),
        ("forward_1", f"{stem}_forward_1p0.mp4"),
    ]:
        metas.append(
            record_one(args.robot, args.model, args.out_dir / name, mode, args.steps, args.seed)
        )
    summary = args.out_dir / f"{stem}_video_summary.json"
    summary.write_text(json.dumps(metas, indent=2))
    print(json.dumps(metas, indent=2))


if __name__ == "__main__":
    main()
