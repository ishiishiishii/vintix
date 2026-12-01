#!/usr/bin/env python3
"""Train-matched closed-loop eval for #29 morph vs #21 baseline.

Aligns with training better than Go1 zero-shot:
  - robot / task_name from the training set (known task, not add_task)
  - body vector from training body_params.json (morph only)
  - skip model action at history length 1 (body slot is loss-masked in train)

Each (policy, robot, seed) runs in its own subprocess (Genesis gs.init once).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import deque, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parents[1]
GENESIS_LOCO = Path("/workspace/Genesis/examples/locomotion")
PKG_ROOT = ROOT / "dr_robots_ppo_history/dr_narrow_genloco/generated"
SCRIPTS = ROOT / "scripts"

MORPH_CKPT = EXP / "models/dr_narrow_morph_5epochs/dr_narrow_morph_5epochs/0004_epoch"
BASE_CKPT = ROOT / (
    "dr_narrow_vintix_bodyscale/models/dr_narrow_success_5epochs/"
    "dr_narrow_success_5epochs/0004_epoch"
)
BODY_PARAMS = EXP / "configs/body_params.json"
OUT_DIR = EXP / "results/id_train_matched"
LOG_DIR = EXP / "logs/id_train_matched"
MAX_EPISODE_STEPS = 1000
CONTEXT_LEN = 2048
PY = "/opt/conda/bin/python"


class HistoryBuffer:
    def __init__(self, task_name: str, body_param=None, max_len: int = CONTEXT_LEN):
        self.task_name = task_name
        self.body_param = None if body_param is None else np.asarray(body_param, np.float32)
        self.observations = deque(maxlen=max_len)
        self.actions = deque(maxlen=max_len)
        self.rewards = deque(maxlen=max_len)
        self.step_nums = deque(maxlen=max_len)
        self.current_step = 0

    def add(self, obs, action, reward):
        self.observations.append(np.asarray(obs, np.float32).copy())
        self.actions.append(np.asarray(action, np.float32).copy())
        self.rewards.append(float(reward))
        self.step_nums.append(self.current_step)
        self.current_step += 1

    def get_context(self):
        if not self.observations:
            return None
        batch = [{
            "observation": torch.tensor(np.array(self.observations), dtype=torch.float32),
            "prev_action": torch.tensor(np.array(self.actions), dtype=torch.float32),
            "prev_reward": torch.tensor(np.array(self.rewards), dtype=torch.float32).unsqueeze(1),
            "step_num": torch.tensor(list(self.step_nums), dtype=torch.int32),
            "task_name": self.task_name,
        }]
        if self.body_param is not None:
            batch[0]["body_param"] = torch.tensor(self.body_param, dtype=torch.float32)
        return batch


def _trim_obs(obs: torch.Tensor) -> torch.Tensor:
    # Privileged tail (same convention as save_vintix).
    if obs.shape[-1] > 33:
        return obs[:, :-12]
    return obs


def _seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _predict_action(model, context, device):
    for k, v in context[0].items():
        if isinstance(v, torch.Tensor):
            context[0][k] = v.to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pred_actions, _ = model(context)
    pred = pred_actions[0]
    if isinstance(pred, list):
        pred = pred[0]
    if pred.dim() == 3:
        return pred[0, -1, :].float()
    if pred.dim() == 2:
        return pred[-1, :].float()
    raise ValueError(f"unexpected pred shape {tuple(pred.shape)}")


def run_worker(args) -> dict:
    import genesis as gs
    from embodiment_schema import task_body_vector
    from generated_robot_env import load_robot_package, make_generated_env
    from vintix.vintix import Vintix

    policy = args.policy
    robot_id = args.robot
    seed = args.seed
    num_envs = args.num_envs
    max_episodes = args.max_episodes
    skip_body_slot = args.skip_body_slot

    _seed_everything(seed)
    gs.init(seed=seed, performance_mode=True)

    ckpt = MORPH_CKPT if policy == "morph" else BASE_CKPT
    use_body = policy == "morph"
    body = None
    if use_body:
        bp_payload = json.loads(BODY_PARAMS.read_text())
        body = np.asarray(task_body_vector(bp_payload, robot_id), np.float32)

    model = Vintix()
    model.load_model(str(ckpt))
    model = model.to(gs.device)
    model.eval()
    if robot_id not in model.metadata:
        raise RuntimeError(f"{robot_id} not in model metadata (not a known train task)")
    if use_body:
        model.set_body_param(body)

    bundle = load_robot_package(PKG_ROOT / robot_id)
    env = make_generated_env(bundle, num_envs=num_envs, show_viewer=False)

    buffers = [
        HistoryBuffer(robot_id, body_param=body if use_body else None)
        for _ in range(num_envs)
    ]

    obs, _ = env.reset()
    obs = _trim_obs(obs)

    from genesis.utils.geom import transform_quat_by_quat as transform_quat

    env_indices = torch.arange(num_envs, device=gs.device, dtype=torch.long)
    pos_offset = (torch.rand(num_envs, 3, device=gs.device) - 0.5) * 0.2
    pos_offset[:, 2] = 0.0
    env.base_pos[env_indices] = env.base_init_pos + pos_offset
    env.robot.set_pos(env.base_pos[env_indices], zero_velocity=False, envs_idx=env_indices)
    roll = (torch.rand(num_envs, device=gs.device) - 0.5) * 10.0 * np.pi / 180.0
    pitch = (torch.rand(num_envs, device=gs.device) - 0.5) * 10.0 * np.pi / 180.0
    cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    quat_noise = torch.stack([cr * cp, cr * sp, sr * cp, -sr * sp], dim=1)
    base_init = env.base_init_quat.reshape(1, -1).expand(num_envs, -1)
    env.base_quat[env_indices] = transform_quat(base_init, quat_noise)
    env.robot.set_quat(env.base_quat[env_indices], zero_velocity=False, envs_idx=env_indices)
    dof_noise = (torch.rand(num_envs, env.num_actions, device=gs.device) - 0.5) * 0.2
    env.dof_pos[env_indices] = env.default_dof_pos + dof_noise
    env.robot.set_dofs_position(
        position=env.dof_pos[env_indices],
        dofs_idx_local=env.motors_dof_idx,
        zero_velocity=True,
        envs_idx=env_indices,
    )
    zero_actions = torch.zeros(num_envs, env.num_actions, device=gs.device)
    obs, _, _, _ = env.step(zero_actions)
    obs = _trim_obs(obs)

    for i in range(num_envs):
        buffers[i].add(obs[i].detach().cpu().numpy(), np.zeros(env.num_actions, np.float32), 0.0)

    ep_lens = [[] for _ in range(num_envs)]
    ep_rewards = [[] for _ in range(num_envs)]
    cur_len = [0 for _ in range(num_envs)]
    cur_rew = [0.0 for _ in range(num_envs)]
    done_count = [0 for _ in range(num_envs)]
    finished = [False for _ in range(num_envs)]

    with torch.no_grad():
        while not all(finished):
            actions = torch.zeros(num_envs, env.num_actions, device=gs.device)
            for i in range(num_envs):
                if finished[i]:
                    continue
                ctx = buffers[i].get_context()
                if skip_body_slot and use_body and len(buffers[i].observations) == 1:
                    actions[i] = 0.0
                elif ctx is not None:
                    actions[i] = _predict_action(model, ctx, gs.device)

            obs, rewards, dones, _ = env.step(actions)
            obs = _trim_obs(obs)

            for i in range(num_envs):
                if finished[i]:
                    continue
                rew = float(rewards[i].detach().cpu())
                buffers[i].add(
                    obs[i].detach().cpu().numpy(),
                    actions[i].detach().cpu().numpy(),
                    rew,
                )
                cur_len[i] += 1
                cur_rew[i] += rew
                timed_out = cur_len[i] >= MAX_EPISODE_STEPS
                if bool(dones[i]) or timed_out:
                    ep_lens[i].append(cur_len[i])
                    ep_rewards[i].append(cur_rew[i])
                    done_count[i] += 1
                    cur_len[i] = 0
                    cur_rew[i] = 0.0
                    reset_idx = torch.tensor([i], device=gs.device, dtype=torch.long)
                    env.reset_idx(reset_idx)
                    obs[i] = _trim_obs(env.obs_buf[i : i + 1])[0]
                    if done_count[i] >= max_episodes:
                        finished[i] = True

    all_lens = [x for xs in ep_lens for x in xs]
    all_rews = [x for xs in ep_rewards for x in xs]
    completion = (
        float(np.mean([1.0 if L >= MAX_EPISODE_STEPS else 0.0 for L in all_lens]))
        if all_lens
        else 0.0
    )
    result = {
        "policy": policy,
        "robot_id": robot_id,
        "task_name": robot_id,
        "known_task": True,
        "seed": seed,
        "num_envs": num_envs,
        "max_episodes": max_episodes,
        "skip_body_slot": bool(skip_body_slot and use_body),
        "body_conditioning": use_body,
        "ckpt": str(ckpt),
        "n_episodes": len(all_lens),
        "completion_rate": completion,
        "mean_episode_length": float(np.mean(all_lens)) if all_lens else 0.0,
        "std_episode_length": float(np.std(all_lens)) if all_lens else 0.0,
        "mean_episode_reward": float(np.mean(all_rews)) if all_rews else 0.0,
        "episode_lengths": all_lens,
    }
    out = OUT_DIR / policy / robot_id / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(
        f"ok {policy} {robot_id} seed{seed}: "
        f"comp={completion:.2f} len={result['mean_episode_length']:.1f} "
        f"n={result['n_episodes']}",
        flush=True,
    )
    return result


def run_driver(args) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not MORPH_CKPT.is_dir():
        raise SystemExit(f"missing morph ckpt: {MORPH_CKPT}")
    if "base" in args.policies and not BASE_CKPT.is_dir():
        raise SystemExit(f"missing base ckpt: {BASE_CKPT}")

    rows = []
    for robot_id in args.robots:
        if not (PKG_ROOT / robot_id).is_dir():
            raise SystemExit(f"missing robot package: {PKG_ROOT / robot_id}")
        for policy in args.policies:
            for seed in args.seeds:
                out = OUT_DIR / policy / robot_id / f"seed{seed}" / "metrics.json"
                if out.exists() and not args.force:
                    rows.append(json.loads(out.read_text()))
                    print(f"skip existing {policy} {robot_id} seed{seed}", flush=True)
                    continue
                log = LOG_DIR / f"{policy}_{robot_id}_seed{seed}.log"
                cmd = [
                    PY, "-u", str(Path(__file__).resolve()),
                    "--worker",
                    "--policy", policy,
                    "--robot", robot_id,
                    "--seed", str(seed),
                    "--num_envs", str(args.num_envs),
                    "--max_episodes", str(args.max_episodes),
                ]
                if args.no_skip_body_slot:
                    cmd.append("--no_skip_body_slot")
                print("run", " ".join(cmd), flush=True)
                env = {
                    **dict(**{k: v for k, v in __import__("os").environ.items()}),
                    "PYTHONPATH": f"{ROOT}:{SCRIPTS}:{GENESIS_LOCO}:{EXP / 'scripts'}",
                }
                with open(log, "w", encoding="utf-8") as lf:
                    rc = subprocess.run(
                        cmd,
                        cwd=str(ROOT),
                        env=env,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                if rc.returncode != 0:
                    raise SystemExit(f"worker failed rc={rc.returncode} log={log}")
                rows.append(json.loads(out.read_text()))

    agg = defaultdict(list)
    for r in rows:
        agg[(r["policy"], r["robot_id"])].append(r["completion_rate"])
    summary = {
        "rows": rows,
        "aggregate_completion": {
            f"{k[0]}:{k[1]}": {"mean": float(sum(v) / len(v)), "n": len(v), "vals": v}
            for k, v in agg.items()
        },
        "settings": {
            "robots": args.robots,
            "policies": args.policies,
            "seeds": args.seeds,
            "num_envs": args.num_envs,
            "max_episodes": args.max_episodes,
            "skip_body_slot": not args.no_skip_body_slot,
            "note": (
                "known train task + train body; skip T=1 model action for morph "
                "(body slot loss-masked in training)"
            ),
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["aggregate_completion"], indent=2), flush=True)
    print("wrote", OUT_DIR / "summary.json", flush=True)


def main():
    # Ensure imports for worker resolve
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(SCRIPTS))
    sys.path.insert(0, str(EXP / "scripts"))
    sys.path.insert(0, str(GENESIS_LOCO))

    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--policy", choices=["morph", "base"])
    p.add_argument("--robot", type=str)
    p.add_argument("--seed", type=int)
    p.add_argument("--robots", nargs="+", default=["dr_narrow_seed001"])
    p.add_argument("--policies", nargs="+", default=["morph", "base"], choices=["morph", "base"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--num_envs", type=int, default=5)
    p.add_argument("--max_episodes", type=int, default=5)
    p.add_argument("--no_skip_body_slot", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    args.skip_body_slot = not args.no_skip_body_slot

    if args.worker:
        if not args.policy or not args.robot or args.seed is None:
            raise SystemExit("--worker needs --policy --robot --seed")
        run_worker(args)
    else:
        run_driver(args)


if __name__ == "__main__":
    main()
