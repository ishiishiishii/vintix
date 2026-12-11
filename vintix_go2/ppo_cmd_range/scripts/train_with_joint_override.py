#!/usr/bin/env python3
"""Run Genesis locomotion/train.py with default_joint_angles overridden from JSON.

Keeps the override in the experiment directory (does not edit common train.py).
Extra flags (consumed here, not forwarded):
  --joints_json PATH
  --override_base_height (use base_height_target from the JSON if present)
  --override_base_init_z (use base_init_pos_z from the JSON if present)
Remaining argv is passed through to train.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _parse_ours(argv: list[str]):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--joints_json", required=True)
    p.add_argument("--override_base_height", action="store_true")
    p.add_argument("--override_base_init_z", action="store_true")
    ours, rest = p.parse_known_args(argv)
    return ours, rest


def main() -> None:
    ours, rest = _parse_ours(sys.argv[1:])
    payload = json.loads(Path(ours.joints_json).read_text())
    joints = payload["default_joint_angles"]

    loco = Path("/workspace/Genesis/examples/locomotion")
    sys.path.insert(0, str(loco))
    import train as train_mod  # noqa: WPS433

    robot_fns = {
        "go1": "get_go1_cfgs",
        "go2": "get_go2_cfgs",
        "minicheetah": "get_minicheetah_cfgs",
        "b1": "get_b1_cfgs",
        "unitreea1": "get_unitreea1_cfgs",
        "aliengo": "get_aliengo_cfgs",
        "anymalb": "get_anymalb_cfgs",
        "anymalc": "get_anymalc_cfgs",
    }

    # Discover robot from remaining argv (-r / --robot_type)
    robot = "go1"
    for i, tok in enumerate(rest):
        if tok in ("-r", "--robot_type") and i + 1 < len(rest):
            robot = rest[i + 1]
            break

    fn_name = robot_fns.get(robot)
    if fn_name is None or not hasattr(train_mod, fn_name):
        raise SystemExit(f"unsupported robot for joint override: {robot}")

    orig = getattr(train_mod, fn_name)

    def wrapped():
        env_cfg, obs_cfg, reward_cfg, command_cfg = orig()
        env_cfg = dict(env_cfg)
        env_cfg["default_joint_angles"] = dict(env_cfg.get("default_joint_angles", {}))
        env_cfg["default_joint_angles"].update(joints)
        print(f"[pose] default_joint_angles overridden from {ours.joints_json}")
        if ours.override_base_init_z and "base_init_pos_z" in payload:
            env_cfg["base_init_pos"] = list(env_cfg["base_init_pos"])
            env_cfg["base_init_pos"][2] = float(payload["base_init_pos_z"])
            print(f"[pose] base_init_pos z → {env_cfg['base_init_pos'][2]}")
        reward_cfg = dict(reward_cfg)
        if ours.override_base_height and "base_height_target" in payload:
            reward_cfg["base_height_target"] = float(payload["base_height_target"])
            print(f"[pose] base_height_target → {reward_cfg['base_height_target']}")
        return env_cfg, obs_cfg, reward_cfg, command_cfg

    setattr(train_mod, fn_name, wrapped)
    sys.argv = [str(loco / "train.py")] + rest
    train_mod.main()


if __name__ == "__main__":
    main()
