#!/usr/bin/env python3
"""Single-point Go1 mass eval with morph-vector content ablation (#30 ckpt)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
VINTIX_ROOT = EXP_DIR.parent
RB_DIR = VINTIX_ROOT / "robot_body_scale_zeroshot"
SCRIPTS = VINTIX_ROOT / "scripts"
sys.path.insert(0, str(RB_DIR))
sys.path.insert(0, str(EXP_DIR / "scripts"))
sys.path.insert(0, str(SCRIPTS))

import run_experiment as rx  # noqa: E402
from robots import ROBOTS  # noqa: E402
from ablate_body_params import ABLATIONS, build_payload  # noqa: E402

MODEL = (
    VINTIX_ROOT
    / "dr_narrow_morph_obs_concat"
    / "models"
    / "dr_narrow_morph_obs_concat_5epochs"
    / "dr_narrow_morph_obs_concat_5epochs"
    / "0004_epoch"
)
rx.RESULTS_DIR = EXP_DIR / "results"
rx.LOGS_DIR = EXP_DIR / "logs" / "eval"
ROBOTS["go1"]["vintix"] = MODEL


def point_dir(ablation: str, axis: str, scale: float, seed: int) -> Path:
    """Keep the requested axis in the path (do not collapse size@1.0 → mass).

    robot_body_scale_zeroshot's canonical_axis maps any nominal (scale=1.0) point
    to ``mass/`` so mass@1.0 and size@1.0 share one folder. This ablation grid
    needs distinct ``size/`` folders for pipeline done-checks, and must not let
    size@1.0 mass_only/size_only overwrite mass-axis baselines.
    """
    from robots import scale_tag

    return (
        rx.RESULTS_DIR
        / "go1"
        / "vintix"
        / ablation
        / axis
        / f"{scale_tag(scale)}_seed{seed}"
    )


def worker_eval(
    ablation: str, axis: str, scale: float, seed: int, num_envs: int, max_episodes: int
) -> None:
    import argparse as ap
    import genesis as gs
    import save_vintix
    from robots import physical_summary, scale_tag, scaled_cfgs
    from scaled_env import scaled_env_class

    out_dir = point_dir(ablation, axis, scale, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = str(out_dir / rx.stem("go1"))

    bp_path = out_dir / "body_params_eval.json"
    bp_path.write_text(
        json.dumps(build_payload(axis, scale, ablation), indent=2), encoding="utf-8"
    )

    rx._seed_everything(seed)
    setattr(
        save_vintix,
        ROBOTS["go1"]["env_attr"],
        scaled_env_class(getattr(save_vintix, ROBOTS["go1"]["env_attr"]), ROBOTS["go1"]["urdf"].name),
    )
    gs.init(seed=seed, performance_mode=True)
    env_cfg, obs_cfg, reward_cfg, command_cfg, _ = scaled_cfgs("go1", axis, scale)
    args = ap.Namespace(
        robot_type=ROBOTS["go1"]["robot_type"],
        vintix_path=str(MODEL),
        num_envs=num_envs,
        max_episodes=max_episodes,
        output=output,
        base_mass=None,
        trajectory_stats_path=None,
        body_params_path=str(bp_path),
    )
    save_vintix._run_parallel_evaluation(args, env_cfg, obs_cfg, reward_cfg, command_cfg)
    with open(out_dir / "point.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "robot": "go1",
                "policy": "vintix",
                "ablation": ablation,
                "axis": axis,
                "scale": scale,
                "seed": seed,
                "model": str(MODEL),
                "body_params_path": str(bp_path),
                "num_envs": num_envs,
                "max_episodes": max_episodes,
                **physical_summary("go1", axis, scale),
            },
            f,
            indent=2,
        )
    print(f"ok go1 vintix {ablation} {axis} {scale_tag(scale)} seed{seed}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ablation", required=True, choices=list(ABLATIONS))
    p.add_argument("--axis", required=True, choices=["mass", "size", "size_density"])
    p.add_argument("--scale", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num_envs", type=int, default=10)
    p.add_argument("--max_episodes", type=int, default=10)
    args = p.parse_args()
    if not MODEL.is_dir():
        raise SystemExit(f"missing model checkpoint: {MODEL}")
    worker_eval(
        args.ablation, args.axis, args.scale, args.seed, args.num_envs, args.max_episodes
    )


if __name__ == "__main__":
    main()
