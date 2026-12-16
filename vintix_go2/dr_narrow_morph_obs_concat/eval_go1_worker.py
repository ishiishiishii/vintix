#!/usr/bin/env python3
"""Single-point Go1 3-axis eval for obs-concat morph Vintix (#30).

Reuses ``robot_body_scale_zeroshot`` scaled env + ``save_vintix``, but passes a
per-scale ``body_params.json`` so the obs-concat body vector matches the evaluated body.
"""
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
from scaled_go1_body_params import build_payload  # noqa: E402

DEFAULT_MODEL = (
    EXP_DIR
    / "models"
    / "dr_narrow_morph_obs_concat_5epochs"
    / "dr_narrow_morph_obs_concat_5epochs"
    / "0004_epoch"
)
MODEL = DEFAULT_MODEL
rx.RESULTS_DIR = EXP_DIR / "results"
rx.LOGS_DIR = EXP_DIR / "logs" / "eval"
ROBOTS["go1"]["vintix"] = MODEL


def worker_eval_obs_concat(
    axis: str,
    scale: float,
    seed: int,
    num_envs: int,
    max_episodes: int,
    model: Path | None = None,
) -> None:
    import argparse as ap
    import genesis as gs
    import save_vintix
    from robots import canonical_axis, physical_summary, scale_tag, scaled_cfgs
    from scaled_env import scaled_env_class

    ckpt = Path(model) if model is not None else MODEL
    ROBOTS["go1"]["vintix"] = ckpt
    out_dir = rx.point_dir("go1", "vintix", axis, scale, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = str(out_dir / rx.stem("go1"))

    bp_path = out_dir / "body_params_eval.json"
    bp_path.write_text(json.dumps(build_payload(axis, scale), indent=2), encoding="utf-8")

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
        vintix_path=str(ckpt),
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
                "axis": canonical_axis(axis, scale),
                "scale": scale,
                "seed": seed,
                "model": str(ckpt),
                "body_params_path": str(bp_path),
                "num_envs": num_envs,
                "max_episodes": max_episodes,
                **physical_summary("go1", axis, scale),
            },
            f,
            indent=2,
        )
    print(f"ok go1 vintix {canonical_axis(axis, scale)} {scale_tag(scale)} seed{seed}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--axis", required=True, choices=["mass", "size", "size_density"])
    p.add_argument("--scale", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num_envs", type=int, default=10)
    p.add_argument("--max_episodes", type=int, default=10)
    p.add_argument("--model", type=str, default="", help="override ckpt dir (epoch folder)")
    p.add_argument("--results_dir", type=str, default="")
    p.add_argument("--logs_dir", type=str, default="")
    args = p.parse_args()
    global MODEL
    if args.model:
        MODEL = Path(args.model)
        ROBOTS["go1"]["vintix"] = MODEL
    if args.results_dir:
        rx.RESULTS_DIR = Path(args.results_dir)
    if args.logs_dir:
        rx.LOGS_DIR = Path(args.logs_dir)
    if not MODEL.is_dir():
        raise SystemExit(f"missing model checkpoint: {MODEL}")
    worker_eval_obs_concat(
        args.axis, args.scale, args.seed, args.num_envs, args.max_episodes, model=MODEL
    )


if __name__ == "__main__":
    main()
