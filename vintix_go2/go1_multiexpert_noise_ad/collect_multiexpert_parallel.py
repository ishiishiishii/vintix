#!/usr/bin/env python3
"""Parallel AD collect with one Go1 expert checkpoint per env (Issue #31).

Does not modify ``scripts/collect_ad_data_parallel.py``. Patches ``OnPolicyRunner``
inside that module so each env uses a different expert at inference time.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path("/workspace/vintix_go2")
sys.path.insert(0, str(ROOT / "scripts"))

import collect_ad_data_parallel as cap  # noqa: E402
from rsl_rl.runners import OnPolicyRunner as RealOnPolicyRunner  # noqa: E402


def multi_expert_actions(policies, obs):
    import torch

    outs = [pol(obs[i : i + 1]) for i, pol in enumerate(policies)]
    return torch.cat(outs, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts_json", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--target_steps_per_env", type=int, default=1_000_000)
    ap.add_argument("--decay_power", type=float, default=0.6)
    ap.add_argument("--noise_free_fraction", type=float, default=0.05)
    args = ap.parse_args()

    cfg = json.loads(Path(args.experts_json).read_text())
    ckpts = [e["ckpt"] for e in cfg["experts"]]
    n = len(ckpts)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in ckpts:
        if not Path(p).is_file():
            raise FileNotFoundError(p)

    loaded: dict = {"policies": None}

    class MultiRunner:
        def __init__(self, env, train_cfg, log_dir=None, device="cuda"):
            self.env = env
            self.device = device
            self.train_cfg = train_cfg
            self.log_dir = log_dir

        def load(self, path):
            import copy

            if loaded["policies"] is not None:
                return
            loaded["policies"] = []
            for ckpt in ckpts:
                r = RealOnPolicyRunner(
                    self.env, copy.deepcopy(self.train_cfg), str(Path(ckpt).parent), device=self.device
                )
                r.load(ckpt)
                loaded["policies"].append(r.get_inference_policy(device=self.device))
                print(f"✓ Loaded expert {len(loaded['policies'])}/{n}: {ckpt}", flush=True)
            if len(loaded["policies"]) != n:
                raise RuntimeError("expert load count mismatch")

        def get_inference_policy(self, device=None):
            policies = loaded["policies"]

            def _policy(obs):
                return multi_expert_actions(policies, obs)

            return _policy

    cap.OnPolicyRunner = MultiRunner  # type: ignore[attr-defined]

    sys.argv = [
        "collect_ad_data_parallel.py",
        "--model_path",
        ckpts[0],
        "-r",
        "go1",
        "--num_envs",
        str(n),
        "--target_steps_per_env",
        str(args.target_steps_per_env),
        "--output_dir",
        str(out_dir),
        "--decay_power",
        str(args.decay_power),
        "--noise_free_fraction",
        str(args.noise_free_fraction),
    ]
    print("=" * 80, flush=True)
    print("Multi-expert parallel AD (#31)", flush=True)
    print(f"experts={n} steps/env={args.target_steps_per_env} out={out_dir}", flush=True)
    print("=" * 80, flush=True)
    t0 = time.time()
    cap.main()
    for i, ckpt in enumerate(ckpts):
        jp = out_dir / f"trajectories_env_{i:04d}.json"
        if jp.exists():
            meta = json.loads(jp.read_text())
            meta["expert_ckpt"] = ckpt
            meta["expert_seed"] = cfg["experts"][i]["seed"]
            jp.write_text(json.dumps(meta, indent=2) + "\n")
    if (out_dir / "trajectories_env_0000.json").exists():
        (out_dir / "go1_multiexpert_300.json").write_text(
            (out_dir / "trajectories_env_0000.json").read_text()
        )
    print(f"wall_sec={time.time() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
