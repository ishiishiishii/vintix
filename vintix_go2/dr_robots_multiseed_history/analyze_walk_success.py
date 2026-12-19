#!/usr/bin/env python3
"""Summarize which DR narrow PPO runs reached walking reward.

Success uses the same cutoff as #21: last logged Mean total reward >= 15.
Seed 1 comes from dr_narrow_success_meta.json. Seeds 2+ come from collect logs.
Does not start training or touch a running collect job.
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
VINTIX_ROOT = EXP_DIR.parent
LOG_DIR = EXP_DIR / "logs" / "narrow"
GEN_DIR = VINTIX_ROOT / "dr_robots_ppo_history" / "dr_narrow_genloco" / "generated"
META_PATH = VINTIX_ROOT / "dr_narrow_vintix_bodyscale" / "configs" / "dr_narrow_success_meta.json"
OUT_JSON = EXP_DIR / "walk_success_by_seed.json"
REWARD_MIN = 15.0
REWARD_RE = re.compile(r"Mean total reward:\s*([-\d.]+)")
LENGTH_RE = re.compile(r"Mean episode length:\s*([-\d.]+)")
ITER_RE = re.compile(r"Learning iteration (\d+)/301")


def run_complete(robot: str, seed: int) -> bool:
    pkg = GEN_DIR / robot
    hist = pkg / f"ppo_history_seed{seed}" / f"{robot}.json"
    ckpt = pkg / f"model_seed{seed}" / "model_300.pt"
    return hist.exists() and ckpt.exists()


def last_metrics(path: Path):
    if not path.exists():
        return None
    text = path.read_text(errors="replace")
    rewards = REWARD_RE.findall(text)
    lengths = LENGTH_RE.findall(text)
    iters = ITER_RE.findall(text)
    if not rewards or not iters or int(iters[-1]) < 300:
        return None
    return {
        "reward_last": float(rewards[-1]),
        "ep_len_last": float(lengths[-1]) if lengths else None,
    }


def robot_id(i: int) -> str:
    return f"dr_narrow_seed{i:03d}"


def main() -> None:
    meta = json.loads(META_PATH.read_text())
    seed1_ok = {row["robot_id"]: float(row["reward_last"]) for row in meta["robots"]}

    by_seed = {}
    seed1_rows = []
    for i in range(1, 101):
        rid = robot_id(i)
        ok = rid in seed1_ok
        seed1_rows.append(
            {
                "robot_id": rid,
                "success": ok,
                "reward_last": seed1_ok.get(rid),
            }
        )
    by_seed["1"] = seed1_rows

    max_done = {2: 100, 3: 100, 4: 100, 5: 0}
    for seed in (2, 3, 4, 5):
        rows = []
        last_i = 0
        for i in range(1, 101):
            rid = robot_id(i)
            metrics = last_metrics(LOG_DIR / f"{rid}_seed{seed}.log")
            if metrics is None or not run_complete(rid, seed):
                if seed == 5:
                    break
                raise SystemExit(f"incomplete or missing log for {rid} seed {seed}")
            last_i = i
            rows.append(
                {
                    "robot_id": rid,
                    "success": metrics["reward_last"] >= REWARD_MIN,
                    "reward_last": metrics["reward_last"],
                    "ep_len_last": metrics["ep_len_last"],
                }
            )
        max_done[seed] = last_i
        by_seed[str(seed)] = rows

    def summarize(rows):
        n = len(rows)
        succ = [r for r in rows if r["success"]]
        fail = [r["robot_id"] for r in rows if not r["success"]]
        succ_rewards = [r["reward_last"] for r in succ if r["reward_last"] is not None]
        return {
            "n": n,
            "n_success": len(succ),
            "success_rate": (len(succ) / n) if n else None,
            "median_success_reward": statistics.median(succ_rewards) if succ_rewards else None,
            "fail_ids": fail,
        }

    per_seed = {k: summarize(v) for k, v in by_seed.items()}

    n_compare = min(84, max_done[5])
    compare_ids = [robot_id(i) for i in range(1, n_compare + 1)]
    seed_maps = {
        seed: {row["robot_id"]: row["success"] for row in by_seed[str(seed)]}
        for seed in (1, 2, 3, 4, 5)
    }
    always_ok, mixed, never = [], [], []
    for rid in compare_ids:
        flags = [seed_maps[s][rid] for s in (1, 2, 3, 4, 5)]
        if all(flags):
            always_ok.append(rid)
        elif not any(flags):
            never.append(rid)
        else:
            mixed.append(rid)

    out = {
        "reward_min": REWARD_MIN,
        "note": "success = last Mean total reward >= 15, same cutoff as #21 seed1 filter",
        "seed5_done": max_done[5],
        "per_seed": per_seed,
        "bodies_001_to_%03d" % n_compare: {
            "n": n_compare,
            "always_success_seeds_1_to_5": always_ok,
            "mixed_seeds_1_to_5": mixed,
            "never_success_seeds_1_to_5": never,
            "n_always": len(always_ok),
            "n_mixed": len(mixed),
            "n_never": len(never),
            "n_any": n_compare - len(never),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "fail_ids"} for k, v in per_seed.items()}, indent=2))
    print(
        "001-%03d always/mixed/never/any:" % n_compare,
        len(always_ok),
        len(mixed),
        len(never),
        n_compare - len(never),
    )
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
