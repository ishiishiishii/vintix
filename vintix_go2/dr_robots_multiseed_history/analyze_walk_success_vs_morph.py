#!/usr/bin/env python3
"""Relate DR narrow PPO walk success to morphology.

Uses seeds 1-4 for all 100 bodies (complete). Optionally also seeds 1-5
on the bodies already finished for seed 5. Does not touch a running collect job.
Success cutoff is last Mean total reward >= 15, same as #21 / analyze_walk_success.py.
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
VINTIX_ROOT = EXP_DIR.parent
WALK_JSON = EXP_DIR / "walk_success_by_seed.json"
MORPH_CSV = VINTIX_ROOT / "dr_robots_ppo_history" / "outputs" / "dr_narrow_expert_rewards.csv"
GEN_DIR = VINTIX_ROOT / "dr_robots_ppo_history" / "dr_narrow_genloco" / "generated"
OUT_JSON = EXP_DIR / "walk_success_vs_morph.json"
LEG_BINS = [(0.20, 0.30), (0.30, 0.40), (0.40, 0.50), (0.50, 0.60), (0.60, 0.80)]
MASS_BINS = [(10.0, 12.0), (12.0, 14.0), (14.0, 16.0), (16.0, 18.0), (18.0, 21.0)]


def load_body(robot_id: str) -> dict:
    pkg = GEN_DIR / robot_id
    for sub in ("ppo_history", "ppo_history_seed2", "ppo_history_seed5"):
        path = pkg / sub / "body.json"
        if path.exists():
            return json.loads(path.read_text())
    raise FileNotFoundError(robot_id)


def group_of(flags: list[bool]) -> str:
    if all(flags):
        return "always"
    if not any(flags):
        return "never"
    return "mixed"


def summarize_group(rows: list[dict], key: str) -> dict:
    vals = [r[key] for r in rows]
    return {
        "n": len(rows),
        "min": min(vals) if vals else None,
        "median": statistics.median(vals) if vals else None,
        "max": max(vals) if vals else None,
    }


def bin_table(bodies: list[dict], value_key: str, bins: list[tuple[float, float]], n_seeds: int) -> list[dict]:
    out = []
    for lo, hi in bins:
        subset = [b for b in bodies if lo <= b[value_key] < hi]
        n = len(subset)
        n_always = sum(1 for b in subset if b["group"] == "always")
        n_mixed = sum(1 for b in subset if b["group"] == "mixed")
        n_never = sum(1 for b in subset if b["group"] == "never")
        seed_fracs = [b["n_success"] / n_seeds for b in subset]
        last_rewards = [b["median_last_reward"] for b in subset]
        out.append(
            {
                "lo": lo,
                "hi": hi,
                "n": n,
                "n_always": n_always,
                "n_mixed": n_mixed,
                "n_never": n_never,
                "mean_seed_success": statistics.mean(seed_fracs) if seed_fracs else None,
                "median_last_reward": statistics.median(last_rewards) if last_rewards else None,
            }
        )
    return out


def classify(morph_rows: list[dict], success_maps: dict[int, dict[str, bool]], seeds: tuple[int, ...], body_ids: list[str]) -> list[dict]:
    morph = {r["robot_id"]: r for r in morph_rows}
    classified = []
    for rid in body_ids:
        flags = [success_maps[s][rid] for s in seeds]
        rec = morph[rid]
        body = load_body(rid)
        last_rewards = rec["last_rewards"]
        classified.append(
            {
                "robot_id": rid,
                "group": group_of(flags),
                "n_success": sum(flags),
                "flags": flags,
                "leg_length_m": rec["leg_length_m"],
                "total_mass_kg": rec["total_mass_kg"],
                "alpha": rec["alpha"],
                "kp": body["control_applied"]["kp"],
                "pd_gain_scale": body["generation_params"]["dynamics"]["pd_gain_scale"],
                "motor_strength_scale": body["generation_params"]["dynamics"]["motor_strength_scale"],
                "ground_friction": body["generation_params"]["dynamics"]["ground_friction"],
                "median_last_reward": statistics.median(last_rewards[s] for s in seeds),
            }
        )
    return classified


def main() -> None:
    walk = json.loads(WALK_JSON.read_text())
    morph_rows = []
    with MORPH_CSV.open() as f:
        for row in csv.DictReader(f):
            morph_rows.append(
                {
                    "robot_id": row["robot_id"],
                    "leg_length_m": float(row["leg_length_m"]),
                    "total_mass_kg": float(row["total_mass_kg"]),
                    "alpha": float(row["alpha"]),
                    "last_rewards": {},
                }
            )
    morph_by_id = {r["robot_id"]: r for r in morph_rows}

    success_maps: dict[int, dict[str, bool]] = {}
    for seed in (1, 2, 3, 4, 5):
        fail = set(walk["per_seed"][str(seed)]["fail_ids"])
        # Reconstruct success from fail_ids plus known completed set.
        if seed == 1:
            ids = [r["robot_id"] for r in morph_rows]
        elif seed == 5:
            n = int(walk["seed5_done"])
            ids = [f"dr_narrow_seed{i:03d}" for i in range(1, n + 1)]
        else:
            ids = [r["robot_id"] for r in morph_rows]
        success_maps[seed] = {rid: rid not in fail for rid in ids}

    # Last reward per seed from collect logs / seed1 csv, via walk JSON fail+success lists is incomplete.
    # Use morph csv seed1 reward and collect logs for later seeds.
    import re

    reward_re = re.compile(r"Mean total reward:\s*([-\d.]+)")
    log_dir = EXP_DIR / "logs" / "narrow"
    with MORPH_CSV.open() as f:
        for row in csv.DictReader(f):
            morph_by_id[row["robot_id"]]["last_rewards"][1] = float(row["reward_last"])
    for seed in (2, 3, 4, 5):
        n = 100 if seed != 5 else int(walk["seed5_done"])
        for i in range(1, n + 1):
            rid = f"dr_narrow_seed{i:03d}"
            text = (log_dir / f"{rid}_seed{seed}.log").read_text(errors="replace")
            rewards = reward_re.findall(text)
            morph_by_id[rid]["last_rewards"][seed] = float(rewards[-1])

    ids_100 = [r["robot_id"] for r in morph_rows]
    seeds14 = classify(morph_rows, success_maps, (1, 2, 3, 4), ids_100)

    n5 = int(walk["seed5_done"])
    ids_s5 = [f"dr_narrow_seed{i:03d}" for i in range(1, n5 + 1)]
    seeds15 = classify(morph_rows, success_maps, (1, 2, 3, 4, 5), ids_s5)

    def pack(classified: list[dict], n_seeds: int) -> dict:
        by = defaultdict(list)
        for row in classified:
            by[row["group"]].append(row)
        groups = {}
        for name in ("always", "mixed", "never"):
            groups[name] = {
                "n": len(by[name]),
                "leg_length_m": summarize_group(by[name], "leg_length_m"),
                "total_mass_kg": summarize_group(by[name], "total_mass_kg"),
                "alpha": summarize_group(by[name], "alpha"),
                "kp": summarize_group(by[name], "kp"),
                "ids": [r["robot_id"] for r in by[name]],
            }
        overlap = [r for r in classified if 0.40 <= r["leg_length_m"] < 0.62]
        return {
            "n_bodies": len(classified),
            "n_seeds": n_seeds,
            "groups": groups,
            "leg_bins": bin_table(classified, "leg_length_m", LEG_BINS, n_seeds),
            "mass_bins": bin_table(classified, "total_mass_kg", MASS_BINS, n_seeds),
            "overlap_leg_0p40_0p62": {
                "n": len(overlap),
                "n_always": sum(1 for r in overlap if r["group"] == "always"),
                "n_mixed": sum(1 for r in overlap if r["group"] == "mixed"),
                "n_never": sum(1 for r in overlap if r["group"] == "never"),
                "kp_median": {
                    g: statistics.median([r["kp"] for r in overlap if r["group"] == g])
                    if any(r["group"] == g for r in overlap)
                    else None
                    for g in ("always", "mixed", "never")
                },
            },
            "bodies": classified,
        }

    out = {
        "reward_min": 15.0,
        "note": "kp is scaled with mass and leg length in generation, so higher kp in never-success is not independent of leg length",
        "seeds_1_to_4_bodies_001_to_100": pack(seeds14, 4),
        f"seeds_1_to_5_bodies_001_to_{n5:03d}": pack(seeds15, 5),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")

    s14 = out["seeds_1_to_4_bodies_001_to_100"]
    print("seeds1-4 / 100 bodies")
    for name in ("always", "mixed", "never"):
        g = s14["groups"][name]
        leg = g["leg_length_m"]
        print(
            f"  {name}: n={g['n']} leg {leg['min']:.3f}/{leg['median']:.3f}/{leg['max']:.3f} "
            f"mass_med={g['total_mass_kg']['median']:.2f}"
        )
    print("leg bins:")
    for row in s14["leg_bins"]:
        print(
            f"  {row['lo']:.2f}-{row['hi']:.2f} n={row['n']} "
            f"always/mixed/never={row['n_always']}/{row['n_mixed']}/{row['n_never']} "
            f"mean_seed_success={row['mean_seed_success']:.2f} "
            f"median_last_reward={row['median_last_reward']:.2f}"
        )
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
