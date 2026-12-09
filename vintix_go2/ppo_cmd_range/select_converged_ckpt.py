#!/usr/bin/env python3
"""Pick a converged checkpoint from TensorBoard Train/mean_reward.

Rule (common in locomotion RL reports: use late-training / best-of-late policy):
- Consider checkpoints with iter >= floor(0.7 * max_iter_seen)
- Among those, pick the one with highest scalar Train/mean_reward near that iter
- Tie-break: larger iter (later)
Writes JSON next to the log dir and prints the chosen path.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def list_ckpts(log_dir: Path) -> list[tuple[int, Path]]:
    out = []
    for p in log_dir.glob("model_*.pt"):
        m = re.fullmatch(r"model_(\d+)\.pt", p.name)
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


def reward_series(log_dir: Path) -> list[tuple[int, float]]:
    ev = sorted(log_dir.glob("events.out.tfevents.*"))
    if not ev:
        return []
    ea = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    tag = "Train/mean_reward" if "Train/mean_reward" in tags else (
        "Episode/rew_tracking_lin_vel" if "Episode/rew_tracking_lin_vel" in tags else None
    )
    if tag is None:
        # fall back to any reward-like tag
        for t in tags:
            if "reward" in t.lower() or "rew" in t.lower():
                tag = t
                break
    if tag is None:
        return []
    return [(int(s.step), float(s.value)) for s in ea.Scalars(tag)]


def nearest_reward(series: list[tuple[int, float]], it: int) -> float | None:
    if not series:
        return None
    return min(series, key=lambda x: (abs(x[0] - it), -x[0]))[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_dir", type=Path, required=True)
    ap.add_argument("--late_frac", type=float, default=0.7)
    ap.add_argument("--out_json", type=Path, default=None)
    args = ap.parse_args()
    log_dir = args.log_dir.resolve()
    ckpts = list_ckpts(log_dir)
    if not ckpts:
        raise SystemExit(f"no model_*.pt in {log_dir}")
    max_it = ckpts[-1][0]
    lo = int(max_it * args.late_frac)
    late = [(i, p) for i, p in ckpts if i >= lo]
    if not late:
        late = ckpts[-1:]
    series = reward_series(log_dir)
    scored = []
    for i, p in late:
        r = nearest_reward(series, i)
        scored.append((r if r is not None else float("-inf"), i, p))
    scored.sort(key=lambda t: (t[0], t[1]))
    best_r, best_i, best_p = scored[-1]
    payload = {
        "log_dir": str(log_dir),
        "chosen": str(best_p),
        "iter": best_i,
        "mean_reward": None if best_r == float("-inf") else best_r,
        "max_iter": max_it,
        "late_frac": args.late_frac,
        "late_from_iter": lo,
        "rule": "max Train/mean_reward among ckpts with iter>=late_frac*max_iter; tie=later",
        "n_tb_points": len(series),
    }
    out = args.out_json or (log_dir / "converged_ckpt.json")
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    print(best_p)


if __name__ == "__main__":
    main()
