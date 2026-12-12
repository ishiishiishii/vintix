#!/usr/bin/env python3
"""Summarize θ=25° rescue runs for ±1 fail robots (MC / B1) vs baseline."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

EXP = Path("/workspace/vintix_go2/ppo_term_orient")
LOG_ROOT = Path("/workspace/Genesis/logs")
OUT = EXP / "results" / "failrobots_term25_summary.json"
SUCCESS_REW = 8.0
SUCCESS_EPLEN = 900.0

# (robot, label, exp_name, term_deg)
ROWS = [
    ("minicheetah", "MC ±1 既定 10°", "minicheetah-walking-cmdpm1", 10),
    ("minicheetah", "MC ±1 term 25°", "minicheetah-walking-cmdpm1-term25", 25),
    ("b1", "B1 ±1 既定 20°", "b1-walking-cmdpm1", 20),
    ("b1", "B1 ±1 term 25°", "b1-walking-cmdpm1-term25", 25),
]


def last_scalars(log_dir: Path) -> dict:
    if not log_dir.is_dir():
        return {"exists": False}
    ea = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    out: dict = {"exists": True}
    for key, tag in [
        ("mean_reward", "Train/mean_reward"),
        ("mean_ep_len", "Train/mean_episode_length"),
        ("tracking_lin", "Episode/rew_tracking_lin_vel"),
    ]:
        if tag not in tags:
            out[key] = None
            continue
        pts = ea.Scalars(tag)
        out[key] = {"step": pts[-1].step, "value": float(pts[-1].value)}
    return out


def main() -> None:
    rows = []
    for robot, label, exp, deg in ROWS:
        m = last_scalars(LOG_ROOT / exp)
        rew = (m.get("mean_reward") or {}).get("value")
        eplen = (m.get("mean_ep_len") or {}).get("value")
        tracking = (m.get("tracking_lin") or {}).get("value")
        step = (m.get("mean_reward") or {}).get("step")
        done = step is not None and step >= 999
        ok = (
            rew is not None
            and eplen is not None
            and rew >= SUCCESS_REW
            and eplen >= SUCCESS_EPLEN
        )
        rows.append(
            {
                "robot": robot,
                "label": label,
                "exp": exp,
                "term_deg": deg,
                "last_iter": step,
                "mean_reward": rew,
                "mean_ep_len": eplen,
                "tracking_lin": tracking,
                "complete": done,
                "success": ok,
                "exists": m.get("exists", False),
            }
        )
        print(
            f"{label}\texists={m.get('exists')}\titer={step}\trew={rew}\t"
            f"eplen={eplen}\tsuccess={ok}\tcomplete={done}"
        )
    payload = {
        "updated": datetime.now().isoformat(timespec="seconds"),
        "cmd": "±1",
        "success_rule": f"ep_len>={SUCCESS_EPLEN} and mean_reward>={SUCCESS_REW}",
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
