#!/usr/bin/env python3
"""Summarize ±1 default-term vs term25 for all 8 #34 robots.

Default (θ=10°/B1=20°) metrics come from #34 `final_pipeline_summary.json`
(converged ckpt), because some `*-walking-cmdpm1` TB dirs were later extended
and the last scalar is no longer the 1000-iter result.

term25 metrics are read from TB near step 999 (fallback: last scalar).
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

EXP = Path("/workspace/vintix_go2/ppo_term_orient")
LOG_ROOT = Path("/workspace/Genesis/logs")
PIPE = Path("/workspace/vintix_go2/ppo_cmd_range/results/final_pipeline_summary.json")
OUT = EXP / "results" / "all8_term25_summary.json"
SUCCESS_REW = 8.0
SUCCESS_EPLEN = 900.0

# (robot, default_term_deg)
ROBOTS = [
    ("go2", 10),
    ("go1", 10),
    ("a1", 10),
    ("aliengo", 10),
    ("b1", 20),
    ("minicheetah", 10),
    ("anymalb", 10),
    ("anymalc", 10),
]


def tb_near(exp: str, target_step: int = 999) -> dict:
    d = LOG_ROOT / exp
    if not d.is_dir():
        return {"exists": False}
    ea = EventAccumulator(str(d), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    out: dict = {"exists": True, "exp": exp}
    for key, tag in [
        ("mean_reward", "Train/mean_reward"),
        ("mean_ep_len", "Train/mean_episode_length"),
    ]:
        if tag not in tags:
            out[key] = None
            continue
        pts = ea.Scalars(tag)
        near = [p for p in pts if abs(p.step - target_step) <= 20]
        pick = min(near, key=lambda p: abs(p.step - target_step)) if near else pts[-1]
        out[key] = float(pick.value)
        out["step"] = int(pick.step)
    return out


def main() -> None:
    pipe = {r["robot"]: r for r in json.loads(PIPE.read_text())["robots"]}
    rows = []
    for robot, def_deg in ROBOTS:
        p = pipe.get(robot, {})
        base = {
            "exists": bool(p),
            "exp": f"{robot}-walking-cmdpm1",
            "step": p.get("converged_iter"),
            "mean_reward": p.get("mean_reward"),
            "mean_ep_len": p.get("ep_len_at_ckpt"),
            "source": "final_pipeline_summary",
        }
        term = tb_near(f"{robot}-walking-cmdpm1-term25")
        term["source"] = "tb_near_999"
        for label, m, deg in [
            ("default", base, def_deg),
            ("term25", term, 25),
        ]:
            rew = m.get("mean_reward")
            eplen = m.get("mean_ep_len")
            ok = (
                rew is not None
                and eplen is not None
                and rew >= SUCCESS_REW
                and eplen >= SUCCESS_EPLEN
            )
            rows.append(
                {
                    "robot": robot,
                    "condition": label,
                    "term_deg": deg,
                    "exists": m.get("exists", False),
                    "step": m.get("step"),
                    "mean_reward": rew,
                    "mean_ep_len": eplen,
                    "success": ok,
                    "source": m.get("source"),
                    "exp": m.get("exp"),
                }
            )
            print(
                f"{robot}\t{label}\tterm={deg}\trew={rew}\teplen={eplen}\tok={ok}\texists={m.get('exists')}"
            )
    payload = {
        "updated": datetime.now().isoformat(timespec="seconds"),
        "success_rule": f"ep_len>={SUCCESS_EPLEN} and mean_reward>={SUCCESS_REW}",
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
