#!/usr/bin/env python3
"""Summarize Go1 ±1 orientation-termination sweep vs baseline cmdpm1."""
from __future__ import annotations

import json
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

EXP = Path("/workspace/vintix_go2/ppo_term_orient")
LOG_ROOT = Path("/workspace/Genesis/logs")
OUT = EXP / "results" / "go1_term_sweep_summary.json"
SUCCESS_REW = 8.0
SUCCESS_EPLEN = 900.0

# (label, exp_name, term_deg)
ROWS = [
    ("±1 既定 10°", "go1-walking-cmdpm1", 10),
    ("±1 term 25°", "go1-walking-cmdpm1-term25", 25),
    ("±1 term 45°", "go1-walking-cmdpm1-term45", 45),
]


def last_scalars(log_dir: Path) -> dict:
    if not log_dir.is_dir():
        return {"exists": False}
    ea = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    out: dict = {"exists": True, "tags": tags}
    for key, tag in [
        ("mean_reward", "Train/mean_reward"),
        ("mean_ep_len", "Train/mean_episode_length"),
    ]:
        if tag not in tags:
            out[key] = None
            continue
        pts = ea.Scalars(tag)
        out[key] = {"step": pts[-1].step, "value": float(pts[-1].value)}
        out[f"max_{key}"] = max(float(p.value) for p in pts)
    return out


def main() -> None:
    rows = []
    for label, exp, deg in ROWS:
        m = last_scalars(LOG_ROOT / exp)
        rew = (m.get("mean_reward") or {}).get("value")
        eplen = (m.get("mean_ep_len") or {}).get("value")
        ok = (
            rew is not None
            and eplen is not None
            and rew >= SUCCESS_REW
            and eplen >= SUCCESS_EPLEN
        )
        rows.append(
            {
                "label": label,
                "exp": exp,
                "term_deg": deg,
                "last_iter": (m.get("mean_reward") or {}).get("step"),
                "mean_reward": rew,
                "mean_ep_len": eplen,
                "max_mean_reward": m.get("max_mean_reward"),
                "success": ok,
                "exists": m.get("exists", False),
            }
        )
        print(
            f"{label}\texists={m.get('exists')}\trew={rew}\teplen={eplen}\tsuccess={ok}"
        )
    payload = {
        "updated": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "robot": "go1",
        "cmd": "±1",
        "success_rule": f"ep_len>={SUCCESS_EPLEN} and mean_reward>={SUCCESS_REW}",
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
