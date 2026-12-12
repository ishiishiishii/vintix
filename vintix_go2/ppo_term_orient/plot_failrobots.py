#!/usr/bin/env python3
"""Bar chart: fail-robot ±1 baseline vs θ=25° (reward / ep_len)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP = Path("/workspace/vintix_go2/ppo_term_orient")
SUMMARY = EXP / "results" / "failrobots_term25_summary.json"
OUT = EXP / "figures" / "failrobots_cmdpm1_term25_reward_eplen_bars.png"


def main() -> None:
    data = json.loads(SUMMARY.read_text())
    # Prefer completed rows; if term25 incomplete, still plot with available values
    rows = [r for r in data["rows"] if r.get("mean_reward") is not None]
    if not rows:
        raise SystemExit("no rows with metrics")

    labels = []
    for r in rows:
        short = "MC" if r["robot"] == "minicheetah" else "B1"
        labels.append(f"{short}\n{int(r['term_deg'])}°")
    rews = [r["mean_reward"] for r in rows]
    eplens = [r["mean_ep_len"] for r in rows]
    colors = ["#2ca02c" if r.get("success") else "#d62728" for r in rows]

    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 16,
            "xtick.labelsize": 12,
            "ytick.labelsize": 14,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.22, top=0.92, wspace=0.32)
    x = np.arange(len(labels))
    axes[0].bar(x, rews, color=colors, width=0.65)
    axes[0].axhline(8.0, color="0.35", ls="--", lw=1.2)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Mean reward")
    axes[0].set_xlabel("Robot / termination [deg]")

    axes[1].bar(x, eplens, color=colors, width=0.65)
    axes[1].axhline(900.0, color="0.35", ls="--", lw=1.2)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Mean episode length")
    axes[1].set_xlabel("Robot / termination [deg]")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
