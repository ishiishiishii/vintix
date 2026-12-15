#!/usr/bin/env python3
"""Grouped bars: ±1 default-term vs term25 for all 8 robots (reward / ep_len)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP = Path("/workspace/vintix_go2/ppo_term_orient")
SUMMARY = EXP / "results" / "all8_term25_summary.json"
OUT = EXP / "figures" / "all8_cmdpm1_term25_reward_eplen_bars.png"

SHORT = {
    "go2": "Go2",
    "go1": "Go1",
    "a1": "A1",
    "aliengo": "Aliengo",
    "b1": "B1",
    "minicheetah": "MC",
    "anymalb": "ANYmal-B",
    "anymalc": "ANYmal-C",
}
ORDER = ["go2", "go1", "a1", "aliengo", "b1", "minicheetah", "anymalb", "anymalc"]


def main() -> None:
    data = json.loads(SUMMARY.read_text())
    by = {}
    for r in data["rows"]:
        by[(r["robot"], r["condition"])] = r

    robots = [r for r in ORDER if (r, "default") in by]
    labels = [SHORT[r] for r in robots]
    x = np.arange(len(robots))
    w = 0.38

    def series(cond: str, key: str):
        out = []
        for r in robots:
            row = by.get((r, cond), {})
            v = row.get(key)
            out.append(float(v) if v is not None else np.nan)
        return np.array(out)

    rew_d, rew_t = series("default", "mean_reward"), series("term25", "mean_reward")
    el_d, el_t = series("default", "mean_ep_len"), series("term25", "mean_ep_len")

    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 16,
            "xtick.labelsize": 11,
            "ytick.labelsize": 14,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.90, wspace=0.28)

    c0, c1 = "#4c78a8", "#f58518"
    axes[0].bar(x - w / 2, rew_d, width=w, color=c0, label="default term")
    axes[0].bar(x + w / 2, rew_t, width=w, color=c1, label="term 25°")
    axes[0].axhline(8.0, color="0.35", ls="--", lw=1.2)
    axes[0].set_xticks(x, labels, rotation=20, ha="right")
    axes[0].set_ylabel("Mean reward")
    axes[0].set_xlabel("Robot")

    axes[1].bar(x - w / 2, el_d, width=w, color=c0, label="default term")
    axes[1].bar(x + w / 2, el_t, width=w, color=c1, label="term 25°")
    axes[1].axhline(900.0, color="0.35", ls="--", lw=1.2)
    axes[1].set_xticks(x, labels, rotation=20, ha="right")
    axes[1].set_ylabel("Mean episode length")
    axes[1].set_xlabel("Robot")

    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labs,
        loc="lower center",
        ncol=2,
        fontsize=12,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
