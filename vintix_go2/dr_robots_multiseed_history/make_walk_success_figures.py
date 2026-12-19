#!/usr/bin/env python3
"""Plot DR narrow PPO walk-success rate and successful-run reward by seed."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
DATA = json.loads((EXP_DIR / "walk_success_by_seed.json").read_text())
FIG_DIR = EXP_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
OUT = FIG_DIR / "dr_narrow_ppo_walk_success_rate_and_median_reward_by_seed.png"


def main() -> None:
    seeds = [1, 2, 3, 4, 5]
    rates = []
    rewards = []
    ns = []
    for seed in seeds:
        row = DATA["per_seed"][str(seed)]
        rates.append(100.0 * row["success_rate"])
        rewards.append(row["median_success_reward"])
        ns.append(row["n"])

    fig, axes = plt.subplots(2, 1, figsize=(8.2, 7.4), sharex=True)
    x = np.arange(len(seeds))
    color = "#1f77b4"

    ax = axes[0]
    ax.bar(x, rates, color=color, width=0.62)
    ax.set_ylabel("Walk success rate [%]", fontsize=17)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 65, 75, 100])
    ax.tick_params(axis="both", labelsize=14)
    ax.axhline(65.0, color="#444444", linestyle="--", linewidth=1.2)
    for i, (rate, n) in enumerate(zip(rates, ns)):
        ax.text(i, 82.0, f"{rate:.0f}%\n(n={n})", ha="center", va="bottom", fontsize=12)

    ax = axes[1]
    ax.bar(x, rewards, color="#ff7f0e", width=0.62)
    ax.set_ylabel("Median last reward\n(successful runs)", fontsize=17)
    ax.set_xlabel("PPO training seed", fontsize=17)
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in seeds])
    ax.set_ylim(0, 26)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.tick_params(axis="both", labelsize=14)
    ax.axhline(15.0, color="#444444", linestyle="--", linewidth=1.2)
    for i, rew in enumerate(rewards):
        ax.text(i, rew + 0.55, f"{rew:.1f}", ha="center", va="bottom", fontsize=12)

    fig.subplots_adjust(left=0.16, right=0.97, top=0.97, bottom=0.10, hspace=0.18)
    fig.savefig(OUT, dpi=160)
    plt.close(fig)
    print("wrote", OUT)

    agree = DATA["bodies_001_to_084"]
    fig2, ax2 = plt.subplots(figsize=(8.2, 4.8))
    labels = ["Always walk", "Mixed by seed", "Never walk"]
    vals = [agree["n_always"], agree["n_mixed"], agree["n_never"]]
    colors = ["#2ca02c", "#ff7f0e", "#d62728"]
    bars = ax2.bar(labels, vals, color=colors, width=0.62)
    ax2.set_ylabel("Number of bodies", fontsize=17)
    ax2.set_xlabel("Outcome across PPO seeds 1–5\n(bodies 001–084)", fontsize=16)
    ax2.set_ylim(0, 54)
    ax2.tick_params(axis="both", labelsize=14)
    for bar, val in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.1, str(val), ha="center", va="bottom", fontsize=14)
    fig2.subplots_adjust(left=0.14, right=0.97, top=0.95, bottom=0.20)
    out2 = FIG_DIR / "dr_narrow_ppo_walk_success_agreement_seeds1to5_bodies001to084.png"
    fig2.savefig(out2, dpi=160)
    plt.close(fig2)
    print("wrote", out2)


if __name__ == "__main__":
    main()
