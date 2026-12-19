#!/usr/bin/env python3
"""Plot DR narrow PPO walk-success rate, agreement, and leg-length bins."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
DATA = json.loads((EXP_DIR / "walk_success_by_seed.json").read_text())
MORPH = json.loads((EXP_DIR / "walk_success_vs_morph.json").read_text())
FIG_DIR = EXP_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
OUT = FIG_DIR / "dr_narrow_ppo_walk_success_rate_and_median_reward_by_seed.png"


def agreement_block() -> tuple[str, dict]:
    keys = [k for k in DATA if k.startswith("bodies_001_to_")]
    if not keys:
        raise SystemExit("missing agreement block in walk_success_by_seed.json")
    key = sorted(keys)[-1]
    return key, DATA[key]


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
        label = f"{rate:.0f}%" if n == 100 else f"{rate:.1f}%"
        ax.text(i, 82.0, f"{label}\n(n={n})", ha="center", va="bottom", fontsize=12)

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

    key, agree = agreement_block()
    last_id = key.split("_")[-1]
    fig2, ax2 = plt.subplots(figsize=(8.2, 4.8))
    labels = ["Always walk", "Mixed by seed", "Never walk"]
    vals = [agree["n_always"], agree["n_mixed"], agree["n_never"]]
    colors = ["#2ca02c", "#ff7f0e", "#d62728"]
    bars = ax2.bar(labels, vals, color=colors, width=0.62)
    ax2.set_ylabel("Number of bodies", fontsize=17)
    ax2.set_xlabel(f"Outcome across PPO seeds 1-5\n(bodies 001-{last_id})", fontsize=16)
    ymax = max(vals) + 12
    ax2.set_ylim(0, ymax)
    ax2.tick_params(axis="both", labelsize=14)
    for bar, val in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.1, str(val), ha="center", va="bottom", fontsize=14)
    fig2.subplots_adjust(left=0.14, right=0.97, top=0.95, bottom=0.20)
    out2 = FIG_DIR / f"dr_narrow_ppo_walk_success_agreement_seeds1to5_bodies001to{last_id}.png"
    fig2.savefig(out2, dpi=160)
    plt.close(fig2)
    print("wrote", out2)

    morph_key = (
        "seeds_1_to_5_bodies_001_to_100"
        if "seeds_1_to_5_bodies_001_to_100" in MORPH
        else "seeds_1_to_4_bodies_001_to_100"
    )
    s_morph = MORPH[morph_key]
    bins = s_morph["leg_bins"]
    labels = [f"{row['lo']:.2f}-{row['hi']:.2f}" for row in bins]
    x = np.arange(len(bins))
    width = 0.24
    fig3, axes3 = plt.subplots(3, 1, figsize=(8.8, 10.2), sharex=True)
    ax = axes3[0]
    ax.bar(x - width, [row["n_always"] for row in bins], width=width, color="#2ca02c", label="Always walk")
    ax.bar(x, [row["n_mixed"] for row in bins], width=width, color="#ff7f0e", label="Mixed by seed")
    ax.bar(x + width, [row["n_never"] for row in bins], width=width, color="#d62728", label="Never walk")
    ax.set_ylabel("Number of bodies", fontsize=17)
    ax.set_ylim(0, 36)
    ax.tick_params(axis="both", labelsize=13)
    ax.legend(fontsize=12, loc="upper right", frameon=False)

    rates_bin = [100.0 * row["mean_seed_success"] for row in bins]
    rews = [row["median_last_reward"] for row in bins]
    ax = axes3[1]
    ax.bar(x, rates_bin, width=0.62, color="#1f77b4")
    ax.set_ylabel("Mean seed success [%]", fontsize=16)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 65, 75, 100])
    ax.axhline(65.0, color="#444444", linestyle="--", linewidth=1.2)
    ax.tick_params(axis="both", labelsize=13)
    for i, (rate, n) in enumerate(zip(rates_bin, [row["n"] for row in bins])):
        if rate >= 90:
            ax.text(i, rate - 8.0, f"{rate:.0f}%\n(n={n})", ha="center", va="top", fontsize=11, color="white")
        else:
            ax.text(i, max(rate, 2.0) + 3.0, f"{rate:.0f}%\n(n={n})", ha="center", va="bottom", fontsize=11)

    ax = axes3[2]
    ax.bar(x, rews, width=0.62, color="#ff7f0e")
    ax.set_ylabel("Median last reward\n(all runs)", fontsize=16)
    ax.set_xlabel("Leg length [m]", fontsize=17)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 26)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.axhline(15.0, color="#444444", linestyle="--", linewidth=1.2)
    ax.tick_params(axis="both", labelsize=13)
    for i, rew in enumerate(rews):
        label = f"{rew:.2f}" if rew < 1.0 else f"{rew:.1f}"
        ax.text(i, max(rew, 0.0) + 0.55, label, ha="center", va="bottom", fontsize=12)
    fig3.subplots_adjust(left=0.16, right=0.97, top=0.98, bottom=0.08, hspace=0.16)
    seed_tag = "seeds1to5" if morph_key.startswith("seeds_1_to_5") else "seeds1to4"
    out3 = FIG_DIR / f"dr_narrow_ppo_walk_success_and_reward_by_leg_length_bin_{seed_tag}.png"
    fig3.savefig(out3, dpi=160)
    plt.close(fig3)
    print("wrote", out3)


if __name__ == "__main__":
    main()
