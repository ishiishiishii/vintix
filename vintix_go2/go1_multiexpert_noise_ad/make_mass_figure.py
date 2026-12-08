#!/usr/bin/env python3
"""Go1 mass: multi-expert noise AD (#31) vs Go1 PPO expert.

Dual panel (success rate + mean episode return). Never plot completion alone.

  cd /workspace/vintix_go2
  python go1_multiexpert_noise_ad/make_mass_figure.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
ME_ROOT = EXP_DIR / "results" / "go1" / "vintix" / "mass"
EXPERT_ROOT = (
    EXP_DIR.parent / "go1_body_scale_zeroshot" / "results" / "expert" / "mass"
)
FIG_DIR = EXP_DIR / "figures"
OUTPUT_STEM = "go1_10envs_10episodes"
OUT_NAME = "go1_mass_multiexpert_vs_expert_completion_return_mean_std.png"


def _scale_from_dirname(name: str) -> float:
    scale_s, _seed = name.rsplit("_seed", 1)
    return float(scale_s.replace("s", "").replace("p", ".", 1))


def _from_episodes_csv(point: Path) -> tuple[float, float] | None:
    ep = point / f"{OUTPUT_STEM}_episodes.csv"
    if not ep.exists():
        return None
    rows = list(csv.DictReader(open(ep)))
    by_env: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_env[int(r["env_index"])].append(r)
    kept: list[dict] = []
    for env_rows in by_env.values():
        kept.extend(sorted(env_rows, key=lambda r: int(r["episode_number"]))[:10])
    if not kept:
        return None
    reward = np.array([float(r["cumulative_reward"]) for r in kept])
    length = np.array([float(r["episode_length"]) for r in kept])
    completion = float((length >= 1000).mean() * 100.0)
    return completion, float(reward.mean())


def _from_metrics_json(point: Path) -> tuple[float, float] | None:
    metrics = point / f"{OUTPUT_STEM}_metrics.json"
    if not metrics.exists():
        return None
    m = json.load(open(metrics))
    return float(m["completion_rate"]) * 100.0, float(m["mean_reward_per_episode"])


def collect_axis(root: Path, prefer_csv: bool = True) -> dict[float, dict[str, list[float]]]:
    by_scale: dict[float, dict[str, list[float]]] = defaultdict(
        lambda: {"completion": [], "reward": []}
    )
    if not root.is_dir():
        return {}
    for meta in root.glob("*_seed*/point.json"):
        point = meta.parent
        scale = _scale_from_dirname(point.name)
        vals = _from_episodes_csv(point) if prefer_csv else None
        if vals is None:
            vals = _from_metrics_json(point)
        if vals is None:
            continue
        completion, reward = vals
        by_scale[scale]["completion"].append(completion)
        by_scale[scale]["reward"].append(reward)
    return dict(by_scale)


def tick_label_indices(n: int, base: int, step: int = 2) -> list[int]:
    labeled = {0, n - 1, base}
    for i in range(base - step, -1, -step):
        labeled.add(i)
    for i in range(base + step, n, step):
        labeled.add(i)
    return sorted(labeled)


def _series_stats(
    by_scale: dict[float, dict[str, list[float]]], scales: list[float], key: str
):
    xs = [x for x in scales if x in by_scale and by_scale[x][key]]
    vals = [np.array(by_scale[x][key]) for x in xs]
    mean = np.array([v.mean() for v in vals])
    std = np.array([v.std(ddof=0) for v in vals])
    n0, n1 = min(len(v) for v in vals), max(len(v) for v in vals)
    seeds = f"{n0}-{n1} Seeds" if n0 != n1 else f"{n0} Seeds"
    return xs, mean, std, seeds


def main() -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    me = collect_axis(ME_ROOT, prefer_csv=True)
    expert = collect_axis(EXPERT_ROOT, prefer_csv=True)
    # Show Expert a bit past #31's high cliff so the PPO drop is visible.
    xmax = max(1.2, max(me) if me else 1.1)
    scales = sorted({x for x in (set(me) | set(expert)) if x <= xmax + 1e-12})
    pos = {x: i for i, x in enumerate(scales)}
    base_i = scales.index(1.0) if 1.0 in scales else 0
    out = FIG_DIR / OUT_NAME
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    series = (
        (expert, "Go1 PPO expert", "#7f7f7f"),
        (me, "Multi-expert Vintix (#31)", "#ff7f0e"),
    )

    with plt.rc_context(
        {
            "font.size": 16,
            "axes.labelsize": 18,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 12,
            "axes.linewidth": 1.2,
        }
    ):
        fig, (ax_c, ax_r) = plt.subplots(
            2, 1, figsize=(10.5, 8.6), sharex=True, dpi=160
        )
        seed_label = ""
        for data, label, color in series:
            for ax, key, ylabel in (
                (ax_c, "completion", "Success rate [%]\n(no fall in 1000 steps)"),
                (ax_r, "reward", "Mean episode return"),
            ):
                xs, mean, std, seeds = _series_stats(data, scales, key)
                if not xs:
                    continue
                seed_label = seeds
                xi = [pos[x] for x in xs]
                ax.plot(xi, mean, color=color, lw=2.4, label=f"{label} ({seeds})")
                ax.fill_between(
                    xi, mean - std, mean + std, color=color, alpha=0.22, lw=0
                )
                ax.set_ylabel(ylabel)

        for ax in (ax_c, ax_r):
            ax.axvline(base_i, color="#444444", lw=1.0, ls="--", alpha=0.7)
            ax.grid(True, axis="y", alpha=0.25)
            ax.set_xlim(-0.4, len(scales) - 0.6)

        ax_c.set_ylim(-3, 105)
        ticks = tick_label_indices(len(scales), base_i, step=2)
        ax_r.set_xticks(ticks)
        ax_r.set_xticklabels([f"{scales[i]:g}" for i in ticks])
        ax_r.set_xlabel("Mass scale (×), equally spaced (not to scale)")
        ax_c.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            frameon=False,
        )
        fig.subplots_adjust(left=0.14, right=0.98, top=0.90, bottom=0.10, hspace=0.12)
        fig.savefig(out)
        plt.close(fig)
    print(f"wrote {out} ({seed_label})")
    return out


if __name__ == "__main__":
    main()
