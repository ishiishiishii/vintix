#!/usr/bin/env python3
"""Go1 size: obs-concat (#30) vs no-morph (#21).

Dual panel (success rate + mean episode return). Never plot completion alone.
Size axis skips 1.0× jobs; baseline 1.0× uses mass@1.0 for both models.
Partial low-side points (e.g. 0.65× with <10 seeds) are included as-is.

  cd /workspace/vintix_go2
  python dr_narrow_morph_obs_concat/make_size_figure.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
OBS_SIZE = EXP_DIR / "results" / "go1" / "vintix" / "size"
OBS_MASS = EXP_DIR / "results" / "go1" / "vintix" / "mass"
BASE_SIZE = EXP_DIR.parent / "dr_narrow_vintix_bodyscale" / "results" / "go1" / "vintix" / "size"
BASE_MASS = EXP_DIR.parent / "dr_narrow_vintix_bodyscale" / "results" / "go1" / "vintix" / "mass"
FIG_DIR = EXP_DIR / "figures"
OUTPUT_STEM = "go1_10envs_10episodes"
OUT_NAME = "go1_size_obs_concat_vs_no_morph_completion_return_mean_std.png"


def collect_axis(root: Path) -> dict[float, dict[str, list[float]]]:
    by_scale: dict[float, dict[str, list[float]]] = defaultdict(
        lambda: {"completion": [], "reward": []}
    )
    if not root.is_dir():
        return {}
    for meta in root.glob("*_seed*/point.json"):
        parent = meta.parent.name
        scale_s, _seed = parent.rsplit("_seed", 1)
        scale = float(scale_s.replace("s", "").replace("p", ".", 1))
        metrics = meta.parent / f"{OUTPUT_STEM}_metrics.json"
        if not metrics.exists():
            continue
        m = json.load(open(metrics))
        by_scale[scale]["completion"].append(float(m["completion_rate"]) * 100.0)
        by_scale[scale]["reward"].append(float(m["mean_reward_per_episode"]))
    return dict(by_scale)


def with_mass_baseline(
    size_data: dict[float, dict[str, list[float]]], mass_root: Path
) -> dict[float, dict[str, list[float]]]:
    out = {k: {"completion": list(v["completion"]), "reward": list(v["reward"])} for k, v in size_data.items()}
    mass = collect_axis(mass_root)
    if 1.0 in mass and mass[1.0]["completion"]:
        out[1.0] = {
            "completion": list(mass[1.0]["completion"]),
            "reward": list(mass[1.0]["reward"]),
        }
    return out


def tick_label_indices(n: int, base: int, step: int = 1) -> list[int]:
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

    obs = with_mass_baseline(collect_axis(OBS_SIZE), OBS_MASS)
    base = with_mass_baseline(collect_axis(BASE_SIZE), BASE_MASS)
    # Align x to #30's evaluated span (plus mass@1.0). High-side beyond cliff omitted.
    obs_scales = sorted(obs)
    scales = sorted(set(obs_scales) | {x for x in base if min(obs_scales) <= x <= max(obs_scales)})
    pos = {x: i for i, x in enumerate(scales)}
    base_i = scales.index(1.0) if 1.0 in scales else 0
    out = FIG_DIR / OUT_NAME
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    series = (
        (base, "No morph (#21)", "#1f77b4"),
        (obs, "Obs-concat (#30)", "#d62728"),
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
        for data, label, color in series:
            for ax, key, ylabel in (
                (ax_c, "completion", "Success rate [%]\n(no fall in 1000 steps)"),
                (ax_r, "reward", "Mean episode return"),
            ):
                xs, mean, std, seeds = _series_stats(data, scales, key)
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
        ticks = tick_label_indices(len(scales), base_i, step=1)
        ax_r.set_xticks(ticks)
        ax_r.set_xticklabels([f"{scales[i]:g}" for i in ticks])
        ax_r.set_xlabel("Size scale (×), equally spaced (not to scale)")
        ax_c.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            frameon=False,
        )
        fig.subplots_adjust(left=0.14, right=0.98, top=0.90, bottom=0.10, hspace=0.12)
        fig.savefig(out)
        plt.close(fig)

    print(f"wrote {out}")
    for s in scales:
        o = obs.get(s, {"completion": [], "reward": []})
        b = base.get(s, {"completion": [], "reward": []})
        if o["completion"] or b["completion"]:
            om = (
                f"{np.mean(o['completion']):.1f}%/{np.mean(o['reward']):.2f} n={len(o['completion'])}"
                if o["completion"]
                else "-"
            )
            bm = (
                f"{np.mean(b['completion']):.1f}%/{np.mean(b['reward']):.2f} n={len(b['completion'])}"
                if b["completion"]
                else "-"
            )
            print(f"  {s:g}×  #30 {om}  #21 {bm}")
    return out


if __name__ == "__main__":
    main()
