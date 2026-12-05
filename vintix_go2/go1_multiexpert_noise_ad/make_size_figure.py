#!/usr/bin/env python3
"""Go1 size completion: multi-expert noise AD (#31) vs single-expert go1_data1M (#18).

Size grid skips 1.0× (same body as mass 1.0×); we inject mass-1.0 completion as the
size baseline for both series so the cliff around 1.0 is readable.

  cd /workspace/vintix_go2
  python go1_multiexpert_noise_ad/make_size_figure.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
ME_SIZE = EXP_DIR / "results" / "go1" / "vintix" / "size"
ME_MASS = EXP_DIR / "results" / "go1" / "vintix" / "mass"
BASE_SIZE = EXP_DIR.parent / "same_body_scale_zeroshot" / "results" / "go1" / "vintix" / "size"
BASE_MASS = EXP_DIR.parent / "same_body_scale_zeroshot" / "results" / "go1" / "vintix" / "mass"
FIG_DIR = EXP_DIR / "figures"
OUTPUT_STEM = "go1_10envs_10episodes"
OUT_NAME = "go1_size_multiexpert_vs_go1data1m_completion_mean_std.png"


def collect_axis(root: Path) -> dict[float, list[float]]:
    by_scale: dict[float, list[float]] = defaultdict(list)
    if not root.is_dir():
        return {}
    for meta in root.glob("*_seed*/point.json"):
        parent = meta.parent.name
        scale_s, _seed = parent.rsplit("_seed", 1)
        scale = float(scale_s.replace("s", "").replace("p", ".", 1))
        metrics = meta.parent / f"{OUTPUT_STEM}_metrics.json"
        if not metrics.exists():
            continue
        cr = float(json.load(open(metrics))["completion_rate"]) * 100.0
        by_scale[scale].append(cr)
    return dict(by_scale)


def inject_baseline(size: dict[float, list[float]], mass: dict[float, list[float]]) -> dict[float, list[float]]:
    out = dict(size)
    if 1.0 not in out and 1.0 in mass and mass[1.0]:
        out[1.0] = list(mass[1.0])
    return out


def tick_label_indices(n: int, base: int, step: int = 2) -> list[int]:
    labeled = {0, n - 1, base}
    for i in range(base - step, -1, -step):
        labeled.add(i)
    for i in range(base + step, n, step):
        labeled.add(i)
    return sorted(labeled)


def _series_stats(by_scale: dict[float, list[float]], scales: list[float]):
    xs = [x for x in scales if x in by_scale and by_scale[x]]
    vals = [np.array(by_scale[x]) for x in xs]
    mean = np.array([v.mean() for v in vals])
    std = np.array([v.std(ddof=0) for v in vals])
    n0, n1 = min(len(v) for v in vals), max(len(v) for v in vals)
    seeds = f"{n0}-{n1} Seeds" if n0 != n1 else f"{n0} Seeds"
    return xs, mean, std, seeds


def main() -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    me = inject_baseline(collect_axis(ME_SIZE), collect_axis(ME_MASS))
    base = inject_baseline(collect_axis(BASE_SIZE), collect_axis(BASE_MASS))
    # Align x to multi-expert evaluated span (high cliff at 1.1 so far).
    xmax = max(me) if me else 1.1
    # Keep only scales with enough seeds on #31 (or the injected 1.0).
    me_ready = {s: v for s, v in me.items() if len(v) >= 5 or abs(s - 1.0) < 1e-12}
    scales = sorted({x for x in (set(me_ready) | set(base)) if x <= xmax + 1e-12 and x in me_ready})
    pos = {x: i for i, x in enumerate(scales)}
    base_i = scales.index(1.0) if 1.0 in scales else 0
    out = FIG_DIR / OUT_NAME
    FIG_DIR.mkdir(parents=True, exist_ok=True)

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
        fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=160)
        colors = {"base": "#1f77b4", "me": "#ff7f0e"}

        for data, label, color in (
            (base, "Single-expert (#18)", colors["base"]),
            (me_ready, "Multi-expert (#31)", colors["me"]),
        ):
            xs, mean, std, seeds = _series_stats(data, scales)
            xi = [pos[x] for x in xs]
            ax.plot(xi, mean, color=color, lw=2.4, label=f"{label} ({seeds})")
            ax.fill_between(xi, mean - std, mean + std, color=color, alpha=0.22, lw=0)

        ax.axvline(base_i, color="#444444", lw=1.0, ls="--", alpha=0.7)
        ax.set_ylim(-3, 105)
        ax.set_ylabel("Success rate [%]\n(no fall in 1000 steps)")
        ax.set_xlabel("Size scale (×), equally spaced (not to scale)")
        ticks = tick_label_indices(len(scales), base_i, step=2)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{scales[i]:g}" for i in ticks])
        ax.set_xlim(-0.4, len(scales) - 0.6)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
        fig.subplots_adjust(left=0.14, right=0.98, top=0.96, bottom=0.22)
        fig.savefig(out)
        plt.close(fig)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
