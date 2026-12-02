#!/usr/bin/env python3
"""Go1 body-scale: Expert PPO vs same-body Vintix vs LOO Vintix.

Main comparison figures for the merged zeroshot body-scale Notion page.

  cd /workspace/vintix_go2
  python go1_body_scale_zeroshot/make_three_policy_figures.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
VINTIX_ROOT = EXP_DIR.parent
FIG_DIR = EXP_DIR / "figures"
SAME_ROOT = VINTIX_ROOT / "same_body_scale_zeroshot" / "results" / "go1" / "vintix"
LOO_CSV = VINTIX_ROOT / "robot_body_scale_zeroshot" / "results.csv"
OUTPUT_STEM = "go1_10envs_10episodes"

AXES = ("mass", "size", "size_density")
AXIS_XLABEL = {
    "mass": "Mass scale (× Go1; equally spaced, not to scale)",
    "size": "Size scale, mass fixed (× Go1; equally spaced, not to scale)",
    "size_density": "Size scale, density fixed (× Go1; equally spaced, not to scale)",
}
COLORS = {
    "expert": "#2ca02c",
    "same": "#1f77b4",
    "loo": "#7f7f7f",
}
LABELS = {
    "expert": "Expert PPO",
    "same": "Go1-only Vintix",
    "loo": "LOO Vintix",
}


def collect_same(axis: str) -> dict[float, list[float]]:
    root = SAME_ROOT / axis
    by: dict[float, list[float]] = defaultdict(list)
    if not root.exists():
        return {}
    for meta in root.glob("*_seed*/point.json"):
        parent = meta.parent.name
        scale_s, _ = parent.rsplit("_seed", 1)
        scale = float(scale_s.replace("s", "").replace("p", "."))
        metrics = meta.parent / f"{OUTPUT_STEM}_metrics.json"
        if not metrics.exists():
            continue
        by[scale].append(float(json.load(open(metrics))["completion_rate"]) * 100.0)
    return dict(by)


def collect_loo_expert() -> dict[str, dict[str, dict[float, tuple[float, float, int]]]]:
    """policy in {loo, expert} -> axis -> scale -> (mean, std, n)."""
    out: dict[str, dict[str, dict[float, tuple[float, float, int]]]] = {
        "loo": defaultdict(dict),
        "expert": defaultdict(dict),
    }
    with open(LOO_CSV) as f:
        for row in csv.DictReader(f):
            if row["robot"] != "go1":
                continue
            if row["policy"] == "vintix":
                key = "loo"
            elif row["policy"] == "expert":
                key = "expert"
            else:
                continue
            axis = row["axis"]
            scale = float(row["scale"])
            out[key][axis][scale] = (
                float(row["completion_mean"]),
                float(row["completion_std"]),
                int(float(row["n_seeds"])),
            )
    return out


def collect_other_loo_mass() -> dict[str, dict[float, float]]:
    """robot -> scale -> completion mean for LOO Vintix mass axis."""
    out: dict[str, dict[float, float]] = defaultdict(dict)
    with open(LOO_CSV) as f:
        for row in csv.DictReader(f):
            if row["policy"] != "vintix" or row["axis"] != "mass":
                continue
            if row["robot"] == "go1":
                continue
            out[row["robot"]][float(row["scale"])] = float(row["completion_mean"])
    return dict(out)


def tick_label_indices(n: int, base: int, step: int = 3) -> list[int]:
    labeled = {0, n - 1, base}
    for i in range(base - step, -1, -step):
        labeled.add(i)
    for i in range(base + step, n, step):
        labeled.add(i)
    return sorted(labeled)


def seed_label(ns: list[int]) -> str:
    n0, n1 = min(ns), max(ns)
    return f"{n0}-{n1} Seeds" if n0 != n1 else f"{n0} Seeds"


def plot_axis(
    axis: str,
    same: dict[float, list[float]],
    loo: dict[float, tuple[float, float, int]],
    expert: dict[float, tuple[float, float, int]],
    out: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scales = sorted(set(same) | set(loo) | set(expert))
    # Align x-range across series. Prefer Expert span, but mass Expert goes to 4×
    # with a long all-zero tail — clip mass at 2× (same as body-PPO span in go1_body_scale).
    if expert:
        emax = max(expert)
        if axis == "mass":
            emax = min(emax, 2.0)
        scales = [s for s in scales if s <= emax + 1e-12]
    pos = {s: i for i, s in enumerate(scales)}
    base = next((i for i, s in enumerate(scales) if abs(s - 1.0) < 1e-12), 0)

    with plt.rc_context(
        {
            "font.size": 16,
            "axes.labelsize": 18,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 12,
            "axes.linewidth": 1.4,
        }
    ):
        fig, ax = plt.subplots(1, 1, figsize=(10.5, 5.4))

        def draw(key: str, xs_src: dict, is_same: bool = False) -> None:
            xs = [s for s in scales if s in xs_src]
            if not xs:
                return
            xp = np.array([pos[s] for s in xs], dtype=float)
            if is_same:
                vals = [np.asarray(xs_src[s], dtype=float) for s in xs]
                mean = np.array([v.mean() for v in vals])
                std = np.array([v.std(ddof=0) for v in vals])
                ns = [len(v) for v in vals]
            else:
                mean = np.array([xs_src[s][0] for s in xs])
                std = np.array([xs_src[s][1] for s in xs])
                ns = [xs_src[s][2] for s in xs]
            color = COLORS[key]
            ax.plot(
                xp,
                mean,
                "o-",
                color=color,
                label=f"{LABELS[key]} ({seed_label(ns)})",
                lw=2.8,
                ms=6,
                zorder=4 if key == "same" else 3,
            )
            ax.fill_between(xp, mean - std, mean + std, color=color, alpha=0.22, lw=0, zorder=2)

        # Narrative order in legend: Expert → Go1-only → LOO
        draw("expert", expert)
        draw("same", same, is_same=True)
        draw("loo", loo)

        if 1.0 in pos:
            ax.axvline(pos[1.0], color="black", lw=1.3, ls="--", alpha=0.45)
        ax.set_ylim(-5, 105)
        ax.set_ylabel("Success rate [%]\n(no fall in 1000 steps)")
        ax.set_xlabel(AXIS_XLABEL[axis])
        ax.grid(True, alpha=0.3)
        ax.tick_params(width=1.3, length=6)
        tick_idx = set(tick_label_indices(len(scales), base, step=3))
        ax.set_xticks(range(len(scales)))
        ax.set_xticklabels([f"{scales[i]:g}" if i in tick_idx else "" for i in range(len(scales))])
        # Legend under axes, same width (no bbox_inches='tight')
        fig.subplots_adjust(left=0.12, right=0.98, top=0.96, bottom=0.28)
        axes_mid = 0.5 * (0.12 + 0.98)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(axes_mid, 0.08),
            ncol=3,
            frameon=False,
            handlelength=2.0,
            columnspacing=1.4,
            handletextpad=0.5,
        )
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160)
        plt.close(fig)
    return out


def summary_rows(
    axis: str,
    same: dict[float, list[float]],
    loo: dict[float, tuple[float, float, int]],
    expert: dict[float, tuple[float, float, int]],
) -> list[dict]:
    """Key scales around 1.0 and cliffs for markdown table."""
    scales = sorted(set(same) | set(loo) | set(expert))
    # keep 1.0 neighbors + first zero on heavy side for each policy
    keep = {s for s in scales if 0.5 - 1e-9 <= s <= 1.3 + 1e-9}

    def mean_std(policy: str, s: float) -> str:
        if policy == "same":
            if s not in same or not same[s]:
                return "—"
            v = np.asarray(same[s], dtype=float)
            return f"{v.mean():.1f}±{v.std(ddof=0):.1f}"
        src = loo if policy == "loo" else expert
        if s not in src:
            return "—"
        m, sd, _ = src[s]
        return f"{m:.1f}±{sd:.1f}"

    rows = []
    for s in sorted(keep):
        rows.append(
            {
                "scale": s,
                "expert": mean_std("expert", s),
                "same": mean_std("same", s),
                "loo": mean_std("loo", s),
            }
        )
    return rows


def write_tables(
    all_rows: dict[str, list[dict]],
    other_loo: dict[str, dict[float, float]],
) -> Path:
    path = FIG_DIR / "go1_three_policy_summary_tables.md"
    lines = [
        "# Go1 three-policy summary (Expert PPO / Same-body Vintix / LOO Vintix)",
        "",
        "Success rate [%] = mean±std over seeds. Same-body from `same_body_scale_zeroshot`; "
        "Expert & LOO from `robot_body_scale_zeroshot/results.csv`.",
        "",
    ]
    for axis in AXES:
        lines.append(f"## {axis}")
        lines.append("")
        lines.append("| Scale | Expert PPO | Same-body Vintix | LOO Vintix |")
        lines.append("| --- | --- | --- | --- |")
        for r in all_rows[axis]:
            bold = abs(r["scale"] - 1.0) < 1e-12
            sc = f"**{r['scale']:g}**" if bold else f"{r['scale']:g}"
            lines.append(f"| {sc} | {r['expert']} | {r['same']} | {r['loo']} |")
        lines.append("")
    lines.append("## Other robots (LOO Vintix, mass axis, supplement)")
    lines.append("")
    lines.append("| Robot | 1.0× | Notes (heavy side) |")
    lines.append("| --- | --- | --- |")
    for robot in sorted(other_loo):
        pts = other_loo[robot]
        at1 = pts.get(1.0, float("nan"))
        heavy = sorted((s, c) for s, c in pts.items() if s >= 1.0)
        note = ", ".join(f"{s:g}×={c:.1f}%" for s, c in heavy[:5])
        lines.append(f"| {robot} | {at1:.1f}% | {note} |")
    lines.append("")
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    bundled = collect_loo_expert()
    other = collect_other_loo_mass()
    all_rows: dict[str, list[dict]] = {}
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for axis in AXES:
        same = collect_same(axis)
        loo = dict(bundled["loo"].get(axis, {}))
        expert = dict(bundled["expert"].get(axis, {}))
        out = FIG_DIR / f"go1_{axis}_expert_same_loo_completion_mean_std.png"
        plot_axis(axis, same, loo, expert, out)
        print("wrote", out)
        all_rows[axis] = summary_rows(axis, same, loo, expert)
    table = write_tables(all_rows, other)
    print("wrote", table)


if __name__ == "__main__":
    main()
