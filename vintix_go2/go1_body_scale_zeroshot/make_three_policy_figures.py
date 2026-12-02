#!/usr/bin/env python3
"""Go1 body-scale: Expert PPO vs Go1-only Vintix vs LOO Vintix.

Main figures: success rate + episode return (mean ± std).
Supplement: Vintix episode-index curves and late-episode-only aggregates
(after the early falling / in-context adaptation phase).

  cd /workspace/vintix_go2
  python go1_body_scale_zeroshot/make_three_policy_figures.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
VINTIX_ROOT = EXP_DIR.parent
FIG_DIR = EXP_DIR / "figures"
SAME_ROOT = VINTIX_ROOT / "same_body_scale_zeroshot" / "results" / "go1" / "vintix"
LOO_GO1 = EXP_DIR / "results"  # expert/ + vintix/ for mass & size (go1_without)
LOO_ROBOT = VINTIX_ROOT / "robot_body_scale_zeroshot" / "results" / "go1"
LOO_CSV = VINTIX_ROOT / "robot_body_scale_zeroshot" / "results.csv"
OUTPUT_STEM = "go1_10envs_10episodes"
MAX_EPISODES = 10
# 0-based: keep episodes 2..9 (= 3rd–10th) as "after early falls / context warmup"
LATE_START = 2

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
# Scales for episode-index supplement panels (near nominal + cliff)
SUPPLEMENT_SCALES = {
    "mass": [1.0, 1.1, 1.15, 1.2, 1.25],
    "size": [1.0, 1.1, 1.15, 1.2, 1.25],
    "size_density": [0.8, 0.9, 1.0, 1.1],
}


def scale_tag(scale: float) -> str:
    return f"s{scale:.3f}".replace(".", "p")


def seed_label(ns: Iterable[int]) -> str:
    ns = list(ns)
    n0, n1 = min(ns), max(ns)
    return f"{n0}-{n1} Seeds" if n0 != n1 else f"{n0} Seeds"


def tick_label_indices(n: int, base: int, step: int = 3) -> List[int]:
    labeled = {0, n - 1, base}
    for i in range(base - step, -1, -step):
        labeled.add(i)
    for i in range(base + step, n, step):
        labeled.add(i)
    return sorted(labeled)


def point_dirs(root: Path, scale: float) -> List[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.glob(f"{scale_tag(scale)}_seed*") if p.is_dir())


def episodes_csv(point: Path) -> Optional[Path]:
    p = point / f"{OUTPUT_STEM}_episodes.csv"
    return p if p.exists() else None


def per_seed_from_episodes(
    point: Path, ep_start: int = 0, ep_end: int = MAX_EPISODES
) -> Optional[Tuple[float, float]]:
    """Return (completion%, mean episode return) over envs × [ep_start, ep_end)."""
    path = episodes_csv(point)
    if path is None:
        return None
    by_env: Dict[int, List[dict]] = defaultdict(list)
    for r in csv.DictReader(open(path)):
        by_env[int(r["env_index"])].append(r)
    done: List[float] = []
    rew: List[float] = []
    for rows in by_env.values():
        rows = sorted(rows, key=lambda r: int(r["episode_number"]))[:MAX_EPISODES]
        for i, r in enumerate(rows):
            if i < ep_start or i >= ep_end:
                continue
            done.append(1.0 if float(r["episode_length"]) >= 1000 else 0.0)
            rew.append(float(r["cumulative_reward"]))
    if not done:
        return None
    return float(np.mean(done) * 100.0), float(np.mean(rew))


def per_seed_from_metrics(point: Path) -> Optional[Tuple[float, float]]:
    metrics = point / f"{OUTPUT_STEM}_metrics.json"
    if not metrics.exists():
        return None
    m = json.load(open(metrics))
    return float(m["completion_rate"]) * 100.0, float(m["mean_reward_per_episode"])


def resolve_policy_root(policy: str, axis: str) -> Path:
    """Directory that holds ``sXXpYYY_seed*`` points for this policy/axis."""
    if policy == "same":
        return SAME_ROOT / axis
    # LOO mass/size live under go1_body_scale; size_density under robot_body_scale.
    if axis in ("mass", "size"):
        sub = "vintix" if policy == "loo" else "expert"
        return LOO_GO1 / sub / axis
    sub = "vintix" if policy == "loo" else "expert"
    return LOO_ROBOT / sub / axis


def nominal_fallback_root(policy: str) -> Path:
    """At 1.0× the body is the nominal Go1; mass/size/size_density coincide."""
    if policy == "same":
        return SAME_ROOT / "mass"
    sub = "vintix" if policy == "loo" else "expert"
    return LOO_GO1 / sub / "mass"


def collect_seed_series(
    policy: str, axis: str, ep_start: int = 0, ep_end: int = MAX_EPISODES
) -> Dict[float, List[Tuple[float, float]]]:
    """scale -> list of (completion%, reward) per seed."""
    root = resolve_policy_root(policy, axis)
    by: Dict[float, List[Tuple[float, float]]] = defaultdict(list)
    scales = set()
    if root.exists():
        for p in root.glob("*_seed*"):
            if not p.is_dir():
                continue
            tag = p.name.rsplit("_seed", 1)[0]
            try:
                scales.add(float(tag.replace("s", "").replace("p", ".")))
            except ValueError:
                continue
    # Always consider 1.0 (may come from mass fallback).
    scales.add(1.0)
    for scale in sorted(scales):
        dirs = point_dirs(root, scale)
        used_fallback = False
        if not dirs and abs(scale - 1.0) < 1e-12:
            dirs = point_dirs(nominal_fallback_root(policy), 1.0)
            used_fallback = bool(dirs)
        for point in dirs:
            if ep_start == 0 and ep_end == MAX_EPISODES:
                # Prefer metrics when available (matches published aggregates).
                got = per_seed_from_metrics(point)
                if got is None:
                    got = per_seed_from_episodes(point, ep_start, ep_end)
            else:
                got = per_seed_from_episodes(point, ep_start, ep_end)
            if got is not None:
                by[scale].append(got)
        if used_fallback and scale in by:
            # Keep point; callers note the mass-axis borrow for size / size_density.
            pass
    return dict(by)


def aggregate(
    series: Dict[float, List[Tuple[float, float]]]
) -> Dict[float, Tuple[float, float, float, float, int]]:
    """scale -> (comp_mean, comp_std, rew_mean, rew_std, n)."""
    out: Dict[float, Tuple[float, float, float, float, int]] = {}
    for scale, vals in series.items():
        if not vals:
            continue
        c = np.asarray([v[0] for v in vals], dtype=float)
        r = np.asarray([v[1] for v in vals], dtype=float)
        out[scale] = (
            float(c.mean()),
            float(c.std(ddof=0)),
            float(r.mean()),
            float(r.std(ddof=0)),
            len(vals),
        )
    return out


def collect_loo_expert_csv() -> Dict[str, Dict[str, Dict[float, Tuple[float, float, float, float, int]]]]:
    """Fallback aggregates from results.csv when episode dirs are thin."""
    out: Dict[str, Dict[str, Dict[float, Tuple[float, float, float, float, int]]]] = {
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
            out[key][row["axis"]][float(row["scale"])] = (
                float(row["completion_mean"]),
                float(row["completion_std"]),
                float(row["reward_mean"]),
                float(row["reward_std"]),
                int(float(row["n_seeds"])),
            )
    return out


def merge_prefers_episodes(
    episode_agg: Dict[float, Tuple[float, float, float, float, int]],
    csv_agg: Dict[float, Tuple[float, float, float, float, int]],
) -> Dict[float, Tuple[float, float, float, float, int]]:
    merged = dict(csv_agg)
    merged.update(episode_agg)  # episode/metrics win when present
    return merged


def completion_by_episode_index(
    policy: str, axis: str, scale: float
) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    """Return (comp% length MAX_EP, rew length MAX_EP, n_env_trajectories)."""
    root = resolve_policy_root(policy, axis)
    dirs = point_dirs(root, scale)
    if not dirs and abs(scale - 1.0) < 1e-12:
        dirs = point_dirs(nominal_fallback_root(policy), 1.0)
    done_mat: List[List[float]] = []
    rew_mat: List[List[float]] = []
    for point in dirs:
        path = episodes_csv(point)
        if path is None:
            continue
        by_env: Dict[int, List[dict]] = defaultdict(list)
        for r in csv.DictReader(open(path)):
            by_env[int(r["env_index"])].append(r)
        for rows in by_env.values():
            rows = sorted(rows, key=lambda r: int(r["episode_number"]))[:MAX_EPISODES]
            if len(rows) < MAX_EPISODES:
                continue
            done_mat.append([1.0 if float(r["episode_length"]) >= 1000 else 0.0 for r in rows])
            rew_mat.append([float(r["cumulative_reward"]) for r in rows])
    if not done_mat:
        return None
    return (
        np.asarray(done_mat).mean(0) * 100.0,
        np.asarray(rew_mat).mean(0),
        len(done_mat),
    )


def plot_main(
    axis: str,
    same: Dict[float, Tuple[float, float, float, float, int]],
    loo: Dict[float, Tuple[float, float, float, float, int]],
    expert: Dict[float, Tuple[float, float, float, float, int]],
    out: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scales = sorted(set(same) | set(loo) | set(expert))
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
        fig, (ax_c, ax_r) = plt.subplots(2, 1, figsize=(10.5, 8.6), sharex=True)

        def draw(key: str, src: Dict[float, Tuple[float, float, float, float, int]]) -> None:
            xs = [s for s in scales if s in src]
            if not xs:
                return
            xp = np.array([pos[s] for s in xs], dtype=float)
            c_m = np.array([src[s][0] for s in xs])
            c_s = np.array([src[s][1] for s in xs])
            r_m = np.array([src[s][2] for s in xs])
            r_s = np.array([src[s][3] for s in xs])
            ns = [src[s][4] for s in xs]
            color = COLORS[key]
            label = f"{LABELS[key]} ({seed_label(ns)})"
            z = 4 if key == "same" else 3
            ax_c.plot(xp, c_m, "o-", color=color, label=label, lw=2.8, ms=6, zorder=z)
            ax_c.fill_between(xp, c_m - c_s, c_m + c_s, color=color, alpha=0.22, lw=0, zorder=2)
            ax_r.plot(xp, r_m, "o-", color=color, label=label, lw=2.8, ms=6, zorder=z)
            ax_r.fill_between(xp, r_m - r_s, r_m + r_s, color=color, alpha=0.22, lw=0, zorder=2)

        draw("expert", expert)
        draw("same", same)
        draw("loo", loo)

        for ax in (ax_c, ax_r):
            if 1.0 in pos:
                ax.axvline(pos[1.0], color="black", lw=1.3, ls="--", alpha=0.45)
            ax.grid(True, alpha=0.3)
            ax.tick_params(width=1.3, length=6)
        ax_c.set_ylim(-5, 105)
        ax_c.set_ylabel("Success rate [%]\n(no fall in 1000 steps)")
        ax_r.set_ylabel("Episode return")
        tick_idx = set(tick_label_indices(len(scales), base, step=3))
        ax_r.set_xticks(range(len(scales)))
        ax_r.set_xticklabels([f"{scales[i]:g}" if i in tick_idx else "" for i in range(len(scales))])
        ax_r.set_xlabel(AXIS_XLABEL[axis])

        fig.subplots_adjust(left=0.14, right=0.99, top=0.99, bottom=0.14, hspace=0.12)
        handles, labels = ax_c.get_legend_handles_labels()
        axes_mid = 0.5 * (0.14 + 0.99)
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=3,
            frameon=False,
            bbox_to_anchor=(axes_mid, 0.055),
            handlelength=2.0,
            columnspacing=1.4,
            handletextpad=0.5,
        )
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160)
        plt.close(fig)
    return out


def plot_late_overlay(
    axis: str,
    all_expert: Dict[float, Tuple[float, float, float, float, int]],
    late_expert: Dict[float, Tuple[float, float, float, float, int]],
    all_same: Dict[float, Tuple[float, float, float, float, int]],
    late_same: Dict[float, Tuple[float, float, float, float, int]],
    all_loo: Dict[float, Tuple[float, float, float, float, int]],
    late_loo: Dict[float, Tuple[float, float, float, float, int]],
    out: Path,
) -> Path:
    """All episodes vs late episodes for Expert PPO / Go1-only / LOO."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scales = sorted(
        set(all_expert)
        | set(late_expert)
        | set(all_same)
        | set(late_same)
        | set(all_loo)
        | set(late_loo)
    )
    if axis == "mass":
        scales = [s for s in scales if s <= 2.0 + 1e-12]
    elif axis == "size":
        scales = [s for s in scales if s <= 2.0 + 1e-12]
    pos = {s: i for i, s in enumerate(scales)}
    base = next((i for i, s in enumerate(scales) if abs(s - 1.0) < 1e-12), 0)

    styles = {
        ("expert", "all"): (COLORS["expert"], "-", "Expert, all ep."),
        ("expert", "late"): (COLORS["expert"], "--", f"Expert, ep≥{LATE_START + 1}"),
        ("same", "all"): (COLORS["same"], "-", "Go1-only, all ep."),
        ("same", "late"): (COLORS["same"], "--", f"Go1-only, ep≥{LATE_START + 1}"),
        ("loo", "all"): (COLORS["loo"], "-", "LOO, all ep."),
        ("loo", "late"): (COLORS["loo"], "--", f"LOO, ep≥{LATE_START + 1}"),
    }
    sources = {
        ("expert", "all"): all_expert,
        ("expert", "late"): late_expert,
        ("same", "all"): all_same,
        ("same", "late"): late_same,
        ("loo", "all"): all_loo,
        ("loo", "late"): late_loo,
    }
    draw_order = (
        ("expert", "all"),
        ("expert", "late"),
        ("same", "all"),
        ("same", "late"),
        ("loo", "all"),
        ("loo", "late"),
    )

    with plt.rc_context(
        {
            "font.size": 15,
            "axes.labelsize": 17,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 10,
            "axes.linewidth": 1.3,
        }
    ):
        fig, (ax_c, ax_r) = plt.subplots(2, 1, figsize=(10.5, 8.8), sharex=True)
        for key in draw_order:
            src = sources[key]
            color, ls, label = styles[key]
            xs = [s for s in scales if s in src]
            if not xs:
                continue
            xp = np.array([pos[s] for s in xs], dtype=float)
            c_m = np.array([src[s][0] for s in xs])
            c_s = np.array([src[s][1] for s in xs])
            r_m = np.array([src[s][2] for s in xs])
            r_s = np.array([src[s][3] for s in xs])
            ns = [src[s][4] for s in xs]
            full = f"{label} ({seed_label(ns)})"
            ax_c.plot(xp, c_m, "o", ls=ls, color=color, label=full, lw=2.4, ms=5, zorder=3)
            ax_c.fill_between(xp, c_m - c_s, c_m + c_s, color=color, alpha=0.10, lw=0)
            ax_r.plot(xp, r_m, "o", ls=ls, color=color, label=full, lw=2.4, ms=5, zorder=3)
            ax_r.fill_between(xp, r_m - r_s, r_m + r_s, color=color, alpha=0.10, lw=0)

        for ax in (ax_c, ax_r):
            if 1.0 in pos:
                ax.axvline(pos[1.0], color="black", lw=1.2, ls="--", alpha=0.45)
            ax.grid(True, alpha=0.3)
            ax.tick_params(width=1.2, length=5)
        ax_c.set_ylim(-5, 105)
        ax_c.set_ylabel("Success rate [%]\n(no fall in 1000 steps)")
        ax_r.set_ylabel("Episode return")
        tick_idx = set(tick_label_indices(len(scales), base, step=3))
        ax_r.set_xticks(range(len(scales)))
        ax_r.set_xticklabels([f"{scales[i]:g}" if i in tick_idx else "" for i in range(len(scales))])
        ax_r.set_xlabel(AXIS_XLABEL[axis])
        fig.subplots_adjust(left=0.14, right=0.99, top=0.99, bottom=0.18, hspace=0.12)
        handles, labels = ax_c.get_legend_handles_labels()
        axes_mid = 0.5 * (0.14 + 0.99)
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=3,
            frameon=False,
            bbox_to_anchor=(axes_mid, 0.08),
            handlelength=2.2,
            columnspacing=1.0,
            handletextpad=0.4,
        )
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160)
        plt.close(fig)
    return out


def plot_episode_curves(axis: str, out: Path) -> Path:
    """Per episode index: Expert / Go1-only / LOO at selected scales."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scales = SUPPLEMENT_SCALES[axis]
    n = len(scales)
    with plt.rc_context(
        {
            "font.size": 13,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 10,
            "axes.linewidth": 1.2,
        }
    ):
        fig, axes = plt.subplots(2, n, figsize=(2.55 * n + 1.2, 6.4), sharex=True, sharey="row")
        if n == 1:
            axes = np.asarray(axes).reshape(2, 1)
        for j, scale in enumerate(scales):
            ax_c = axes[0, j]
            ax_r = axes[1, j]
            for policy in ("expert", "same", "loo"):
                got = completion_by_episode_index(policy, axis, scale)
                if got is None:
                    continue
                comp, rew, _n_traj = got
                root = resolve_policy_root(policy, axis)
                n_seeds = len(point_dirs(root, scale)) or len(
                    point_dirs(nominal_fallback_root(policy), 1.0)
                    if abs(scale - 1.0) < 1e-12
                    else []
                )
                xs = np.arange(1, MAX_EPISODES + 1)
                label = f"{LABELS[policy]} ({n_seeds} Seeds)"
                ax_c.plot(xs, comp, "o-", color=COLORS[policy], lw=2.0, ms=4, label=label)
                ax_r.plot(xs, rew, "o-", color=COLORS[policy], lw=2.0, ms=4, label=label)
            ax_c.axvline(LATE_START + 0.5, color="0.5", ls=":", lw=1.0, alpha=0.7)
            ax_r.axvline(LATE_START + 0.5, color="0.5", ls=":", lw=1.0, alpha=0.7)
            ax_c.set_title(f"×{scale:g}", fontsize=13)
            ax_c.set_ylim(-5, 105)
            ax_c.grid(True, alpha=0.3)
            ax_r.grid(True, alpha=0.3)
            ax_r.set_xticks(range(1, MAX_EPISODES + 1, 2))
            ax_r.set_xlabel("Episode index")
        axes[0, 0].set_ylabel("Success rate [%]")
        axes[1, 0].set_ylabel("Episode return")
        handles, labels = axes[0, -1].get_legend_handles_labels()
        if not handles:
            handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.subplots_adjust(left=0.08, right=0.99, top=0.90, bottom=0.16, wspace=0.18, hspace=0.18)
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=3,
            frameon=False,
            bbox_to_anchor=(0.5, 0.06),
        )
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160)
        plt.close(fig)
    return out


def write_tables(
    all_rows: Dict[str, List[dict]],
    late_notes: Dict[str, List[dict]],
) -> Path:
    path = FIG_DIR / "go1_three_policy_summary_tables.md"
    lines = [
        "# Go1 three-policy summary (Expert PPO / Go1-only Vintix / LOO Vintix)",
        "",
        "Success % and episode return = mean±std over seeds (all 10 episodes / env unless noted).",
        "Go1-only size & size_density at **1.0×** reuse mass-axis nominal runs (same physical body).",
        f"Late window = episode index ≥ {LATE_START + 1} (0-based start {LATE_START}).",
        "",
    ]
    for axis in AXES:
        lines.append(f"## {axis} (all episodes)")
        lines.append("")
        lines.append("| Scale | Expert success | Go1-only success | LOO success | Expert return | Go1-only return | LOO return |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for r in all_rows[axis]:
            bold = abs(r["scale"] - 1.0) < 1e-12
            sc = f"**{r['scale']:g}**" if bold else f"{r['scale']:g}"
            lines.append(
                f"| {sc} | {r['expert_c']} | {r['same_c']} | {r['loo_c']} | "
                f"{r['expert_r']} | {r['same_r']} | {r['loo_r']} |"
            )
        lines.append("")
        lines.append(f"## {axis} (late episodes only; all / late)")
        lines.append("")
        lines.append(
            "| Scale | Expert success | Go1-only success | LOO success | "
            "Expert return | Go1-only return | LOO return |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for r in late_notes[axis]:
            bold = abs(r["scale"] - 1.0) < 1e-12
            sc = f"**{r['scale']:g}**" if bold else f"{r['scale']:g}"
            lines.append(
                f"| {sc} | {r['expert_c']} | {r['same_c']} | {r['loo_c']} | "
                f"{r['expert_r']} | {r['same_r']} | {r['loo_r']} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")
    return path


def fmt_pair(all_t: Optional[Tuple], late_t: Optional[Tuple], kind: str) -> str:
    def one(t: Optional[Tuple], idx: int) -> str:
        if t is None:
            return "—"
        return f"{t[idx]:.1f}±{t[idx + 1]:.1f}"

    a = one(all_t, 0 if kind == "c" else 2)
    b = one(late_t, 0 if kind == "c" else 2)
    return f"{a} / {b}"


def fmt_one(t: Optional[Tuple], kind: str) -> str:
    if t is None:
        return "—"
    i = 0 if kind == "c" else 2
    return f"{t[i]:.1f}±{t[i + 1]:.1f}"


def summary_rows_axis(
    same: Dict[float, Tuple[float, float, float, float, int]],
    loo: Dict[float, Tuple[float, float, float, float, int]],
    expert: Dict[float, Tuple[float, float, float, float, int]],
) -> List[dict]:
    scales = sorted(set(same) | set(loo) | set(expert))
    keep = [s for s in scales if 0.5 - 1e-9 <= s <= 1.3 + 1e-9]
    rows = []
    for s in keep:
        rows.append(
            {
                "scale": s,
                "expert_c": fmt_one(expert.get(s), "c"),
                "same_c": fmt_one(same.get(s), "c"),
                "loo_c": fmt_one(loo.get(s), "c"),
                "expert_r": fmt_one(expert.get(s), "r"),
                "same_r": fmt_one(same.get(s), "r"),
                "loo_r": fmt_one(loo.get(s), "r"),
            }
        )
    return rows


def late_rows_axis(
    all_expert: Dict[float, Tuple[float, float, float, float, int]],
    late_expert: Dict[float, Tuple[float, float, float, float, int]],
    all_same: Dict[float, Tuple[float, float, float, float, int]],
    late_same: Dict[float, Tuple[float, float, float, float, int]],
    all_loo: Dict[float, Tuple[float, float, float, float, int]],
    late_loo: Dict[float, Tuple[float, float, float, float, int]],
) -> List[dict]:
    scales = sorted(
        set(all_expert)
        | set(late_expert)
        | set(all_same)
        | set(late_same)
        | set(all_loo)
        | set(late_loo)
    )
    keep = [s for s in scales if 0.5 - 1e-9 <= s <= 1.3 + 1e-9]
    rows = []
    for s in keep:
        rows.append(
            {
                "scale": s,
                "expert_c": fmt_pair(all_expert.get(s), late_expert.get(s), "c"),
                "same_c": fmt_pair(all_same.get(s), late_same.get(s), "c"),
                "loo_c": fmt_pair(all_loo.get(s), late_loo.get(s), "c"),
                "expert_r": fmt_pair(all_expert.get(s), late_expert.get(s), "r"),
                "same_r": fmt_pair(all_same.get(s), late_same.get(s), "r"),
                "loo_r": fmt_pair(all_loo.get(s), late_loo.get(s), "r"),
            }
        )
    return rows


def main() -> None:
    csv_bundle = collect_loo_expert_csv()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: Dict[str, List[dict]] = {}
    late_notes: Dict[str, List[dict]] = {}

    for axis in AXES:
        same_all = aggregate(collect_seed_series("same", axis, 0, MAX_EPISODES))
        same_late = aggregate(collect_seed_series("same", axis, LATE_START, MAX_EPISODES))
        loo_all_ep = aggregate(collect_seed_series("loo", axis, 0, MAX_EPISODES))
        loo_late = aggregate(collect_seed_series("loo", axis, LATE_START, MAX_EPISODES))
        expert_all = aggregate(collect_seed_series("expert", axis, 0, MAX_EPISODES))
        expert_late = aggregate(collect_seed_series("expert", axis, LATE_START, MAX_EPISODES))

        loo_all = merge_prefers_episodes(loo_all_ep, dict(csv_bundle["loo"].get(axis, {})))
        expert = merge_prefers_episodes(expert_all, dict(csv_bundle["expert"].get(axis, {})))

        main_out = FIG_DIR / f"go1_{axis}_expert_same_loo_completion_return_mean_std.png"
        plot_main(axis, same_all, loo_all, expert, main_out)
        print("wrote", main_out)

        late_out = FIG_DIR / f"go1_{axis}_vintix_all_vs_late_completion_return_mean_std.png"
        plot_late_overlay(
            axis,
            expert_all,
            expert_late,
            same_all,
            same_late,
            loo_all_ep or loo_all,
            loo_late,
            late_out,
        )
        print("wrote", late_out)

        ep_out = FIG_DIR / f"go1_{axis}_vintix_completion_return_by_episode.png"
        plot_episode_curves(axis, ep_out)
        print("wrote", ep_out)

        all_rows[axis] = summary_rows_axis(same_all, loo_all, expert)
        late_notes[axis] = late_rows_axis(
            expert_all, expert_late, same_all, same_late, loo_all_ep, loo_late
        )

    table = write_tables(all_rows, late_notes)
    print("wrote", table)


if __name__ == "__main__":
    main()
