#!/usr/bin/env python3
"""C3: Per-robot reward scale comparison in AD H5 (CPU).

Compares raw per-step reward distributions and metadata (reward_mean /
reward_std / reward_scale) across Go1 / Go2 / A1 / MiniCheetah.
Also reports z-scored rewards using each file's metadata stats.
Does not modify training code.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DATA = REPO / "vintix_go2" / "data"
FIG = ROOT / "figures"
RES = ROOT / "results"
TAB = ROOT / "tables"

ROBOT_H5 = {
    "go1": DATA / "go1_trajectories" / "trajectories_env_0000.h5",
    "go2": DATA / "go2_trajectories" / "data_1M" / "trajectories_env_0000.h5",
    "a1": DATA / "a1_trajectories" / "trajectories_env_0000.h5",
    "minicheetah": DATA / "minicheetah_trajectories" / "trajectories_env_0000.h5",
}
ROBOT_META = {
    "go1": DATA / "go1_trajectories" / "trajectories_env_0000.json",
    "go2": DATA / "go2_trajectories" / "data_1M" / "trajectories_env_0000.json",
    "a1": DATA / "a1_trajectories" / "trajectories_env_0000.json",
    "minicheetah": DATA / "minicheetah_trajectories" / "trajectories_env_0000.json",
}
ROBOT_ORDER = ["go1", "go2", "a1", "minicheetah"]
ROBOT_COLORS = {
    "go1": "#1f77b4",
    "go2": "#ff7f0e",
    "a1": "#2ca02c",
    "minicheetah": "#d62728",
}
ROBOT_LABELS = {
    "go1": "Go1",
    "go2": "Go2",
    "a1": "A1",
    "minicheetah": "MiniCheetah",
}


def _chunk_key(name: str) -> int:
    return int(name.split("-")[0])


def load_rewards(path: Path) -> np.ndarray:
    parts: List[np.ndarray] = []
    with h5py.File(path, "r") as f:
        for k in sorted(f.keys(), key=_chunk_key):
            parts.append(np.asarray(f[k]["reward"], dtype=np.float64))
    return np.concatenate(parts, axis=0)


def load_meta(path: Path) -> Dict[str, Any]:
    d = json.loads(path.read_text())
    return {
        "reward_mean": float(d.get("reward_mean", float("nan"))),
        "reward_std": float(d.get("reward_std", float("nan"))),
        "reward_scale": float(d.get("reward_scale", float("nan"))),
        "task_name": d.get("task_name"),
        "path": str(path),
    }


def summarize(rew: np.ndarray, meta: Dict[str, Any]) -> Dict[str, Any]:
    qs = np.percentile(rew, [1, 5, 50, 95, 99])
    mean = float(rew.mean())
    std = float(rew.std())
    # z-score with metadata (what AD training uses if it normalizes by stored stats)
    m = meta["reward_mean"]
    s = max(meta["reward_std"], 1e-8)
    z = (rew - m) / s
    z_qs = np.percentile(z, [1, 5, 50, 95, 99])
    return {
        "n_steps": int(rew.shape[0]),
        "raw_min": float(rew.min()),
        "raw_max": float(rew.max()),
        "raw_mean": mean,
        "raw_std": std,
        "raw_p01": float(qs[0]),
        "raw_p05": float(qs[1]),
        "raw_p50": float(qs[2]),
        "raw_p95": float(qs[3]),
        "raw_p99": float(qs[4]),
        "meta_reward_mean": meta["reward_mean"],
        "meta_reward_std": meta["reward_std"],
        "meta_reward_scale": meta["reward_scale"],
        "meta_task_name": meta["task_name"],
        "z_mean": float(z.mean()),
        "z_std": float(z.std()),
        "z_p01": float(z_qs[0]),
        "z_p05": float(z_qs[1]),
        "z_p50": float(z_qs[2]),
        "z_p95": float(z_qs[3]),
        "z_p99": float(z_qs[4]),
        "mean_vs_go1_ratio": None,  # filled later
        "std_vs_go1_ratio": None,
    }


def plot_hist_overlay(
    series: Dict[str, np.ndarray],
    out: Path,
    *,
    xlabel: str,
    xlim: Tuple[float, float] | None = None,
    bins: int = 80,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    # shared bin edges
    all_v = np.concatenate([series[r] for r in ROBOT_ORDER if series[r].size])
    if xlim is None:
        lo, hi = np.percentile(all_v, [0.5, 99.5])
    else:
        lo, hi = xlim
    edges = np.linspace(lo, hi, bins + 1)
    for robot in ROBOT_ORDER:
        v = series[robot]
        if v.size == 0:
            continue
        # density so areas comparable despite equal n_steps
        hist, _ = np.histogram(v, bins=edges, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax.plot(
            centers,
            hist,
            color=ROBOT_COLORS[robot],
            lw=2.2,
            label=ROBOT_LABELS[robot],
        )
        ax.fill_between(centers, 0, hist, color=ROBOT_COLORS[robot], alpha=0.12, linewidth=0)
    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel("Density", fontsize=16)
    ax.tick_params(labelsize=14)
    ax.axvline(0.0, color="#888888", lw=0.8, ls="--")
    ax.legend(
        fontsize=12,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.22),
    )
    fig.subplots_adjust(left=0.12, right=0.97, top=0.96, bottom=0.22)
    fig.savefig(out, dpi=155)
    plt.close(fig)


def plot_mean_std_bars(rows: List[Dict[str, Any]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    x = np.arange(len(ROBOT_ORDER))
    means = [next(r["raw_mean"] for r in rows if r["robot"] == rob) for rob in ROBOT_ORDER]
    stds = [next(r["raw_std"] for r in rows if r["robot"] == rob) for rob in ROBOT_ORDER]
    colors = [ROBOT_COLORS[r] for r in ROBOT_ORDER]
    ax.bar(x, means, color=colors, width=0.55, zorder=2)
    # mean ± std as fill_between-style: vertical band via error-like but figure-style prefers band;
    # for categorical bars use fill_between around mean with std
    for xi, m, s, c in zip(x, means, stds, colors):
        ax.fill_between(
            [xi - 0.28, xi + 0.28],
            [m - s, m - s],
            [m + s, m + s],
            color=c,
            alpha=0.22,
            linewidth=0,
            zorder=1,
        )
    ax.axhline(0.0, color="#888888", lw=0.8, ls="--", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([ROBOT_LABELS[r] for r in ROBOT_ORDER], fontsize=14)
    ax.set_ylabel("Per-step reward mean ± std", fontsize=16)
    ax.tick_params(axis="y", labelsize=14)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.96, bottom=0.14)
    fig.savefig(out, dpi=155)
    plt.close(fig)


def write_table(rows: List[Dict[str, Any]], path_csv: Path, path_md: Path) -> None:
    fields = [
        "robot",
        "n_steps",
        "raw_mean",
        "raw_std",
        "raw_p05",
        "raw_p50",
        "raw_p95",
        "raw_min",
        "raw_max",
        "meta_reward_mean",
        "meta_reward_std",
        "meta_reward_scale",
        "mean_vs_go1_ratio",
        "std_vs_go1_ratio",
        "z_mean",
        "z_std",
        "z_p05",
        "z_p95",
    ]
    with path_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})

    lines = [
        "| robot | raw_mean | raw_std | p05 | p50 | p95 | meta_mean | meta_std | scale | mean/Go1 | std/Go1 | z_std |",
        "|-------|----------|---------|-----|-----|-----|-----------|----------|-------|----------|---------|-------|",
    ]
    for r in rows:
        lines.append(
            "| {robot} | {raw_mean:.5f} | {raw_std:.5f} | {raw_p05:.4f} | {raw_p50:.4f} | "
            "{raw_p95:.4f} | {meta_reward_mean:.5f} | {meta_reward_std:.5f} | "
            "{meta_reward_scale:.1f} | {mean_vs_go1_ratio:.2f} | {std_vs_go1_ratio:.2f} | "
            "{z_std:.3f} |".format(**r)
        )
    lines.append("")
    lines.append(
        "単位: 環境報酬（無次元）。`meta_*` は H5 同名 JSON（収集時の全ステップ統計）。"
        "`reward_scale` は全機 1.0。z = (r − meta_mean) / meta_std。"
    )
    path_md.write_text("\n".join(lines) + "\n")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    raw_series: Dict[str, np.ndarray] = {}
    z_series: Dict[str, np.ndarray] = {}
    rows: List[Dict[str, Any]] = []
    detail: Dict[str, Any] = {"robots": {}}

    for robot in ROBOT_ORDER:
        h5 = ROBOT_H5[robot]
        meta = load_meta(ROBOT_META[robot])
        rew = load_rewards(h5)
        stats = summarize(rew, meta)
        stats["robot"] = robot
        stats["h5"] = str(h5)
        raw_series[robot] = rew
        m, s = meta["reward_mean"], max(meta["reward_std"], 1e-8)
        z_series[robot] = (rew - m) / s
        rows.append(stats)
        detail["robots"][robot] = {
            "h5": str(h5),
            "meta": meta,
            "stats": {k: v for k, v in stats.items() if k != "robot"},
        }
        print(
            f"{robot}: n={stats['n_steps']} mean={stats['raw_mean']:.5f} "
            f"std={stats['raw_std']:.5f} meta_std={meta['reward_std']:.5f}"
        )

    go1 = next(r for r in rows if r["robot"] == "go1")
    for r in rows:
        r["mean_vs_go1_ratio"] = float(r["raw_mean"] / go1["raw_mean"]) if go1["raw_mean"] else float("nan")
        r["std_vs_go1_ratio"] = float(r["raw_std"] / go1["raw_std"]) if go1["raw_std"] else float("nan")

    stds = [r["raw_std"] for r in rows]
    means = [r["raw_mean"] for r in rows]
    detail["cross_robot"] = {
        "raw_std_max_over_min": float(max(stds) / min(stds)),
        "raw_mean_max_over_min": float(max(means) / min(means)),
        "meta_std_max_over_min": float(
            max(r["meta_reward_std"] for r in rows) / min(r["meta_reward_std"] for r in rows)
        ),
        "all_reward_scale_1": all(abs(r["meta_reward_scale"] - 1.0) < 1e-9 for r in rows),
        "note": (
            "AD configs set reward_scale=1.0 per task; dataloaders store per-file "
            "reward_mean/std. Cross-robot raw std ratio near 1 ⇒ scale mismatch "
            "is mild for multi-task mixing; z-scored distributions check residual skew."
        ),
    }
    print("cross:", detail["cross_robot"])

    fig_raw = FIG / "reward_scale_per_step_hist_overlay.png"
    fig_z = FIG / "reward_scale_zscored_hist_overlay.png"
    fig_bar = FIG / "reward_scale_mean_std_by_robot.png"
    plot_hist_overlay(
        raw_series,
        fig_raw,
        xlabel="Per-step reward (raw, env units)",
        xlim=(-0.15, 0.08),
    )
    plot_hist_overlay(
        z_series,
        fig_z,
        xlabel="Per-step reward z-score (meta mean/std)",
        xlim=(-6.0, 3.0),
    )
    plot_mean_std_bars(rows, fig_bar)

    write_table(rows, TAB / "reward_scale.csv", TAB / "reward_scale.md")
    detail["figures"] = [str(fig_raw), str(fig_z), str(fig_bar)]
    detail["tables"] = [str(TAB / "reward_scale.csv"), str(TAB / "reward_scale.md")]
    (RES / "c3_reward_scale.json").write_text(json.dumps(detail, indent=2) + "\n")
    print("wrote", RES / "c3_reward_scale.json")
    print("figures:", fig_raw.name, fig_z.name, fig_bar.name)


if __name__ == "__main__":
    main()
