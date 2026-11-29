#!/usr/bin/env python3
"""C2: Episode return vs collection order in AD H5 (CPU).

Splits concatenated trajectories on step_num==0, sums reward per episode,
plots return (and rolling mean±std) against episode index.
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
ROLL_WIN = 200  # episodes for rolling mean/std


def _chunk_key(name: str) -> int:
    return int(name.split("-")[0])


def episode_returns(path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Return (returns, lengths, meta) in file order (vectorized per chunk)."""
    step_parts: List[np.ndarray] = []
    rew_parts: List[np.ndarray] = []
    n_chunks = 0

    with h5py.File(path, "r") as f:
        keys = sorted(f.keys(), key=_chunk_key)
        n_chunks = len(keys)
        for k in keys:
            step_parts.append(np.asarray(f[k]["step_num"]))
            rew_parts.append(np.asarray(f[k]["reward"], dtype=np.float64))

    step = np.concatenate(step_parts, axis=0)
    rew = np.concatenate(rew_parts, axis=0)
    n_steps = int(rew.shape[0])
    starts = np.flatnonzero(step == 0)
    if starts.size == 0:
        empty = np.asarray([], dtype=np.float64)
        meta = {
            "path": str(path),
            "n_chunks": n_chunks,
            "n_steps": n_steps,
            "n_episodes": 0,
            "return_min": None,
            "return_max": None,
            "return_mean": None,
            "return_std": None,
            "length_mean": None,
            "length_median": None,
            "length_p90": None,
            "frac_fullish_ge900": None,
        }
        return empty, empty.astype(np.int32), meta

    # drop orphan prefix before first reset
    ends = np.concatenate([starts[1:], np.asarray([n_steps], dtype=starts.dtype)])
    lengths = (ends - starts).astype(np.int32)
    # cumulative sum of rewards → episode sums via ends-starts
    c = np.cumsum(rew)
    # sum[start:end] = c[end-1] - (c[start-1] if start>0 else 0)
    end_m1 = ends - 1
    start_m1 = starts - 1
    c_end = c[end_m1]
    c_before = np.where(starts > 0, c[start_m1], 0.0)
    ret = (c_end - c_before).astype(np.float64)
    leng = lengths

    meta = {
        "path": str(path),
        "n_chunks": n_chunks,
        "n_steps": n_steps,
        "n_episodes": int(ret.shape[0]),
        "return_min": float(ret.min()) if ret.size else None,
        "return_max": float(ret.max()) if ret.size else None,
        "return_mean": float(ret.mean()) if ret.size else None,
        "return_std": float(ret.std()) if ret.size else None,
        "length_mean": float(leng.mean()) if leng.size else None,
        "length_median": float(np.median(leng)) if leng.size else None,
        "length_p90": float(np.percentile(leng, 90)) if leng.size else None,
        "frac_fullish_ge900": float(np.mean(leng >= 900)) if leng.size else None,
    }
    return ret, leng, meta


def rolling_mean_std(x: np.ndarray, win: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if x.size == 0:
        z = np.asarray([], dtype=np.float64)
        return z, z, z
    w = min(win, max(1, x.size // 20), x.size)
    # cumulative sum for O(n) rolling
    c = np.cumsum(np.insert(x, 0, 0.0))
    c2 = np.cumsum(np.insert(x * x, 0, 0.0))
    idx = np.arange(x.size)
    left = np.maximum(0, idx + 1 - w)
    right = idx + 1
    n = (right - left).astype(np.float64)
    s = c[right] - c[left]
    s2 = c2[right] - c2[left]
    mean = s / n
    var = np.maximum(s2 / n - mean * mean, 0.0)
    std = np.sqrt(var)
    return mean, std, np.asarray([w], dtype=np.int32)


def early_late_stats(ret: np.ndarray, leng: np.ndarray, frac: float = 0.1) -> Dict[str, Any]:
    n = ret.shape[0]
    if n < 20:
        return {"n": n, "note": "too few episodes"}
    k = max(10, int(n * frac))
    e_ret, l_ret = ret[:k], ret[-k:]
    e_len, l_len = leng[:k], leng[-k:]
    return {
        "k": k,
        "early_return_mean": float(e_ret.mean()),
        "early_return_std": float(e_ret.std()),
        "late_return_mean": float(l_ret.mean()),
        "late_return_std": float(l_ret.std()),
        "delta_return_mean": float(l_ret.mean() - e_ret.mean()),
        "early_length_mean": float(e_len.mean()),
        "late_length_mean": float(l_len.mean()),
        "delta_length_mean": float(l_len.mean() - e_len.mean()),
        "early_frac_ge900": float(np.mean(e_len >= 900)),
        "late_frac_ge900": float(np.mean(l_len >= 900)),
    }


def plot_return_over_history(
    series: Dict[str, Tuple[np.ndarray, np.ndarray]],
    out: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), sharex=False)
    axes = axes.ravel()
    for ax, robot in zip(axes, ROBOT_ORDER):
        ret, _leng = series[robot]
        color = ROBOT_COLORS[robot]
        n = ret.shape[0]
        x = np.arange(n)
        # thin subsample of raw for scatter readability
        step = max(1, n // 2500)
        ax.scatter(
            x[::step],
            ret[::step],
            s=4,
            alpha=0.18,
            c=color,
            linewidths=0,
            zorder=1,
        )
        mean, std, warr = rolling_mean_std(ret, ROLL_WIN)
        w = int(warr[0]) if warr.size else ROLL_WIN
        ax.plot(x, mean, color=color, lw=2.2, zorder=3, label=f"roll mean (w={w})")
        ax.fill_between(
            x,
            mean - std,
            mean + std,
            color=color,
            alpha=0.25,
            linewidth=0,
            zorder=2,
            label="roll ±1 std",
        )
        ax.set_ylabel("Episode return", fontsize=15)
        ax.set_xlabel("Episode index (collection order)", fontsize=14)
        ax.tick_params(labelsize=13)
        ax.text(
            0.02,
            0.95,
            ROBOT_LABELS[robot],
            transform=ax.transAxes,
            fontsize=14,
            va="top",
            ha="left",
            fontweight="bold",
        )
        # mark start at 0
        ax.axhline(0.0, color="#888888", lw=0.8, ls="--", zorder=0)
    # shared legend under figure
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=12,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.97, bottom=0.10, hspace=0.32, wspace=0.28)
    fig.savefig(out, dpi=155)
    plt.close(fig)


def plot_length_over_history(
    series: Dict[str, Tuple[np.ndarray, np.ndarray]],
    out: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))
    axes = axes.ravel()
    for ax, robot in zip(axes, ROBOT_ORDER):
        _ret, leng = series[robot]
        color = ROBOT_COLORS[robot]
        n = leng.shape[0]
        x = np.arange(n)
        step = max(1, n // 2500)
        ax.scatter(
            x[::step],
            leng[::step],
            s=4,
            alpha=0.18,
            c=color,
            linewidths=0,
            zorder=1,
        )
        mean, std, warr = rolling_mean_std(leng.astype(np.float64), ROLL_WIN)
        w = int(warr[0]) if warr.size else ROLL_WIN
        ax.plot(x, mean, color=color, lw=2.2, zorder=3)
        ax.fill_between(
            x, mean - std, mean + std, color=color, alpha=0.25, linewidth=0, zorder=2
        )
        ax.set_ylabel("Episode length [steps]", fontsize=15)
        ax.set_xlabel("Episode index (collection order)", fontsize=14)
        ax.tick_params(labelsize=13)
        ax.text(
            0.02,
            0.95,
            ROBOT_LABELS[robot],
            transform=ax.transAxes,
            fontsize=14,
            va="top",
            ha="left",
            fontweight="bold",
        )
        ax.axhline(1000, color="#888888", lw=0.8, ls="--", zorder=0)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.97, bottom=0.08, hspace=0.32, wspace=0.28)
    fig.savefig(out, dpi=155)
    plt.close(fig)


def plot_overlay_rolling(
    series: Dict[str, Tuple[np.ndarray, np.ndarray]],
    out: Path,
) -> None:
    """Single-axis overlay of rolling mean returns (normalized episode index 0–1)."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for robot in ROBOT_ORDER:
        ret, _ = series[robot]
        n = ret.shape[0]
        if n == 0:
            continue
        mean, std, _ = rolling_mean_std(ret, ROLL_WIN)
        x = np.linspace(0.0, 1.0, n)
        color = ROBOT_COLORS[robot]
        ax.plot(x, mean, color=color, lw=2.4, label=ROBOT_LABELS[robot])
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)
    ax.set_xlabel("Episode fraction (0=start, 1=end)", fontsize=16)
    ax.set_ylabel("Episode return (rolling mean)", fontsize=16)
    ax.tick_params(labelsize=14)
    ax.axhline(0.0, color="#888888", lw=0.8, ls="--")
    # ensure 0 and 1 labeled
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(
        fontsize=12,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.22),
    )
    fig.subplots_adjust(left=0.13, right=0.97, top=0.96, bottom=0.22)
    fig.savefig(out, dpi=155)
    plt.close(fig)


def write_table(rows: List[Dict[str, Any]], path_csv: Path, path_md: Path) -> None:
    fields = [
        "robot",
        "n_episodes",
        "n_steps",
        "return_mean",
        "return_std",
        "early_return_mean",
        "late_return_mean",
        "delta_return_mean",
        "early_length_mean",
        "late_length_mean",
        "early_frac_ge900",
        "late_frac_ge900",
    ]
    with path_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    lines = [
        "# Episode return early vs late (AD H5, env_0000)",
        "",
        "Episode = contiguous segment between `step_num==0` resets. "
        "Early/late = first/last 10% of episodes (min 10).",
        "",
        "| robot | n_ep | return mean±std | early→late return | Δ return | early→late len | frac≥900 early→late |",
        "|-------|------|-----------------|-------------------|----------|----------------|---------------------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['robot']} | {r['n_episodes']} | "
            f"{r['return_mean']:.1f}±{r['return_std']:.1f} | "
            f"{r['early_return_mean']:.1f}→{r['late_return_mean']:.1f} | "
            f"**{r['delta_return_mean']:+.1f}** | "
            f"{r['early_length_mean']:.0f}→{r['late_length_mean']:.0f} | "
            f"{r['early_frac_ge900']:.2f}→{r['late_frac_ge900']:.2f} |"
        )
    path_md.write_text("\n".join(lines) + "\n")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    series: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    metas: Dict[str, Any] = {}
    table_rows: List[Dict[str, Any]] = []

    for robot in ROBOT_ORDER:
        path = ROBOT_H5[robot]
        print(f"loading {robot} from {path} …", flush=True)
        ret, leng, meta = episode_returns(path)
        el = early_late_stats(ret, leng)
        series[robot] = (ret, leng)
        metas[robot] = {"meta": meta, "early_late": el}
        print(
            f"  n_ep={meta['n_episodes']} return_mean={meta['return_mean']:.2f} "
            f"Δ={el.get('delta_return_mean', float('nan')):+.2f}",
            flush=True,
        )
        row = {
            "robot": robot,
            "n_episodes": meta["n_episodes"],
            "n_steps": meta["n_steps"],
            "return_mean": meta["return_mean"],
            "return_std": meta["return_std"],
            **{k: el.get(k) for k in [
                "early_return_mean",
                "late_return_mean",
                "delta_return_mean",
                "early_length_mean",
                "late_length_mean",
                "early_frac_ge900",
                "late_frac_ge900",
            ]},
        }
        table_rows.append(row)

    fig_ret = FIG / "reward_over_history_episode_return.png"
    fig_len = FIG / "reward_over_history_episode_length.png"
    fig_ov = FIG / "reward_over_history_rolling_overlay.png"
    plot_return_over_history(series, fig_ret)
    plot_length_over_history(series, fig_len)
    plot_overlay_rolling(series, fig_ov)

    write_table(
        table_rows,
        TAB / "reward_over_history.csv",
        TAB / "reward_over_history.md",
    )

    out = {
        "roll_win_target": ROLL_WIN,
        "robots": metas,
        "figures": [str(fig_ret), str(fig_len), str(fig_ov)],
        "tables": [
            str(TAB / "reward_over_history.csv"),
            str(TAB / "reward_over_history.md"),
        ],
        "definition": (
            "Episode return = sum of per-step reward between step_num==0 resets. "
            "Order = H5 chunk start index then within-chunk time (PPO collection order). "
            "env_0000 only (one parallel env)."
        ),
    }
    (RES / "c2_reward_over_history.json").write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", RES / "c2_reward_over_history.json")
    print("figures:", fig_ret.name, fig_len.name, fig_ov.name)


if __name__ == "__main__":
    main()
