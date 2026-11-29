#!/usr/bin/env python3
"""A4: Per-joint histograms of dof_pos / dof_vel / action, overlaid by robot.

Does not modify training code. Reads existing AD/PPO history H5 under vintix_go2/data/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DATA = REPO / "vintix_go2" / "data"
FIG = ROOT / "figures"
RES = ROOT / "results"

JOINT_NAMES = [
    "FL_hip",
    "FL_thigh",
    "FL_calf",
    "FR_hip",
    "FR_thigh",
    "FR_calf",
    "RL_hip",
    "RL_thigh",
    "RL_calf",
    "RR_hip",
    "RR_thigh",
    "RR_calf",
]

ROBOT_H5 = {
    "go1": DATA / "go1_trajectories" / "trajectories_env_0000.h5",
    "go2": DATA / "go2_trajectories" / "data_1M" / "trajectories_env_0000.h5",
    "a1": DATA / "a1_trajectories" / "trajectories_env_0000.h5",
    "minicheetah": DATA / "minicheetah_trajectories" / "trajectories_env_0000.h5",
}

# Colors distinct for print / Notion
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

# Matches train.py obs_scales (all four robots).
OBS_SCALE_DOF_POS = 1.0
OBS_SCALE_DOF_VEL = 0.05

N_LAST_CHUNKS = 2
MAX_STEPS = 80_000
# Subsample for histogram plotting (keep stats on full load).
PLOT_MAX = 40_000


def _chunk_sort_key(name: str) -> int:
    return int(name.split("-")[0])


def _load_late(path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    with h5py.File(path, "r") as f:
        keys = sorted(f.keys(), key=_chunk_sort_key)
        use = keys[-N_LAST_CHUNKS:]
        obs_parts: List[np.ndarray] = []
        act_parts: List[np.ndarray] = []
        for k in use:
            obs = np.asarray(f[k]["proprio_observation"], dtype=np.float64)
            act = np.asarray(f[k]["action"], dtype=np.float64)
            # obs has T+1 rows vs action T; align to action length (drop first obs).
            if obs.shape[0] == act.shape[0] + 1:
                obs = obs[1:]
            n = min(obs.shape[0], act.shape[0])
            obs_parts.append(obs[:n])
            act_parts.append(act[:n])
        obs = np.concatenate(obs_parts, axis=0)
        act = np.concatenate(act_parts, axis=0)
        if obs.shape[0] > MAX_STEPS:
            obs = obs[-MAX_STEPS:]
            act = act[-MAX_STEPS:]
        meta = {
            "path": str(path),
            "chunks": use,
            "n_steps": int(act.shape[0]),
            "obs_dim": int(obs.shape[-1]),
            "action_dim": int(act.shape[-1]),
        }
    return obs, act, meta


def _extract_joint_series(obs: np.ndarray, act: np.ndarray) -> Dict[str, np.ndarray]:
    """Return physical-ish units used for histograms."""
    dim = obs.shape[-1]
    if dim < 33:
        raise ValueError(f"unexpected obs dim {dim}")
    # Layout (A2): 0:3 ang, 3:6 grav, 6:9 cmd, 9:21 dof_pos, 21:33 dof_vel, [33:45 actions]
    dof_pos = obs[:, 9:21] / OBS_SCALE_DOF_POS  # rad (offset from default)
    dof_vel = obs[:, 21:33] / OBS_SCALE_DOF_VEL  # rad/s (unscale policy obs)
    return {
        "dof_pos_offset_rad": dof_pos,
        "dof_vel_rad_s": dof_vel,
        "action_raw": act,
        "action_offset_rad": act * 0.25,
    }


def _stats(arr: np.ndarray) -> Dict[str, float]:
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p05": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
    }


def _plot_grid(
    series_by_robot: Dict[str, np.ndarray],
    *,
    out_path: Path,
    xlabel: str,
    bins: int = 60,
) -> None:
    """12-panel (3x4) overlaid histograms. No figure title (figure-style)."""
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 9.5), sharex=False, sharey=False)
    axes_flat = axes.ravel()

    # Shared x-range per joint across robots for fair overlay.
    for j in range(12):
        ax = axes_flat[j]
        vals = [series_by_robot[r][:, j] for r in ROBOT_H5]
        lo = min(float(np.percentile(v, 1)) for v in vals)
        hi = max(float(np.percentile(v, 99)) for v in vals)
        if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-6:
            lo, hi = -1.0, 1.0
        pad = 0.05 * (hi - lo)
        edges = np.linspace(lo - pad, hi + pad, bins + 1)
        for robot, arr in series_by_robot.items():
            sample = arr[:, j]
            if sample.shape[0] > PLOT_MAX:
                sample = sample[-PLOT_MAX:]
            ax.hist(
                sample,
                bins=edges,
                density=True,
                histtype="step",
                linewidth=1.8,
                color=ROBOT_COLORS[robot],
                label=ROBOT_LABELS[robot],
                alpha=0.95,
            )
        ax.set_title(JOINT_NAMES[j], fontsize=13, pad=4)
        ax.tick_params(labelsize=12)
        ax.grid(True, alpha=0.25, linewidth=0.6)
        if j // 4 == 2:
            ax.set_xlabel(xlabel, fontsize=14)
        if j % 4 == 0:
            ax.set_ylabel("Density", fontsize=14)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=13,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.10, wspace=0.28, hspace=0.38)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_role(
    series_by_robot: Dict[str, np.ndarray],
    *,
    out_path: Path,
    xlabel: str,
    bins: int = 80,
) -> None:
    """Aggregate FL/FR/RL/RR into hip / thigh / calf roles (3 panels)."""
    role_idx = {
        "hip": [0, 3, 6, 9],
        "thigh": [1, 4, 7, 10],
        "calf": [2, 5, 8, 11],
    }
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, (role, idxs) in zip(axes, role_idx.items()):
        pooled = {
            r: series_by_robot[r][:, idxs].reshape(-1) for r in ROBOT_H5
        }
        lo = min(float(np.percentile(v, 1)) for v in pooled.values())
        hi = max(float(np.percentile(v, 99)) for v in pooled.values())
        pad = 0.05 * (hi - lo + 1e-9)
        edges = np.linspace(lo - pad, hi + pad, bins + 1)
        for robot, arr in pooled.items():
            sample = arr
            if sample.shape[0] > PLOT_MAX * 4:
                rng = np.random.default_rng(0)
                sample = rng.choice(sample, size=PLOT_MAX * 4, replace=False)
            ax.hist(
                sample,
                bins=edges,
                density=True,
                histtype="step",
                linewidth=2.0,
                color=ROBOT_COLORS[robot],
                label=ROBOT_LABELS[robot],
            )
        ax.set_xlabel(f"{xlabel} ({role})", fontsize=15)
        ax.set_ylabel("Density", fontsize=15)
        ax.tick_params(labelsize=13)
        ax.grid(True, alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=13,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.22, wspace=0.28)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)

    by_robot_series: Dict[str, Dict[str, np.ndarray]] = {}
    results: Dict[str, Any] = {
        "obs_scales": {"dof_pos": OBS_SCALE_DOF_POS, "dof_vel": OBS_SCALE_DOF_VEL},
        "note": (
            "H5 proprio_observation is typically 33-d (no last-action). "
            "dof_vel unscaled by /0.05 to rad/s. action_offset = action * 0.25 [rad]."
        ),
        "robots": {},
    }

    for robot, path in ROBOT_H5.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        obs, act, meta = _load_late(path)
        series = _extract_joint_series(obs, act)
        by_robot_series[robot] = series
        per_joint: List[Dict[str, Any]] = []
        for j, name in enumerate(JOINT_NAMES):
            per_joint.append(
                {
                    "joint": name,
                    "dof_pos_offset_rad": _stats(series["dof_pos_offset_rad"][:, j]),
                    "dof_vel_rad_s": _stats(series["dof_vel_rad_s"][:, j]),
                    "action_raw": _stats(series["action_raw"][:, j]),
                    "action_offset_rad": _stats(series["action_offset_rad"][:, j]),
                }
            )
        results["robots"][robot] = {
            "meta": meta,
            "overall": {
                k: _stats(v) for k, v in series.items()
            },
            "per_joint": per_joint,
        }
        print(f"{robot}: steps={meta['n_steps']} obs_dim={meta['obs_dim']}")

    # Main figures (12 joints).
    _plot_grid(
        {r: by_robot_series[r]["dof_pos_offset_rad"] for r in ROBOT_H5},
        out_path=FIG / "joint_dof_pos_offset_hist.png",
        xlabel="dof pos offset [rad]",
    )
    _plot_grid(
        {r: by_robot_series[r]["dof_vel_rad_s"] for r in ROBOT_H5},
        out_path=FIG / "joint_dof_vel_hist.png",
        xlabel="dof vel [rad/s]",
    )
    _plot_grid(
        {r: by_robot_series[r]["action_offset_rad"] for r in ROBOT_H5},
        out_path=FIG / "joint_action_offset_hist.png",
        xlabel="action offset [rad] (= raw * 0.25)",
    )
    # Role summary (Notion-friendly).
    _plot_role(
        {r: by_robot_series[r]["dof_pos_offset_rad"] for r in ROBOT_H5},
        out_path=FIG / "joint_role_dof_pos_offset_hist.png",
        xlabel="dof pos offset [rad]",
    )
    _plot_role(
        {r: by_robot_series[r]["action_offset_rad"] for r in ROBOT_H5},
        out_path=FIG / "joint_role_action_offset_hist.png",
        xlabel="action offset [rad]",
    )

    out_json = RES / "a4_joint_histograms.json"
    out_json.write_text(json.dumps(results, indent=2))
    print("wrote", out_json)
    for p in sorted(FIG.glob("joint_*.png")):
        print("fig", p.name, p.stat().st_size)


if __name__ == "__main__":
    main()
