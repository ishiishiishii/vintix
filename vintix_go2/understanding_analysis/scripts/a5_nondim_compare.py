#!/usr/bin/env python3
"""A5: Same joint histograms as A4 after nondimensionalization by leg length / g.

Does not modify training code. Reads existing AD/PPO history H5 and A1 specs.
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
SPECS = RES / "a1_robot_specs.json"

G = 9.81  # m/s^2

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

OBS_SCALE_DOF_POS = 1.0
OBS_SCALE_DOF_VEL = 0.05
N_LAST_CHUNKS = 2
MAX_STEPS = 80_000
PLOT_MAX = 40_000

ROLE_IDX = {
    "hip": [0, 3, 6, 9],
    "thigh": [1, 4, 7, 10],
    "calf": [2, 5, 8, 11],
}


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


def _extract(obs: np.ndarray, act: np.ndarray) -> Dict[str, np.ndarray]:
    dof_pos = obs[:, 9:21] / OBS_SCALE_DOF_POS
    dof_vel = obs[:, 21:33] / OBS_SCALE_DOF_VEL
    return {
        "dof_pos_offset_rad": dof_pos,
        "dof_vel_rad_s": dof_vel,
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


def _pairwise_mean_abs_diff(means: Dict[str, float]) -> float:
    keys = list(means.keys())
    diffs = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            diffs.append(abs(means[keys[i]] - means[keys[j]]))
    return float(np.mean(diffs)) if diffs else 0.0


def _plot_grid(
    series_by_robot: Dict[str, np.ndarray],
    *,
    out_path: Path,
    xlabel: str,
    bins: int = 60,
) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 9.5))
    axes_flat = axes.ravel()
    for j in range(12):
        ax = axes_flat[j]
        vals = [series_by_robot[r][:, j] for r in ROBOT_H5]
        lo = min(float(np.percentile(v, 1)) for v in vals)
        hi = max(float(np.percentile(v, 99)) for v in vals)
        if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-9:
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
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, (role, idxs) in zip(axes, ROLE_IDX.items()):
        pooled = {r: series_by_robot[r][:, idxs].reshape(-1) for r in ROBOT_H5}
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


def _plot_role_before_after(
    before: Dict[str, np.ndarray],
    after: Dict[str, np.ndarray],
    *,
    out_path: Path,
    xlabel_before: str,
    xlabel_after: str,
    bins: int = 80,
) -> None:
    """2x3: top=physical, bottom=nondim, columns=hip/thigh/calf."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    for col, (role, idxs) in enumerate(ROLE_IDX.items()):
        for row, (series, xlab) in enumerate(
            [(before, xlabel_before), (after, xlabel_after)]
        ):
            ax = axes[row, col]
            pooled = {r: series[r][:, idxs].reshape(-1) for r in ROBOT_H5}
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
            ax.set_xlabel(f"{xlab} ({role})", fontsize=14)
            if col == 0:
                ax.set_ylabel("Density", fontsize=14)
            ax.tick_params(labelsize=12)
            ax.grid(True, alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=13,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.96, bottom=0.10, wspace=0.28, hspace=0.35)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    specs = json.loads(SPECS.read_text())["robots"]

    scales: Dict[str, Dict[str, float]] = {}
    for robot in ROBOT_H5:
        L = float(specs[robot]["leg_length_m"])
        m = float(specs[robot]["total_mass_kg"])
        omega0 = float(np.sqrt(G / L))  # rad/s characteristic
        t0 = float(np.sqrt(L / G))
        scales[robot] = {
            "leg_length_m": L,
            "mass_kg": m,
            "g_m_s2": G,
            "omega0_rad_s": omega0,
            "t0_s": t0,
        }

    physical: Dict[str, Dict[str, np.ndarray]] = {}
    nondim: Dict[str, Dict[str, np.ndarray]] = {}
    results: Dict[str, Any] = {
        "g_m_s2": G,
        "nondim_defs": {
            "dof_pos": "already dimensionless [rad]; no rescaling (angles do not scale with L)",
            "dof_vel": "dof_vel / omega0, omega0 = sqrt(g/L) [1]",
            "action_offset": "already dimensionless [rad]; no rescaling",
        },
        "scales": scales,
        "robots": {},
        "alignment": {},
    }

    for robot, path in ROBOT_H5.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        obs, act, meta = _load_late(path)
        ser = _extract(obs, act)
        omega0 = scales[robot]["omega0_rad_s"]
        ser_nd = {
            "dof_pos_offset_rad": ser["dof_pos_offset_rad"],  # unchanged
            "dof_vel_nondim": ser["dof_vel_rad_s"] / omega0,
            "action_offset_rad": ser["action_offset_rad"],
        }
        physical[robot] = ser
        nondim[robot] = ser_nd
        results["robots"][robot] = {
            "meta": meta,
            "scales": scales[robot],
            "physical": {k: _stats(v) for k, v in ser.items()},
            "nondim": {k: _stats(v) for k, v in ser_nd.items()},
        }
        print(
            f"{robot}: L={scales[robot]['leg_length_m']:.3f} m "
            f"omega0={omega0:.3f} rad/s steps={meta['n_steps']}"
        )

    # Alignment: std of per-robot means, and mean pairwise |Δmean|, by role.
    for kind, series_map, key in [
        ("dof_vel_physical", physical, "dof_vel_rad_s"),
        ("dof_vel_nondim", nondim, "dof_vel_nondim"),
        ("dof_pos_physical", physical, "dof_pos_offset_rad"),
        ("action_physical", physical, "action_offset_rad"),
    ]:
        role_align: Dict[str, Any] = {}
        for role, idxs in ROLE_IDX.items():
            means = {
                r: float(series_map[r][key][:, idxs].mean()) for r in ROBOT_H5
            }
            stds = {
                r: float(series_map[r][key][:, idxs].std()) for r in ROBOT_H5
            }
            role_align[role] = {
                "means": means,
                "stds": stds,
                "std_of_means": float(np.std(list(means.values()))),
                "pairwise_mean_abs_diff": _pairwise_mean_abs_diff(means),
            }
        results["alignment"][kind] = role_align

    # Relative change in pairwise mean |Δ| for velocity (physical vs nondim).
    shrink: Dict[str, Dict[str, float]] = {}
    for role in ROLE_IDX:
        before = results["alignment"]["dof_vel_physical"][role]["pairwise_mean_abs_diff"]
        after = results["alignment"]["dof_vel_nondim"][role]["pairwise_mean_abs_diff"]
        shrink[role] = {
            "pairwise_abs_diff_physical": before,
            "pairwise_abs_diff_nondim": after,
            "std_of_means_physical": results["alignment"]["dof_vel_physical"][role]["std_of_means"],
            "std_of_means_nondim": results["alignment"]["dof_vel_nondim"][role]["std_of_means"],
        }
    # Standardized: pairwise of (mean / omega0) vs pairwise of nondim means —
    # physical means already / omega0 when we use nondim series. Ratio of
    # std_of_means_nondim / std_of_means_(physical/omega0_go1) is apples-to-oranges.
    # Fair metric: for each robot, mean_vel / omega0_robot, then compare std of those
    # to std of physical means / omega0_ref — actually nondim IS mean_vel/omega0.
    # Compare: std(means_physical / omega0_each) vs ... wait nondim means ARE that.
    # Alternative fair: std of (physical means) after dividing each by its omega0
    # equals std of nondim means. So "shrink" for mean alignment only happens if
    # robots with larger |mean_vel| also have larger L (smaller omega0)... 
    # Actually if mean_vel scales with omega0, nondim means converge.
    results["alignment"]["dof_vel_shrink_summary"] = shrink

    # Fair shrink: compare std of physical means scaled by each robot omega0
    # (i.e. nondim) vs std of physical means scaled by a fixed omega0 (Go1).
    # If morphology time-scale explains the gap, nondim std << fixed-scale std.
    go1_w = scales["go1"]["omega0_rad_s"]
    for role, idxs in ROLE_IDX.items():
        means_phys = {
            r: float(physical[r]["dof_vel_rad_s"][:, idxs].mean()) for r in ROBOT_H5
        }
        means_fixed = {r: means_phys[r] / go1_w for r in ROBOT_H5}
        means_nd = {
            r: float(nondim[r]["dof_vel_nondim"][:, idxs].mean()) for r in ROBOT_H5
        }
        results["alignment"]["dof_vel_shrink_summary"][role]["std_means_fixed_omega0_go1"] = float(
            np.std(list(means_fixed.values()))
        )
        results["alignment"]["dof_vel_shrink_summary"][role]["std_means_per_robot_omega0"] = float(
            np.std(list(means_nd.values()))
        )
        results["alignment"]["dof_vel_shrink_summary"][role]["shrink_ratio"] = float(
            np.std(list(means_nd.values()))
            / max(np.std(list(means_fixed.values())), 1e-12)
        )

    # Figures
    _plot_grid(
        {r: nondim[r]["dof_vel_nondim"] for r in ROBOT_H5},
        out_path=FIG / "joint_dof_vel_nondim_hist.png",
        xlabel="dof vel / sqrt(g/L) [1]",
    )
    _plot_role(
        {r: nondim[r]["dof_vel_nondim"] for r in ROBOT_H5},
        out_path=FIG / "joint_role_dof_vel_nondim_hist.png",
        xlabel="dof vel / sqrt(g/L) [1]",
    )
    _plot_role_before_after(
        {r: physical[r]["dof_vel_rad_s"] for r in ROBOT_H5},
        {r: nondim[r]["dof_vel_nondim"] for r in ROBOT_H5},
        out_path=FIG / "joint_role_dof_vel_before_after_nondim.png",
        xlabel_before="dof vel [rad/s]",
        xlabel_after="dof vel / sqrt(g/L) [1]",
    )
    # Angles already dimless — role plot kept for side-by-side Notion context
    _plot_role(
        {r: physical[r]["dof_pos_offset_rad"] for r in ROBOT_H5},
        out_path=FIG / "joint_role_dof_pos_already_nondim_hist.png",
        xlabel="dof pos offset [rad] (already dimless)",
    )

    out_json = RES / "a5_nondim_compare.json"
    out_json.write_text(json.dumps(results, indent=2))
    print("wrote", out_json)

    # Print shrink ratios for tick summary
    for role, s in results["alignment"]["dof_vel_shrink_summary"].items():
        print(
            f"  {role}: shrink_ratio={s['shrink_ratio']:.3f} "
            f"(std_fixed={s['std_means_fixed_omega0_go1']:.4f} "
            f"std_nd={s['std_means_per_robot_omega0']:.4f})"
        )
    for p in sorted(FIG.glob("*nondim*")):
        print("fig", p.name, p.stat().st_size)


if __name__ == "__main__":
    main()
