#!/usr/bin/env python3
"""B1: Same normalized observation → each robot's expert; compare actions.

Does not modify training code. Loads ActorCritic checkpoints on CPU only.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pickle
import torch
from rsl_rl.modules import ActorCritic

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DATA = REPO / "vintix_go2" / "data"
LOGS = REPO / "Genesis" / "logs"
TRAIN_PY = REPO / "Genesis" / "examples" / "locomotion" / "train.py"
FIG = ROOT / "figures"
RES = ROOT / "results"
TAB = ROOT / "tables"

ROBOTS = {
    "go1": {
        "exp": "go1-walking",
        "ckpt": 2000,
        "cfg_fn": "get_go1_cfgs",
        "h5": DATA / "go1_trajectories" / "trajectories_env_0000.h5",
    },
    "go2": {
        "exp": "go2-walking",
        "ckpt": 1000,
        "cfg_fn": "get_go2_cfgs",
        "h5": DATA / "go2_trajectories" / "data_1M" / "trajectories_env_0000.h5",
    },
    "a1": {
        "exp": "a1-walking",
        "ckpt": 350,
        "cfg_fn": "get_unitreea1_cfgs",
        "h5": DATA / "a1_trajectories" / "trajectories_env_0000.h5",
    },
    "minicheetah": {
        "exp": "minicheetah-walking",
        "ckpt": 2990,
        "cfg_fn": "get_minicheetah_cfgs",
        "h5": DATA / "minicheetah_trajectories" / "trajectories_env_0000.h5",
    },
}

ROBOT_ORDER = ["go1", "go2", "a1", "minicheetah"]
ROBOT_LABELS = {
    "go1": "Go1",
    "go2": "Go2",
    "a1": "A1",
    "minicheetah": "MiniCheetah",
}
ROLE_IDX = {
    "hip": [0, 3, 6, 9],
    "thigh": [1, 4, 7, 10],
    "calf": [2, 5, 8, 11],
}

N_LAST_CHUNKS = 2
N_REAL_SAMPLES = 2000
RNG = np.random.default_rng(0)


def _parse_cfg(fn_name: str) -> Dict[str, Any]:
    text = TRAIN_PY.read_text()
    m = re.search(rf"def {fn_name}\(\):(.*?)(?=\ndef |\Z)", text, re.S)
    if not m:
        raise RuntimeError(f"cannot find {fn_name}")
    block = m.group(1)
    dm = re.search(r'"default_joint_angles"\s*:\s*\{([^}]+)\}', block)
    defaults = {
        jm.group(1): float(jm.group(2))
        for jm in re.finditer(r'"([^"]+)"\s*:\s*([-+0-9.eE]+)', dm.group(1))
    }
    am = re.search(r'"action_scale"\s*:\s*([-+0-9.eE]+)', block)
    jm = re.search(r'"joint_names"\s*:\s*\[([^\]]+)\]', block)
    names = re.findall(r'"([^"]+)"', jm.group(1))
    return {
        "default_joint_angles": defaults,
        "action_scale": float(am.group(1)) if am else 0.25,
        "joint_names": names,
        "source": f"train.py::{fn_name}",
    }


def _default_vec(cfg: Dict[str, Any]) -> np.ndarray:
    names: Sequence[str] = cfg["joint_names"]
    d = cfg["default_joint_angles"]
    vals = []
    for n in names:
        if n in d:
            vals.append(d[n])
        else:
            alt = n.replace("_joint", "")
            hit = [k for k in d if alt in k or k.replace("_joint", "") in n]
            if not hit:
                raise KeyError(n)
            vals.append(d[hit[0]])
    return np.asarray(vals, dtype=np.float64)


def _chunk_sort_key(name: str) -> int:
    return int(name.split("-")[0])


def _load_late_obs45(path: Path, n: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Rebuild 45-dim obs = proprio(33) + previous action(12) from H5."""
    with h5py.File(path, "r") as f:
        keys = sorted(f.keys(), key=_chunk_sort_key)
        use = keys[-N_LAST_CHUNKS:]
        proprios, actions = [], []
        for k in use:
            proprios.append(np.asarray(f[k]["proprio_observation"][:], dtype=np.float64))
            actions.append(np.asarray(f[k]["action"][:], dtype=np.float64))
    # Align: action[t] follows proprio[t]; previous action for proprio[t] ≈ action[t-1]
    # Concatenate chunks with a zero prev at each chunk start.
    obs_list = []
    for prop, act in zip(proprios, actions):
        # prop length is often act+1; use min
        t = min(len(prop) - 1, len(act))
        prev = np.zeros((t, 12), dtype=np.float64)
        prev[1:] = act[: t - 1]
        obs = np.concatenate([prop[:t], prev], axis=1)
        obs_list.append(obs)
    all_obs = np.concatenate(obs_list, axis=0)
    if len(all_obs) > n:
        idx = RNG.choice(len(all_obs), size=n, replace=False)
        all_obs = all_obs[idx]
    meta = {
        "path": str(path),
        "chunks": use,
        "n": int(all_obs.shape[0]),
        "obs_dim": int(all_obs.shape[1]),
    }
    return all_obs, meta


def _synthetic_obs() -> Tuple[np.ndarray, List[str]]:
    """Canonical normalized states (joint offsets / vel / prev_action = 0)."""
    # obs layout: ang(3), grav(3), cmd(3), dof_pos(12), dof_vel(12), prev_act(12)
    cmds = [
        (0.0, 0.0, 0.0, "stand"),
        (0.5, 0.0, 0.0, "fwd_0.5"),
        (1.0, 0.0, 0.0, "fwd_1.0"),
        (0.5, 0.2, 0.0, "fwd_lat"),
        (0.5, 0.0, 0.5, "fwd_yaw"),
        (-0.3, 0.0, 0.0, "back"),
    ]
    # commands_scale typically [2, 2, 0.25] → stored cmd = raw * scale in obs
    # From env: commands * commands_scale; Go2 default commands_scale = [2.0, 2.0, 0.25]
    cmd_scale = np.array([2.0, 2.0, 0.25], dtype=np.float64)
    ang_scale = 0.25
    rows, labels = [], []
    for vx, vy, yaw, lab in cmds:
        obs = np.zeros(45, dtype=np.float64)
        obs[0:3] = 0.0 * ang_scale
        obs[3:6] = np.array([0.0, 0.0, -1.0])  # projected gravity standing
        obs[6:9] = np.array([vx, vy, yaw]) * cmd_scale
        rows.append(obs)
        labels.append(lab)
    # Slight joint-offset variants (all robots see same relative offsets)
    for delta, lab in [
        (0.1, "stand_thigh+0.1"),
        (-0.1, "stand_calf-0.1"),
    ]:
        obs = rows[0].copy()
        if "thigh" in lab:
            for i in ROLE_IDX["thigh"]:
                obs[9 + i] = delta
        else:
            for i in ROLE_IDX["calf"]:
                obs[9 + i] = delta
        rows.append(obs)
        labels.append(lab)
    return np.stack(rows, axis=0), labels


def _load_policy(exp: str, ckpt: int) -> ActorCritic:
    train_cfg = pickle.load(open(LOGS / exp / "cfgs.pkl", "rb"))[4]
    pol = {k: v for k, v in train_cfg["policy"].items() if k != "class_name"}
    ac = ActorCritic(45, 45, 12, **pol)
    sd = torch.load(
        LOGS / exp / f"model_{ckpt}.pt", map_location="cpu", weights_only=False
    )["model_state_dict"]
    ac.load_state_dict(sd)
    ac.eval()
    return ac


def _act(ac: ActorCritic, obs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        out = ac.act_inference(torch.as_tensor(obs, dtype=torch.float32))
    return out.cpu().numpy().astype(np.float64)


def _stats(x: np.ndarray) -> Dict[str, float]:
    return {
        "shape": list(x.shape),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
    }


def _pairwise_l2(actions: Dict[str, np.ndarray]) -> np.ndarray:
    """Mean L2 over samples between each robot pair. Shape (R,R)."""
    R = len(ROBOT_ORDER)
    M = np.zeros((R, R), dtype=np.float64)
    for i, a in enumerate(ROBOT_ORDER):
        for j, b in enumerate(ROBOT_ORDER):
            diff = actions[a] - actions[b]
            M[i, j] = float(np.mean(np.linalg.norm(diff, axis=-1)))
    return M


def _role_means(actions: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for r in ROBOT_ORDER:
        out[r] = {}
        for role, idx in ROLE_IDX.items():
            out[r][role] = float(np.mean(actions[r][:, idx]))
    return out


def _heatmap(mat: np.ndarray, path: Path, cbar_label: str) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(mat, cmap="viridis", vmin=0)
    ax.set_xticks(range(len(ROBOT_ORDER)))
    ax.set_yticks(range(len(ROBOT_ORDER)))
    labels = [ROBOT_LABELS[r] for r in ROBOT_ORDER]
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_yticklabels(labels, fontsize=13)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j,
                i,
                f"{mat[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if mat[i, j] > mat.max() * 0.55 else "black",
                fontsize=12,
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    ax.set_xlabel("Expert B", fontsize=15)
    ax.set_ylabel("Expert A", fontsize=15)
    fig.subplots_adjust(left=0.22, right=0.88, bottom=0.18, top=0.95)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _bar_role(role_means: Dict[str, Dict[str, float]], path: Path, ylab: str) -> None:
    roles = list(ROLE_IDX.keys())
    x = np.arange(len(roles))
    width = 0.18
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = {"go1": "#1f77b4", "go2": "#ff7f0e", "a1": "#2ca02c", "minicheetah": "#d62728"}
    for i, r in enumerate(ROBOT_ORDER):
        vals = [role_means[r][role] for role in roles]
        ax.bar(x + (i - 1.5) * width, vals, width, label=ROBOT_LABELS[r], color=colors[r])
    ax.axhline(0.0, color="gray", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(roles, fontsize=14)
    ax.set_ylabel(ylab, fontsize=15)
    ax.tick_params(axis="y", labelsize=13)
    ax.legend(fontsize=12, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.22, top=0.95)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)

    cfgs = {r: _parse_cfg(meta["cfg_fn"]) for r, meta in ROBOTS.items()}
    defaults = {r: _default_vec(cfgs[r]) for r in ROBOT_ORDER}
    scales = {r: float(cfgs[r]["action_scale"]) for r in ROBOT_ORDER}

    print("Loading policies on CPU…")
    policies = {
        r: _load_policy(ROBOTS[r]["exp"], ROBOTS[r]["ckpt"]) for r in ROBOT_ORDER
    }

    # --- Observation sets ---
    synth, synth_labels = _synthetic_obs()
    go1_obs, go1_meta = _load_late_obs45(ROBOTS["go1"]["h5"], N_REAL_SAMPLES)
    # Balanced pool: equal samples from each robot's late traj
    pool_parts, pool_meta = [], {}
    per = N_REAL_SAMPLES // 4
    for r in ROBOT_ORDER:
        o, m = _load_late_obs45(ROBOTS[r]["h5"], per)
        pool_parts.append(o)
        pool_meta[r] = m
    pool_obs = np.concatenate(pool_parts, axis=0)

    sets = {
        "synthetic": synth,
        "go1_late": go1_obs,
        "pool_late": pool_obs,
    }
    set_meta = {
        "synthetic": {"n": len(synth), "labels": synth_labels},
        "go1_late": go1_meta,
        "pool_late": {"per_robot": per, "n": int(pool_obs.shape[0]), "sources": pool_meta},
    }

    results: Dict[str, Any] = {
        "checkpoints": {
            r: {
                "exp": ROBOTS[r]["exp"],
                "ckpt": ROBOTS[r]["ckpt"],
                "path": str(LOGS / ROBOTS[r]["exp"] / f"model_{ROBOTS[r]['ckpt']}.pt"),
                "action_scale": scales[r],
                "default_rad": defaults[r].tolist(),
                "joint_names": cfgs[r]["joint_names"],
            }
            for r in ROBOT_ORDER
        },
        "sets": {},
    }

    csv_rows: List[Dict[str, Any]] = []

    for set_name, obs in sets.items():
        print(f"Running set={set_name} n={len(obs)}…")
        actions = {r: _act(policies[r], obs) for r in ROBOT_ORDER}
        # Absolute target [rad] = action * scale + default  (per-robot default)
        targets = {
            r: actions[r] * scales[r] + defaults[r][None, :] for r in ROBOT_ORDER
        }
        # Relative offset [rad] = action * scale  (same scale 0.25 for all)
        offsets = {r: actions[r] * scales[r] for r in ROBOT_ORDER}

        pair_action = _pairwise_l2(actions)
        pair_offset = _pairwise_l2(offsets)
        pair_target = _pairwise_l2(targets)
        role_action = _role_means(actions)
        role_offset = _role_means(offsets)

        # Off-diagonal means (exclude self=0)
        def offdiag_mean(M: np.ndarray) -> float:
            mask = ~np.eye(M.shape[0], dtype=bool)
            return float(np.mean(M[mask]))

        # Unitree-only subset (exclude MiniCheetah which has flipped default signs)
        unitree = ["go1", "go2", "a1"]
        ui = [ROBOT_ORDER.index(r) for r in unitree]

        def sub_offdiag(M: np.ndarray, idxs: List[int]) -> float:
            sub = M[np.ix_(idxs, idxs)]
            mask = ~np.eye(len(idxs), dtype=bool)
            return float(np.mean(sub[mask]))

        entry = {
            "n": int(obs.shape[0]),
            "obs_stats": _stats(obs),
            "action_raw_stats": {r: _stats(actions[r]) for r in ROBOT_ORDER},
            "offset_rad_stats": {r: _stats(offsets[r]) for r in ROBOT_ORDER},
            "target_rad_stats": {r: _stats(targets[r]) for r in ROBOT_ORDER},
            "pairwise_l2_action_raw": pair_action.tolist(),
            "pairwise_l2_offset_rad": pair_offset.tolist(),
            "pairwise_l2_target_rad": pair_target.tolist(),
            "mean_pairwise_l2_action_raw": offdiag_mean(pair_action),
            "mean_pairwise_l2_offset_rad": offdiag_mean(pair_offset),
            "mean_pairwise_l2_target_rad": offdiag_mean(pair_target),
            "mean_pairwise_l2_action_raw_unitree": sub_offdiag(pair_action, ui),
            "mean_pairwise_l2_offset_rad_unitree": sub_offdiag(pair_offset, ui),
            "mean_pairwise_l2_target_rad_unitree": sub_offdiag(pair_target, ui),
            "role_mean_action_raw": role_action,
            "role_mean_offset_rad": role_offset,
            "meta": set_meta[set_name],
        }
        # Synthetic: also store per-label outputs for inspection
        if set_name == "synthetic":
            entry["per_label"] = {
                lab: {
                    r: {
                        "action_raw": actions[r][i].tolist(),
                        "offset_rad": offsets[r][i].tolist(),
                        "target_rad": targets[r][i].tolist(),
                    }
                    for r in ROBOT_ORDER
                }
                for i, lab in enumerate(synth_labels)
            }
        results["sets"][set_name] = entry

        # CSV summary rows
        for i, a in enumerate(ROBOT_ORDER):
            for j, b in enumerate(ROBOT_ORDER):
                if i >= j:
                    continue
                csv_rows.append(
                    {
                        "set": set_name,
                        "expert_a": a,
                        "expert_b": b,
                        "mean_l2_action_raw": pair_action[i, j],
                        "mean_l2_offset_rad": pair_offset[i, j],
                        "mean_l2_target_rad": pair_target[i, j],
                        "n": int(obs.shape[0]),
                    }
                )

        _heatmap(
            pair_action,
            FIG / f"expert_same_input_{set_name}_pairwise_l2_action.png",
            "Mean L2 (action raw)",
        )
        _heatmap(
            pair_offset,
            FIG / f"expert_same_input_{set_name}_pairwise_l2_offset_rad.png",
            "Mean L2 [rad] (action×scale)",
        )
        _heatmap(
            pair_target,
            FIG / f"expert_same_input_{set_name}_pairwise_l2_target_rad.png",
            "Mean L2 [rad] (abs target)",
        )
        _bar_role(
            role_offset,
            FIG / f"expert_same_input_{set_name}_role_mean_offset_rad.png",
            "Mean offset [rad]",
        )

    # Write CSV
    csv_path = TAB / "expert_same_input.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "set",
                "expert_a",
                "expert_b",
                "mean_l2_action_raw",
                "mean_l2_offset_rad",
                "mean_l2_target_rad",
                "n",
            ],
        )
        w.writeheader()
        w.writerows(csv_rows)

    # Markdown summary
    md_lines = [
        "# B1: Same input → expert output difference",
        "",
        "学習コード未変更。各機の ActorCritic を CPU で読み、**同じ 45 次元観測**を入れて行動を比較。",
        "",
        "## チェックポイント",
        "",
        "| robot | ckpt | action_scale |",
        "|-------|-----:|-------------:|",
    ]
    for r in ROBOT_ORDER:
        md_lines.append(
            f"| {ROBOT_LABELS[r]} | {ROBOTS[r]['ckpt']} | {scales[r]} |"
        )
    md_lines += [
        "",
        "## 主な数値（平均ペアワイズ L2、対角除く）",
        "",
        "| set | n | action raw | offset [rad] | target [rad] | Unitree-only offset [rad] |",
        "|-----|--:|----------:|-------------:|-------------:|--------------------------:|",
    ]
    for sn, ent in results["sets"].items():
        md_lines.append(
            f"| {sn} | {ent['n']} | {ent['mean_pairwise_l2_action_raw']:.3f} | "
            f"{ent['mean_pairwise_l2_offset_rad']:.3f} | {ent['mean_pairwise_l2_target_rad']:.3f} | "
            f"{ent['mean_pairwise_l2_offset_rad_unitree']:.3f} |"
        )
    md_lines += [
        "",
        "## 読み方",
        "",
        "- **action raw**: ネットワーク出力（PD 前）。`target = clip(action)*0.25 + default`",
        "- **offset [rad]**: `action * action_scale`（相対目標）。4 機とも scale=0.25",
        "- **target [rad]**: 絶対関節目標 = offset + 機体ごとの default。MiniCheetah は thigh/calf の default 符号が逆のため絶対値差が大きく出やすい",
        "- **Unitree-only**: Go1/Go2/A1 の 3 機間だけ（default 符号が近い）",
        "",
        "相対オフセットでも差が大きい → 単なる姿勢オフセット差ではなく、戦略／制御構造の差の候補。",
        "",
    ]
    md_path = TAB / "expert_same_input.md"
    md_path.write_text("\n".join(md_lines) + "\n")

    out_json = RES / "b1_same_input.json"
    out_json.write_text(json.dumps(results, indent=2))
    print("Wrote", csv_path)
    print("Wrote", md_path)
    print("Wrote", out_json)
    for sn, ent in results["sets"].items():
        print(
            f"  {sn}: mean L2 offset={ent['mean_pairwise_l2_offset_rad']:.3f} rad "
            f"(unitree={ent['mean_pairwise_l2_offset_rad_unitree']:.3f})"
        )


if __name__ == "__main__":
    main()
