#!/usr/bin/env python3
"""A3: Action pipeline (code-traced) + expert-trajectory action statistics.

Does not modify training code. Reads existing AD/PPO history H5 under vintix_go2/data/.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
TRAIN_PY = REPO / "Genesis" / "examples" / "locomotion" / "train.py"
DATA = REPO / "vintix_go2" / "data"

OUT_CSV = ROOT / "tables" / "action_stats.csv"
OUT_MD = ROOT / "tables" / "action_pipeline.md"
OUT_JSON = ROOT / "results" / "a3_action_stats.json"

# Joint order used in env_cfg["joint_names"] across Go1/Go2/A1/MiniCheetah (Unitree-like).
JOINT_NAMES = [
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
]

ROBOT_H5 = {
    "go1": DATA / "go1_trajectories" / "trajectories_env_0000.h5",
    "go2": DATA / "go2_trajectories" / "data_1M" / "trajectories_env_0000.h5",
    "a1": DATA / "a1_trajectories" / "trajectories_env_0000.h5",
    "minicheetah": DATA / "minicheetah_trajectories" / "trajectories_env_0000.h5",
}

CFG_FN = {
    "go1": "get_go1_cfgs",
    "go2": "get_go2_cfgs",
    "a1": "get_unitreea1_cfgs",
    "minicheetah": "get_minicheetah_cfgs",
}

# Sample late-training steps (near converged expert).
N_LAST_CHUNKS = 2
MAX_STEPS = 100_000


def _parse_cfg(fn_name: str) -> Dict[str, Any]:
    text = TRAIN_PY.read_text()
    m = re.search(rf"def {fn_name}\(\):(.*?)(?=\ndef |\Z)", text, re.S)
    if not m:
        raise RuntimeError(f"cannot find {fn_name} in train.py")
    block = m.group(1)
    dm = re.search(r'"default_joint_angles"\s*:\s*\{([^}]+)\}', block)
    if not dm:
        raise RuntimeError(f"default_joint_angles missing in {fn_name}")
    defaults: Dict[str, float] = {}
    for jm in re.finditer(r'"([^"]+)"\s*:\s*([-+0-9.eE]+)', dm.group(1)):
        defaults[jm.group(1)] = float(jm.group(2))
    am = re.search(r'"action_scale"\s*:\s*([-+0-9.eE]+)', block)
    cm = re.search(r'"clip_actions"\s*:\s*([-+0-9.eE]+)', block)
    jm = re.search(r'"joint_names"\s*:\s*\[([^\]]+)\]', block)
    names = re.findall(r'"([^"]+)"', jm.group(1)) if jm else list(JOINT_NAMES)
    return {
        "default_joint_angles": defaults,
        "action_scale": float(am.group(1)) if am else None,
        "clip_actions": float(cm.group(1)) if cm else None,
        "joint_names": names,
        "source": f"Genesis/examples/locomotion/train.py::{fn_name}",
    }


def _default_vec(cfg: Dict[str, Any]) -> np.ndarray:
    names: Sequence[str] = cfg["joint_names"]
    d = cfg["default_joint_angles"]
    # MiniCheetah uses slightly different joint name keys in some configs; fall back.
    vals = []
    for n in names:
        if n in d:
            vals.append(d[n])
        else:
            # try without _joint suffix variants
            alt = n.replace("_joint", "")
            hit = [k for k in d if alt in k or k in n]
            if not hit:
                raise KeyError(f"default angle missing for {n}; keys={list(d)[:8]}")
            vals.append(d[hit[0]])
    return np.asarray(vals, dtype=np.float64)


def _chunk_sort_key(name: str) -> int:
    return int(name.split("-")[0])


def _load_late_actions(path: Path, n_chunks: int, max_steps: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    with h5py.File(path, "r") as f:
        keys = sorted(f.keys(), key=_chunk_sort_key)
        use = keys[-n_chunks:]
        parts = []
        rew_parts = []
        for k in use:
            parts.append(np.asarray(f[k]["action"], dtype=np.float64))
            rew_parts.append(np.asarray(f[k]["reward"], dtype=np.float64))
        actions = np.concatenate(parts, axis=0)
        rewards = np.concatenate(rew_parts, axis=0)
        if actions.shape[0] > max_steps:
            actions = actions[-max_steps:]
            rewards = rewards[-max_steps:]
        meta = {
            "path": str(path),
            "chunks": use,
            "n_steps": int(actions.shape[0]),
            "reward_mean": float(rewards.mean()),
            "reward_std": float(rewards.std()),
            "obs_dim_sample": int(f[use[-1]]["proprio_observation"].shape[-1]),
        }
    return actions, meta


def _stats(arr: np.ndarray) -> Dict[str, float]:
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p05": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
        "abs_mean": float(np.abs(arr).mean()),
    }


def main() -> None:
    pipeline_lines = [
        "# 行動パイプライン（コード追跡）",
        "",
        "## 結論",
        "- 行動は **トルクではなく、関節角の目標オフセット（無次元ネットワーク出力）**。",
        "- 実行式（Go1 / Go2 / A1 / MiniCheetah 共通）:",
        "  `target_dof_pos = clip(action) * action_scale + default_dof_pos`",
        "- 出典: `Genesis/examples/locomotion/go1_env.py`（他 `*_env.py` も同型）、",
        "  `action_scale` / `default_joint_angles` は `train.py` の `get_*_cfgs()`。",
        "- 4 機とも `action_scale=0.25`、`clip_actions=100`（事実上クリップ無し）。",
        "- 観測に入る「前回行動」は **スケール前の生 action**（`self.actions`）。",
        "",
        "## 単位",
        "| 量 | 単位 | 意味 |",
        "|----|------|------|",
        "| action（ネットワーク出力） | 無次元 | 方策の生出力。概ね数 rad 相当のオフセットを scale で割った値 |",
        "| action * action_scale | rad | デフォルト姿勢からの目標オフセット |",
        "| target_dof_pos | rad | PD 位置制御に渡す絶対目標関節角 |",
        "| default_dof_pos | rad | 立位の基準関節角 |",
        "",
        "## 仮説との関係",
        "- 「絶対行動」: 方策はロボット固有の `default_dof_pos` に足すオフセットを出す。",
        "  オフセット分布が機体で系統的に違うなら、共有表現だけでは外挿が難しい根拠になる。",
        "- 統計は学習後半チャンク（収束寄り）から取得（下記 CSV）。",
        "",
    ]

    rows: List[Dict[str, Any]] = []
    results: Dict[str, Any] = {"robots": {}, "pipeline": "target = action * scale + default"}

    for robot, h5_path in ROBOT_H5.items():
        if not h5_path.is_file():
            raise FileNotFoundError(h5_path)
        cfg = _parse_cfg(CFG_FN[robot])
        default = _default_vec(cfg)
        scale = float(cfg["action_scale"])
        actions, meta = _load_late_actions(h5_path, N_LAST_CHUNKS, MAX_STEPS)
        offset = actions * scale  # rad
        target = offset + default  # rad, broadcast

        overall = {
            "action_raw": _stats(actions),
            "offset_rad": _stats(offset),
            "target_rad": _stats(target),
            "default_rad": {
                "min": float(default.min()),
                "max": float(default.max()),
                "mean": float(default.mean()),
                "values": {n: float(v) for n, v in zip(cfg["joint_names"], default)},
            },
        }
        per_joint = []
        for j, name in enumerate(cfg["joint_names"]):
            a_j = actions[:, j]
            o_j = offset[:, j]
            t_j = target[:, j]
            per_joint.append(
                {
                    "joint": name,
                    "default_rad": float(default[j]),
                    "action_mean": float(a_j.mean()),
                    "action_std": float(a_j.std()),
                    "offset_mean_rad": float(o_j.mean()),
                    "offset_std_rad": float(o_j.std()),
                    "target_mean_rad": float(t_j.mean()),
                    "target_std_rad": float(t_j.std()),
                }
            )
            rows.append(
                {
                    "robot": robot,
                    "joint": name,
                    "scope": "per_joint",
                    "action_scale": scale,
                    "default_rad": float(default[j]),
                    "n_steps": meta["n_steps"],
                    "reward_mean_chunk": meta["reward_mean"],
                    "action_min": float(a_j.min()),
                    "action_max": float(a_j.max()),
                    "action_mean": float(a_j.mean()),
                    "action_std": float(a_j.std()),
                    "offset_mean_rad": float(o_j.mean()),
                    "offset_std_rad": float(o_j.std()),
                    "target_mean_rad": float(t_j.mean()),
                    "target_std_rad": float(t_j.std()),
                    "source_h5": meta["path"],
                    "chunks": ";".join(meta["chunks"]),
                    "cfg_source": cfg["source"],
                }
            )

        # overall row
        rows.append(
            {
                "robot": robot,
                "joint": "ALL",
                "scope": "overall",
                "action_scale": scale,
                "default_rad": float(default.mean()),
                "n_steps": meta["n_steps"],
                "reward_mean_chunk": meta["reward_mean"],
                "action_min": overall["action_raw"]["min"],
                "action_max": overall["action_raw"]["max"],
                "action_mean": overall["action_raw"]["mean"],
                "action_std": overall["action_raw"]["std"],
                "offset_mean_rad": overall["offset_rad"]["mean"],
                "offset_std_rad": overall["offset_rad"]["std"],
                "target_mean_rad": overall["target_rad"]["mean"],
                "target_std_rad": overall["target_rad"]["std"],
                "source_h5": meta["path"],
                "chunks": ";".join(meta["chunks"]),
                "cfg_source": cfg["source"],
            }
        )

        results["robots"][robot] = {
            "cfg": {
                "action_scale": scale,
                "clip_actions": cfg["clip_actions"],
                "source": cfg["source"],
                "joint_names": cfg["joint_names"],
            },
            "data": meta,
            "overall": overall,
            "per_joint": per_joint,
        }

        pipeline_lines.append(f"### {robot}")
        pipeline_lines.append(
            f"- scale={scale}, default mean={default.mean():.3f} rad, "
            f"steps={meta['n_steps']}, chunks={meta['chunks']}, "
            f"reward_mean={meta['reward_mean']:.4f}"
        )
        pipeline_lines.append(
            f"- action raw: mean={overall['action_raw']['mean']:.3f}, "
            f"std={overall['action_raw']['std']:.3f}, "
            f"p05/p95={overall['action_raw']['p05']:.2f}/{overall['action_raw']['p95']:.2f}"
        )
        pipeline_lines.append(
            f"- offset [rad]: mean={overall['offset_rad']['mean']:.3f}, "
            f"std={overall['offset_rad']['std']:.3f}"
        )
        pipeline_lines.append(
            f"- target [rad]: mean={overall['target_rad']['mean']:.3f}, "
            f"std={overall['target_rad']['std']:.3f}"
        )
        pipeline_lines.append("")

    # Cross-robot summary of offset means (absolute-action hypothesis)
    means = {
        r: results["robots"][r]["overall"]["offset_rad"]["mean"] for r in ROBOT_H5
    }
    stds = {r: results["robots"][r]["overall"]["offset_rad"]["std"] for r in ROBOT_H5}
    pipeline_lines.extend(
        [
            "## ロボット間のオフセット比較（学習後半）",
            "| robot | offset mean [rad] | offset std [rad] | action mean | action std |",
            "|-------|-------------------:|-----------------:|------------:|-----------:|",
        ]
    )
    for r in ROBOT_H5:
        o = results["robots"][r]["overall"]
        pipeline_lines.append(
            f"| {r} | {o['offset_rad']['mean']:.4f} | {o['offset_rad']['std']:.4f} | "
            f"{o['action_raw']['mean']:.4f} | {o['action_raw']['std']:.4f} |"
        )
    pipeline_lines.append("")
    pipeline_lines.append(
        f"- offset mean の機体間レンジ: "
        f"{min(means.values()):.4f} … {max(means.values()):.4f} rad "
        f"（差 {max(means.values())-min(means.values()):.4f}）"
    )
    pipeline_lines.append(
        f"- offset std の機体間レンジ: "
        f"{min(stds.values()):.4f} … {max(stds.values()):.4f} rad"
    )
    pipeline_lines.append(
        "- 注意: 軌道は各機 `*_trajectories` の env_0000・学習後半チャンク。"
        " 指令分布・エピソード長が完全同一ではないため、差は「系統的機体差の候補」まで。"
    )

    fieldnames = list(rows[0].keys())
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    OUT_MD.write_text("\n".join(pipeline_lines) + "\n")
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_MD}")
    print(f"wrote {OUT_JSON}")
    for r, m in means.items():
        print(f"  {r}: offset_mean={m:.4f} rad  std={stds[r]:.4f}")


if __name__ == "__main__":
    main()
