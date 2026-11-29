#!/usr/bin/env python3
"""C1: AD dataset structure — one sample + one training batch (CPU).

Inspects on-disk H5 layout and a FoundationMapDataset sample / DataLoader
batch with the same context_len / batch_size as train_config.yaml.
Does not modify training code.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
VINTIX = REPO / "vintix_go2"
DATA = VINTIX / "data"
RES = ROOT / "results"
TAB = ROOT / "tables"

sys.path.insert(0, str(VINTIX))
from vintix.data.torch_dataloaders import (  # noqa: E402
    FoundationMapDataset,
    MultiTaskMapDataset,
)

CONTEXT_LEN = 1024  # train_config.yaml
BATCH_SIZE = 4
TRAJ_SPARSITY = 16
ROBOT_PATHS = {
    "go1_walking_ad": "go1_trajectories",
    "go2_walking_ad": "go2_trajectories/data_1M",
    "a1_walking_ad": "a1_trajectories",
    "minicheetah_walking_ad": "minicheetah_trajectories",
}
H5_PROBE = {
    "go1": DATA / "go1_trajectories" / "trajectories_env_0000.h5",
    "go2": DATA / "go2_trajectories" / "data_1M" / "trajectories_env_0000.h5",
    "a1": DATA / "a1_trajectories" / "trajectories_env_0000.h5",
    "minicheetah": DATA / "minicheetah_trajectories" / "trajectories_env_0000.h5",
}


def _stats(arr: np.ndarray, unit: str) -> Dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "shape": list(a.shape),
        "dtype": str(np.asarray(arr).dtype),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "unit": unit,
    }


def _chunk_key(name: str) -> int:
    return int(name.split("-")[0])


def probe_h5(path: Path) -> Dict[str, Any]:
    with h5py.File(path, "r") as f:
        keys = sorted(f.keys(), key=_chunk_key)
        g0 = f[keys[0]]
        datasets = {}
        for k in g0.keys():
            d = g0[k]
            datasets[k] = {
                "shape": list(d.shape),
                "dtype": str(d.dtype),
            }
        # episode length from step_num resets in first chunk
        step = np.asarray(g0["step_num"])
        resets = np.where(step == 0)[0]
        ep_lens = []
        if len(resets) >= 2:
            ep_lens = (resets[1:] - resets[:-1]).tolist()
        elif len(resets) == 1:
            ep_lens = [int(step.shape[0] - resets[0])]
        return {
            "path": str(path.relative_to(REPO)),
            "n_chunks": len(keys),
            "first_chunk": keys[0],
            "last_chunk": keys[-1],
            "datasets_in_chunk": datasets,
            "first_chunk_n_step0": int(len(resets)),
            "first_chunk_episode_lens_sample": ep_lens[:8],
            "note": (
                "proprio_observation is (T+1, 33); action/reward/step_num are (T, …). "
                "H5 stores scaled proprio (no last action); env obs is 45-d with last action."
            ),
        }


def sample_stats(sample: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"task_name": sample.get("task_name")}
    units = {
        "observation": "scaled proprio (no physical unit; train may re-normalize)",
        "prev_action": "network action (pre action_scale; ~[-1,1] typical)",
        "action": "network action (pre action_scale; ~[-1,1] typical)",
        "prev_reward": "reward [dimensionless env units]",
        "step_num": "int steps within episode (0 = episode start)",
    }
    for k, unit in units.items():
        if k not in sample:
            continue
        out[k] = _stats(np.asarray(sample[k]), unit)
    step = np.asarray(sample["step_num"]).reshape(-1)
    n_ep_starts = int(np.sum(step == 0))
    # contiguous episode segments in this window
    starts = np.where(step == 0)[0].tolist()
    out["episodes_in_window"] = {
        "n_step0": n_ep_starts,
        "step0_indices_first8": starts[:8],
        "step_num_min": int(step.min()),
        "step_num_max": int(step.max()),
        "interpretation": (
            "One sample is a contiguous window of context_len transitions "
            "(after the shift that drops the first obs). It may span multiple "
            "episodes when step_num resets to 0 inside the window."
        ),
    }
    return out


def collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = ["observation", "prev_action", "prev_reward", "action", "step_num"]
    out: Dict[str, Any] = {
        "task_name": [b["task_name"] for b in batch],
    }
    for k in keys:
        out[k] = torch.as_tensor(np.stack([b[k] for b in batch]))
    return out


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    h5_info = {name: probe_h5(path) for name, path in H5_PROBE.items()}

    # Single-task Go1 dataset (same path as all_onegroup / go1_only)
    go1_ds = FoundationMapDataset(
        ds_path=str(DATA / "go1_trajectories"),
        context_len=CONTEXT_LEN,
        traj_sparsity=TRAJ_SPARSITY,
        ep_sparsity=1,
        last_frac=None,
        preload=False,
    )
    sample0 = go1_ds[0]
    sample0["task_name"] = go1_ds.metadata["task_name"]
    sample_info = sample_stats(sample0)

    # Multitask wrapper (All_onegroup paths) — one sample per robot
    mt = MultiTaskMapDataset(
        data_dir=str(DATA),
        datasets_info={p: "quadruped_locomotion" for p in ROBOT_PATHS.values()},
        trajectory_len=CONTEXT_LEN,
        trajectory_sparsity=TRAJ_SPARSITY,
        ep_sparsity=1,
        last_frac=None,
        preload=False,
        randomized=False,
    )
    per_task = {}
    for i, ds in enumerate(mt.datasets):
        s = ds[0]
        s["task_name"] = ds.metadata["task_name"]
        per_task[s["task_name"]] = {
            "dataset_len": len(ds),
            "sample0": sample_stats(s),
            "metadata_keys": sorted(ds.metadata.keys()),
            "obs_dim": int(ds.metadata["observation_shape"]["proprio"][0]),
            "action_dim": int(ds.metadata["action_dim"]),
            "total_transitions": int(ds.metadata.get("total_transitions", -1)),
            "reward_mean": float(ds.metadata.get("reward_mean", float("nan"))),
            "reward_std": float(ds.metadata.get("reward_std", float("nan"))),
        }

    class _WithTask(torch.utils.data.Dataset):
        def __init__(self, base, task_name: str):
            self.base = base
            self.task_name = task_name

        def __len__(self):
            return len(self.base)

        def __getitem__(self, idx):
            s = self.base[idx]
            s["task_name"] = self.task_name
            return s

    loader = DataLoader(
        _WithTask(go1_ds, go1_ds.metadata["task_name"]),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    batch = next(iter(loader))
    batch_info = {
        "batch_size": BATCH_SIZE,
        "context_len": CONTEXT_LEN,
        "trajectory_sparsity": TRAJ_SPARSITY,
        "task_names": batch["task_name"],
        "tensors": {
            k: {
                "shape": list(batch[k].shape),
                "dtype": str(batch[k].dtype),
                "min": float(batch[k].min()),
                "max": float(batch[k].max()),
                "mean": float(batch[k].float().mean()),
                "std": float(batch[k].float().std()),
            }
            for k in ["observation", "prev_action", "prev_reward", "action", "step_num"]
        },
    }

    token_alignment = {
        "source": "vintix/nn/individual_task_encoder.py IndividualTaskEncoderNew",
        "rule": "X: (prev_reward, prev_action, observation) -> y: (action)",
        "meaning": (
            "Each time step becomes ONE transformer token by concatenating "
            "reward/action/obs embeddings. Predict next/current action from "
            "that SAR-aligned token. Not separate tokens for S / A / R."
        ),
        "emb_dims_train_config": {
            "observation_emb_dim": 127,
            "action_emb_dim": 127,
            "reward_emb_dim": 2,
            "hidden_dim_token": 256,
        },
        "seq_len": CONTEXT_LEN,
    }

    result = {
        "item": "C1",
        "train_reference": {
            "config": "vintix_go2/configs/train_config.yaml",
            "dataset_config": "vintix_go2/configs/all_onegroup_config.yaml",
            "context_len": CONTEXT_LEN,
            "batch_size": BATCH_SIZE,
            "trajectory_sparsity": TRAJ_SPARSITY,
        },
        "h5_on_disk": h5_info,
        "dataset_getitem_shift": {
            "code": "sample['observation']=obs[1:]; prev_action=acs[:-1]; "
            "prev_reward=rew[:-1]; action=acs[1:]",
            "reason": (
                "Internal window loads context_len+1 raw steps so that "
                "prev_* and current action/obs align after a 1-step shift."
            ),
        },
        "go1_sample0": sample_info,
        "go1_dataset_len": len(go1_ds),
        "multitask_per_robot": per_task,
        "go1_batch0": batch_info,
        "token_alignment": token_alignment,
    }

    out_json = RES / "batch_sample.json"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    # Markdown summary table
    lines = [
        "# AD データセット構造（C1）",
        "",
        "参照設定: `train_config.yaml`（context_len=1024, batch_size=4）＋"
        "`all_onegroup_config.yaml`。",
        "",
        "## ディスク上の H5（1 env ファイル）",
        "",
        "| ロボット | chunks | proprio shape（先頭 chunk） | action | reward |",
        "|---------|--------|------------------------------|--------|--------|",
    ]
    for name, info in h5_info.items():
        d = info["datasets_in_chunk"]
        lines.append(
            f"| {name} | {info['n_chunks']} | "
            f"`{d['proprio_observation']['shape']}` | "
            f"`{d['action']['shape']}` | `{d['reward']['shape']}` |"
        )
    lines += [
        "",
        "## DataLoader が返す 1 サンプル（Go1 sample0）",
        "",
        "| キー | shape | min | max | mean | std | 単位メモ |",
        "|------|-------|-----|-----|------|-----|----------|",
    ]
    for k in ["observation", "prev_action", "prev_reward", "action", "step_num"]:
        s = sample_info[k]
        lines.append(
            f"| `{k}` | `{s['shape']}` | {s['min']:.4g} | {s['max']:.4g} | "
            f"{s['mean']:.4g} | {s['std']:.4g} | {s['unit']} |"
        )
    lines += [
        "",
        f"- ウィンドウ内の `step_num==0` 回数: "
        f"**{sample_info['episodes_in_window']['n_step0']}**"
        f"（複数エピソードをまたぐ連続窓）",
        f"- Go1 dataset 長（窓の数）: **{len(go1_ds)}**",
        "",
        "## バッチ shape（Go1, batch_size=4）",
        "",
        "| テンソル | shape |",
        "|----------|-------|",
    ]
    for k, t in batch_info["tensors"].items():
        lines.append(f"| `{k}` | `{t['shape']}` |")
    lines += [
        "",
        "## トークン対応",
        "",
        "- **1 ステップ = 1 トークン**（S/A/R を埋め込み連結）",
        "- 入力アライメント: `(prev_reward, prev_action, observation) → action`",
        "- emb: obs 127 + action 127 + reward 2 = **256**（`train_config.yaml`）",
        "",
        f"詳細 JSON: `{out_json.relative_to(ROOT)}`",
        "",
    ]
    md_path = TAB / "ad_batch_structure.md"
    md_path.write_text("\n".join(lines))
    print(f"wrote {out_json}")
    print(f"wrote {md_path}")
    print("go1 sample0 shapes:", {k: sample_info[k]["shape"] for k in
          ["observation", "prev_action", "prev_reward", "action", "step_num"]})
    print("episodes_in_window n_step0:", sample_info["episodes_in_window"]["n_step0"])
    print("batch observation shape:", batch_info["tensors"]["observation"]["shape"])
    print("multitask lens:", {t: v["dataset_len"] for t, v in per_task.items()})


if __name__ == "__main__":
    main()
