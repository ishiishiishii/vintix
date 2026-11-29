#!/usr/bin/env python3
"""D2: Trace one Vintix forward pass — shapes after embed / each block / head.

Uses train_config.yaml (本線: L=1024, depth=3, dim=256) + All_onegroup-style
metadata (single group quadruped_locomotion). CPU only; does not load a
checkpoint (shapes do not need trained weights). Does not modify training code.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
VINTIX = REPO / "vintix_go2"
RES = ROOT / "results"
TAB = ROOT / "tables"

sys.path.insert(0, str(VINTIX))
from vintix.vintix import Vintix  # noqa: E402

TRAIN_CFG = VINTIX / "configs" / "train_config.yaml"
# Prefer All_onegroup experiment metadata (4 robots, one group); fallback stats.
META_CANDIDATES = [
    VINTIX / "all_robots_onegroup_20260601" / "checkpoints" / "0015_epoch" / "metadata.json",
    VINTIX / "models" / "All_onegroup" / "All_onegroup" / "0015_epoch" / "metadata.json",
]
TASK = "go1_walking_ad"
SEQ_LEN = 1024  # train_config context_len
BATCH = 1


def _tensor_stats(t: torch.Tensor, unit: str) -> Dict[str, Any]:
    a = t.detach().float().cpu().numpy()
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype).replace("torch.", ""),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "unit": unit,
    }


def _load_cfg() -> Dict[str, Any]:
    with open(TRAIN_CFG) as f:
        return yaml.safe_load(f)


def _load_metadata() -> Dict[str, Any]:
    for p in META_CANDIDATES:
        if p.exists():
            with open(p) as f:
                meta = json.load(f)
            # Drop anymalc if present — not in A/C H5 set; keep 4 locomotion tasks.
            keep = {
                k: v
                for k, v in meta.items()
                if k
                in (
                    "go1_walking_ad",
                    "go2_walking_ad",
                    "a1_walking_ad",
                    "minicheetah_walking_ad",
                )
            }
            if TASK in keep:
                return keep, str(p.relative_to(REPO))
    raise FileNotFoundError("No All_onegroup metadata.json found")


def _synthetic_traj(task: str, seq_len: int, device: torch.device) -> Dict[str, Any]:
    """Deterministic fake SAR window (shapes only; values are not evaluation)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(0)
    obs = torch.randn(seq_len, 33, generator=g)
    acs = torch.randn(seq_len, 12, generator=g)
    rew = torch.randn(seq_len, 1, generator=g) * 0.02
    # Fake episode resets every 200 steps
    step = torch.arange(seq_len) % 200
    return {
        "observation": obs.to(device),
        "prev_action": acs.to(device),
        "prev_reward": rew.to(device),
        "step_num": step.to(device),
        "task_name": task,
    }


def _count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def run() -> Dict[str, Any]:
    device = torch.device("cpu")
    cfg = _load_cfg()
    metadata, meta_src = _load_metadata()

    # Force 本線 shapes from train_config (metadata may come from L=2048 ckpt).
    assert cfg["context_len"] == SEQ_LEN
    assert cfg["hidden_dim"] == 256
    assert cfg["transformer_depth"] == 3

    model = Vintix()
    model.init_model(cfg, metadata)
    model.eval()
    model.to(device)

    traj = _synthetic_traj(TASK, SEQ_LEN, device)
    batch = [traj]

    stages: List[Dict[str, Any]] = []

    # --- Encoder internals (manual encode_traj pieces) ---
    enc = model.encoder
    task_name = traj["task_name"]
    group_name = enc.task2group[task_name]
    reward_scale = enc.task_metadata[task_name]["reward_scale"]

    obs = traj["observation"]
    acs = traj["prev_action"]
    if enc.norm_obs:
        obs_mean = torch.tensor(
            enc.task_metadata[task_name]["obs_mean"], dtype=obs.dtype, device=device
        )
        obs_std = torch.tensor(
            enc.task_metadata[task_name]["obs_std"], dtype=obs.dtype, device=device
        )
        obs_n = (obs - obs_mean) / (obs_std + 1e-6)
    else:
        obs_n = obs
    acs_n = acs  # norm_acs=False in train_config

    with torch.no_grad():
        obs_emb = enc.obs_encoders[group_name].forward(obs_n)
        acs_emb = enc.acs_encoders[group_name].forward(acs_n)
        rews_emb = enc.rews_encoders[group_name].forward(
            reward_scale * traj["prev_reward"].squeeze(1)
        )
        stages.append(
            {
                "stage": "input_observation",
                "module": "batch",
                **_tensor_stats(obs, "proprio (scaled as in H5)"),
                "note": "33-d proprio; env obs is 45-d with last action (not used here)",
            }
        )
        stages.append(
            {
                "stage": "input_prev_action",
                "module": "batch",
                **_tensor_stats(acs, "action (pre-scale, env units)"),
            }
        )
        stages.append(
            {
                "stage": "input_prev_reward",
                "module": "batch",
                **_tensor_stats(traj["prev_reward"], "reward"),
            }
        )
        stages.append(
            {
                "stage": "obs_embedding",
                "module": f"encoder.obs_encoders[{group_name}]",
                **_tensor_stats(obs_emb, "emb"),
                "note": f"LinearObsEncoder → dim {cfg['observation_emb_dim']}",
            }
        )
        stages.append(
            {
                "stage": "action_embedding",
                "module": f"encoder.acs_encoders[{group_name}]",
                **_tensor_stats(acs_emb, "emb"),
                "note": f"AcsEncoder → dim {cfg['action_emb_dim']}",
            }
        )
        stages.append(
            {
                "stage": "reward_embedding",
                "module": f"encoder.rews_encoders[{group_name}]",
                **_tensor_stats(rews_emb, "emb"),
                "note": f"RewEncoder → dim {cfg['reward_emb_dim']}; scale={reward_scale}",
            }
        )

        # Full encoder (includes episode-start padding + optional inner pos)
        enc_out = enc.forward(batch)
        tokens = enc_out["input_tokens"]
        stages.append(
            {
                "stage": "sar_tokens_after_encoder",
                "module": "IndividualTaskEncoderNew",
                **_tensor_stats(tokens, "emb"),
                "note": (
                    f"cat([acs_emb, rews_emb, obs_emb]) → "
                    f"{cfg['action_emb_dim']}+{cfg['reward_emb_dim']}"
                    f"+{cfg['observation_emb_dim']}={cfg['hidden_dim']}; "
                    f"inner_ep_pos_enc={cfg['inner_ep_pos_enc']} "
                    f"(False → no additive episode PE; ALiBi lives in attention)"
                ),
            }
        )

        # Transformer block by block
        x = tokens
        for i, block in enumerate(model.transformer.blocks):
            x = block(x)
            stages.append(
                {
                    "stage": f"transformer_block_{i}",
                    "module": f"Transformer.blocks[{i}]",
                    **_tensor_stats(x, "hidden"),
                    "note": (
                        f"ALiBi causal self-attn + MLP; "
                        f"heads={cfg['transformer_heads']}, "
                        f"hidden={cfg['hidden_dim']}"
                    ),
                }
            )
        x = model.transformer.ln_f(x)
        stages.append(
            {
                "stage": "transformer_ln_f",
                "module": "Transformer.ln_f",
                **_tensor_stats(x, "hidden"),
            }
        )

        # Head / decoder
        pred_list = model.head.forward(emb=x, metadata=enc_out["metadata"])
        pred = pred_list[0]
        stages.append(
            {
                "stage": "head_predicted_action",
                "module": f"IndividualTaskHeadNew.acs_decoders[{group_name}]",
                **_tensor_stats(pred, "action"),
                "note": (
                    "AcsDecoder MLP: hidden→…→action_dim=12; "
                    "per-group head (All_onegroup → 1 shared decoder for 4 robots)"
                ),
            }
        )

        # Sanity: full model.forward matches
        pred2, _ = model.forward(batch)
        max_diff = float((pred2[0] - pred).abs().max().item())

    # Parameter / structure summary for encoder vs decoder hypothesis
    group_names = sorted(set(enc.task2group.values()))
    enc_group_params = {
        gn: {
            "obs": _count_params(enc.obs_encoders[gn]),
            "acs": _count_params(enc.acs_encoders[gn]),
            "rew": _count_params(enc.rews_encoders[gn]),
        }
        for gn in group_names
    }
    head_group_params = {
        gn: _count_params(model.head.acs_decoders[gn]) for gn in group_names
    }
    structure = {
        "n_tasks": len(metadata),
        "tasks": sorted(metadata.keys()),
        "n_groups": len(group_names),
        "groups": group_names,
        "task2group": {t: enc.task2group[t] for t in sorted(enc.task2group)},
        "shared_transformer": True,
        "encoder_is_per_group": True,
        "head_is_per_group": True,
        "with_all_onegroup_n_decoders": len(group_names),
        "encoder_params_by_group": enc_group_params,
        "head_params_by_group": head_group_params,
        "transformer_params": _count_params(model.transformer),
        "total_params": _count_params(model),
        "hypothesis_note": (
            "All_onegroup では 4 機が同一 group のためエンコーダもデコーダも 1 組だけ。"
            "「デコーダがロボット差を担う」は構造上はグループ分割時にのみ分離される。"
            "同一グループ内の機体差は共有エンコーダ＋共有 Transformer＋共有デコーダが担う。"
        ),
    }

    out = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_path": str(TRAIN_CFG.relative_to(REPO)),
        "metadata_path": meta_src,
        "device": str(device),
        "task": TASK,
        "batch_size": BATCH,
        "seq_len": SEQ_LEN,
        "hyperparams": {
            "context_len": cfg["context_len"],
            "hidden_dim": cfg["hidden_dim"],
            "transformer_depth": cfg["transformer_depth"],
            "transformer_heads": cfg["transformer_heads"],
            "action_emb_dim": cfg["action_emb_dim"],
            "observation_emb_dim": cfg["observation_emb_dim"],
            "reward_emb_dim": cfg["reward_emb_dim"],
            "inner_ep_pos_enc": cfg["inner_ep_pos_enc"],
            "norm_acs": cfg["norm_acs"],
            "norm_obs": cfg["norm_obs"],
            "body_conditioning": bool(cfg.get("body_conditioning", False)),
        },
        "manual_vs_model_forward_max_abs_diff": max_diff,
        "stages": stages,
        "structure": structure,
        "input_note": (
            "入力は shape 確認用の合成 SAR（seed=0）。数値の mean/std は意味を持たない。"
            "学習済み重みは未ロード（shape は重み非依存）。"
        ),
    }
    return out


def write_table(out: Dict[str, Any]) -> None:
    lines = [
        "# D2: 順伝播 shape 追跡",
        "",
        f"- 設定: `{out['config_path']}`（context_len={out['seq_len']}, "
        f"depth={out['hyperparams']['transformer_depth']}, "
        f"hidden={out['hyperparams']['hidden_dim']}）",
        f"- メタデータ: `{out['metadata_path']}`",
        f"- タスク: `{out['task']}` / batch={out['batch_size']} / device={out['device']}",
        f"- 入力: {out['input_note']}",
        f"- manual 経路 vs `model.forward` の max|Δ|: "
        f"**{out['manual_vs_model_forward_max_abs_diff']:.2e}**",
        "",
        "## 各段の shape",
        "",
        "| 段 | shape | dtype | mean | std | 単位 |",
        "|----|-------|-------|------|-----|------|",
    ]
    for s in out["stages"]:
        lines.append(
            f"| `{s['stage']}` | `{s['shape']}` | {s['dtype']} | "
            f"{s['mean']:.4g} | {s['std']:.4g} | {s['unit']} |"
        )
    st = out["structure"]
    lines += [
        "",
        "## エンコーダ／デコーダ分担",
        "",
        f"- タスク数: **{st['n_tasks']}** / グループ数: **{st['n_groups']}** "
        f"（`{', '.join(st['groups'])}`）",
        f"- Transformer パラメータ: **{st['transformer_params']:,}**（共有）",
        f"- デコーダ（group あたり）: **{next(iter(st['head_params_by_group'].values())):,}**",
        f"- 総パラメータ: **{st['total_params']:,}**",
        f"- {st['hypothesis_note']}",
        "",
    ]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "forward_shapes.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    out = run()
    (RES / "forward_shapes.json").write_text(json.dumps(out, indent=2) + "\n")
    write_table(out)
    print("stages:")
    for s in out["stages"]:
        print(f"  {s['stage']}: {s['shape']}")
    st = out["structure"]
    print(
        f"groups={st['n_groups']} transformer_params={st['transformer_params']} "
        f"total={st['total_params']} max_diff={out['manual_vs_model_forward_max_abs_diff']:.2e}"
    )
    print("wrote", RES / "forward_shapes.json", "and", TAB / "forward_shapes.md")


if __name__ == "__main__":
    main()
