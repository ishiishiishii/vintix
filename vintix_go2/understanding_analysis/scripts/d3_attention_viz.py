#!/usr/bin/env python3
"""D3: Attention visualization — ID robots vs OOD (DR narrow) bodies.

Loads All_onegroup epoch-15 checkpoint, runs a short SAR window, captures
causal self-attention weights via a temporary monkey-patch (training code
untouched on disk). Compares in-distribution (Go1/Go2 late H5) vs OOD
(DR-narrow PPO history never seen by All_onegroup).

CPU only. Does not modify vintix training sources.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
VINTIX = REPO / "vintix_go2"
DATA = VINTIX / "data"
FIG = ROOT / "figures"
RES = ROOT / "results"
TAB = ROOT / "tables"

sys.path.insert(0, str(VINTIX))
from vintix.nn.model import FlashAliBiCausalSelfAttention  # noqa: E402
from vintix.vintix import Vintix  # noqa: E402

CKPT = VINTIX / "all_robots_onegroup_20260601" / "checkpoints" / "0015_epoch"
SEQ_LEN = 256  # short window for readable heatmaps (model ctx=2048)
N_LATE_START = -SEQ_LEN  # take last SEQ_LEN steps of late chunk

ID_CASES = [
    {
        "key": "go1_id",
        "label": "Go1 (ID)",
        "task": "go1_walking_ad",
        "regime": "in_distribution",
        "h5": DATA / "go1_trajectories" / "trajectories_env_0000.h5",
        "color": "#1f77b4",
    },
    {
        "key": "go2_id",
        "label": "Go2 (ID)",
        "task": "go2_walking_ad",
        "regime": "in_distribution",
        "h5": DATA / "go2_trajectories" / "data_1M" / "trajectories_env_0000.h5",
        "color": "#ff7f0e",
    },
]
OOD_CASES = [
    {
        "key": "dr007_ood",
        "label": "DR seed007 (OOD)",
        "task": "dr_narrow_seed007_ood",
        "regime": "out_of_distribution",
        "h5": DATA
        / "dr_narrow_success"
        / "dr_narrow_seed007"
        / "trajectories_env_0005.h5",
        "body_json": DATA / "dr_narrow_success" / "dr_narrow_seed007" / "body.json",
        "color": "#d62728",
    },
    {
        "key": "dr086_ood",
        "label": "DR seed086 (OOD)",
        "task": "dr_narrow_seed086_ood",
        "regime": "out_of_distribution",
        "h5": DATA
        / "dr_narrow_success"
        / "dr_narrow_seed086"
        / "trajectories_env_0005.h5",
        "body_json": DATA / "dr_narrow_success" / "dr_narrow_seed086" / "body.json",
        "color": "#9467bd",
    },
]


def _chunk_key(name: str) -> int:
    return int(name.split("-")[0])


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


def load_late_window(h5_path: Path, seq_len: int) -> Dict[str, np.ndarray]:
    """Load last `seq_len` steps from the last H5 chunk (late training)."""
    with h5py.File(h5_path, "r") as f:
        keys = sorted(f.keys(), key=_chunk_key)
        g = f[keys[-1]]
        obs = np.asarray(g["proprio_observation"], dtype=np.float32)
        acs = np.asarray(g["action"], dtype=np.float32)
        rew = np.asarray(g["reward"], dtype=np.float32).reshape(-1)
        step = np.asarray(g["step_num"], dtype=np.int64)
        n = min(obs.shape[0], acs.shape[0], rew.shape[0], step.shape[0])
        if n < seq_len:
            raise ValueError(f"{h5_path}: only {n} steps, need {seq_len}")
        sl = slice(n - seq_len, n)
        # prev_action / prev_reward: shift by 1 within window (pad first)
        obs_w = obs[sl]
        acs_w = acs[sl]
        rew_w = rew[sl]
        step_w = step[sl]
        prev_acs = np.zeros_like(acs_w)
        prev_rew = np.zeros((seq_len, 1), dtype=np.float32)
        prev_acs[1:] = acs_w[:-1]
        prev_rew[1:, 0] = rew_w[:-1]
        return {
            "observation": obs_w,
            "prev_action": prev_acs,
            "prev_reward": prev_rew,
            "action": acs_w,
            "reward": rew_w.reshape(-1, 1),
            "step_num": step_w,
        }


def window_to_batch(win: Dict[str, np.ndarray], task: str, device: torch.device) -> list:
    return [
        {
            "observation": torch.as_tensor(win["observation"], device=device),
            "prev_action": torch.as_tensor(win["prev_action"], device=device),
            "prev_reward": torch.as_tensor(win["prev_reward"], device=device),
            "step_num": torch.as_tensor(win["step_num"], device=device),
            "task_name": task,
        }
    ]


def compute_task_stats(win: Dict[str, np.ndarray]) -> Dict[str, List[float]]:
    obs = win["observation"]
    acs = win["action"]
    return {
        "obs_mean": obs.mean(axis=0).tolist(),
        "obs_std": (obs.std(axis=0) + 1e-6).tolist(),
        "acs_mean": acs.mean(axis=0).tolist(),
        "acs_std": (acs.std(axis=0) + 1e-6).tolist(),
    }


def install_attn_capture() -> Dict[str, List[torch.Tensor]]:
    """Monkey-patch FlashAliBiCausalSelfAttention.forward to store weights.

    Patch lives only in this process; source files are not written.
    """
    store: Dict[str, List[torch.Tensor]] = {"weights": []}
    original = FlashAliBiCausalSelfAttention.forward

    def patched(self, x, k_cache=None, v_cache=None, cache_seqlens=None):
        B, L, D = x.size()
        qkv = self.in_proj(x).reshape(B, L, 3, self.num_heads, D // self.num_heads)
        if self.normalize_qk:
            q, k, v = qkv.unbind(2)
            q_norm, k_norm = self.q_norm(q), self.k_norm(k)
            qkv = torch.stack([q_norm, k_norm, v], dim=2).to(qkv.dtype)

        # Always use training-mode path (full seq, no KV cache) for capture
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if self.alibi_slopes is not None:
            positions = torch.arange(L, device=scores.device).unsqueeze(0) - torch.arange(
                L, device=scores.device
            ).unsqueeze(1)
            alibi_bias = positions.unsqueeze(0) * self.alibi_slopes.view(-1, 1, 1)
            scores = scores.float() + alibi_bias.unsqueeze(0)
        else:
            scores = scores.float()
        causal_mask = torch.triu(
            torch.ones(L, L, device=scores.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn_weights = torch.nn.functional.softmax(scores, dim=-1)
        store["weights"].append(attn_weights.detach().cpu())
        out = torch.matmul(attn_weights, v.float())
        out = out.transpose(1, 2).reshape(B, L, self.shape).to(qkv.dtype)
        return self.out_proj(out)

    FlashAliBiCausalSelfAttention.forward = patched  # type: ignore[method-assign]
    store["_original"] = original  # type: ignore[assignment]
    return store


def restore_attn(store: Dict[str, Any]) -> None:
    FlashAliBiCausalSelfAttention.forward = store["_original"]  # type: ignore


def summarize_last_query(attn: np.ndarray) -> Dict[str, Any]:
    """attn: [n_layers, heads, L, L] → metrics on last query row."""
    last = attn[:, :, -1, :]  # [layers, heads, L]
    L = last.shape[-1]
    lookback = np.arange(L)[::-1]  # 0 = current, L-1 = oldest in window
    # mean over layers & heads
    mean_w = last.mean(axis=(0, 1))
    # mass in recent windows
    def mass_last_k(k: int) -> float:
        return float(mean_w[max(0, L - k) :].sum())

    # entropy (nats) of mean attention
    p = mean_w + 1e-12
    ent = float(-(p * np.log(p)).sum())
    peak_idx = int(np.argmax(mean_w))
    peak_lookback = int(L - 1 - peak_idx)
    # per-head last-layer entropy
    last_layer = last[-1]  # [heads, L]
    head_ent = []
    for h in range(last_layer.shape[0]):
        ph = last_layer[h] + 1e-12
        head_ent.append(float(-(ph * np.log(ph)).sum()))
    return {
        "seq_len": L,
        "mean_attn_last_query": mean_w.tolist(),
        "entropy_nats": ent,
        "entropy_uniform_nats": float(np.log(L)),
        "peak_key_index": peak_idx,
        "peak_lookback_steps": peak_lookback,
        "mass_last_1": mass_last_k(1),
        "mass_last_16": mass_last_k(16),
        "mass_last_64": mass_last_k(64),
        "mass_beyond_64": float(mean_w[: max(0, L - 64)].sum()) if L > 64 else 0.0,
        "head_entropy_last_layer": head_ent,
        "attn_stats": _stats(last, "attention_weight"),
        "lookback_axis_note": "lookback 0 = current step; larger = further past",
    }


def plot_last_query_overlay(
    cases: List[Dict[str, Any]], summaries: Dict[str, Dict[str, Any]], out: Path
) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    for c in cases:
        s = summaries[c["key"]]
        w = np.asarray(s["mean_attn_last_query"], dtype=np.float64)
        L = w.shape[0]
        lookback = np.arange(L - 1, -1, -1)  # current at 0 on right? show chronological key index
        # x = key index (0=oldest in window, L-1=current)
        x = np.arange(L)
        ax.plot(x, w, color=c["color"], lw=2.0, label=c["label"])
    ax.set_xlabel("Key index in window (0 = oldest, right = current)", fontsize=16)
    ax.set_ylabel("Attention weight (mean over layers×heads)", fontsize=15)
    ax.tick_params(labelsize=13)
    ax.axvline(SEQ_LEN - 1, color="#888888", lw=0.9, ls="--", zorder=0)
    fig.legend(
        loc="lower center",
        ncol=2,
        fontsize=12,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.97, bottom=0.18)
    fig.savefig(out, dpi=155)
    plt.close(fig)


def plot_mass_bars(
    cases: List[Dict[str, Any]], summaries: Dict[str, Dict[str, Any]], out: Path
) -> None:
    labels = [c["label"] for c in cases]
    m1 = [summaries[c["key"]]["mass_last_1"] for c in cases]
    m16 = [summaries[c["key"]]["mass_last_16"] for c in cases]
    m64 = [summaries[c["key"]]["mass_last_64"] for c in cases]
    mb = [summaries[c["key"]]["mass_beyond_64"] for c in cases]
    x = np.arange(len(cases))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.bar(x - 1.5 * w, m1, width=w, label="Last 1 step", color="#4c78a8")
    ax.bar(x - 0.5 * w, m16, width=w, label="Last 16 steps", color="#f58518")
    ax.bar(x + 0.5 * w, m64, width=w, label="Last 64 steps", color="#54a24b")
    ax.bar(x + 1.5 * w, mb, width=w, label="Beyond 64 steps", color="#e45756")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("Attention mass (last query)", fontsize=15)
    ax.set_ylim(0, 1.05)
    ax.tick_params(labelsize=12)
    ax.axhline(1.0, color="#888888", lw=0.8, ls="--", zorder=0)
    fig.legend(
        loc="lower center",
        ncol=4,
        fontsize=11,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.96, bottom=0.18)
    fig.savefig(out, dpi=155)
    plt.close(fig)


def plot_heatmap(attn: np.ndarray, title_key: str, out: Path, color: str) -> None:
    """Mean over heads of last layer; show last 64 queries × all keys."""
    # attn [layers, heads, L, L]
    mean_h = attn[-1].mean(axis=0)  # [L, L]
    q_start = max(0, SEQ_LEN - 64)
    crop = mean_h[q_start:, :]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    im = ax.imshow(
        crop,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        interpolation="nearest",
        extent=[0, SEQ_LEN, q_start, SEQ_LEN],
    )
    ax.set_xlabel("Key index (0 = oldest)", fontsize=16)
    ax.set_ylabel("Query index", fontsize=15)
    ax.tick_params(labelsize=13)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=12)
    cbar.set_label("Attention weight", fontsize=13)
    # small label in corner (not a title)
    ax.text(
        0.02,
        0.95,
        title_key,
        transform=ax.transAxes,
        fontsize=13,
        va="top",
        ha="left",
        color="white",
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.12, right=0.90, top=0.97, bottom=0.12)
    fig.savefig(out, dpi=155)
    plt.close(fig)


def plot_entropy_compare(
    cases: List[Dict[str, Any]], summaries: Dict[str, Dict[str, Any]], out: Path
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    xs = np.arange(len(cases))
    ents = [summaries[c["key"]]["entropy_nats"] for c in cases]
    colors = [c["color"] for c in cases]
    ax.bar(xs, ents, color=colors, width=0.55)
    uni = summaries[cases[0]["key"]]["entropy_uniform_nats"]
    ax.axhline(uni, color="#888888", lw=1.2, ls="--", label=f"Uniform ({uni:.2f} nats)")
    ax.set_xticks(xs)
    ax.set_xticklabels([c["label"] for c in cases], fontsize=12)
    ax.set_ylabel("Entropy of last-query attn [nats]", fontsize=15)
    ax.tick_params(labelsize=12)
    fig.legend(
        loc="lower center",
        ncol=1,
        fontsize=12,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.96, bottom=0.18)
    fig.savefig(out, dpi=155)
    plt.close(fig)


def run() -> Dict[str, Any]:
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    model = Vintix()
    model.load_model(str(CKPT))
    model.eval()
    model.to(device)

    # Register OOD tasks into shared locomotion group (stats from window)
    all_cases = ID_CASES + OOD_CASES
    windows: Dict[str, Dict[str, np.ndarray]] = {}
    body_notes: Dict[str, Any] = {}

    for c in all_cases:
        win = load_late_window(c["h5"], SEQ_LEN)
        windows[c["key"]] = win
        if c["regime"] == "out_of_distribution":
            stats = {c["task"]: compute_task_stats(win)}
            model.add_task(c["task"], "quadruped_locomotion", stats, rew_scale=1.0)
            if c.get("body_json") and Path(c["body_json"]).exists():
                body = json.load(open(c["body_json"]))
                body_notes[c["key"]] = {
                    "leg_length_m": body.get("body_param_raw", {}).get("leg_length_m"),
                    "total_mass_kg": body.get("body_param_raw", {}).get("total_mass_kg"),
                    "template": body.get("generation_params", {}).get("template"),
                }

    store = install_attn_capture()
    case_attn: Dict[str, np.ndarray] = {}
    summaries: Dict[str, Dict[str, Any]] = {}
    try:
        with torch.no_grad():
            for c in all_cases:
                store["weights"].clear()
                batch = window_to_batch(windows[c["key"]], c["task"], device)
                _pred, _ = model.forward(batch)
                # stack layers: list of [B,H,L,L] → [n_layers,H,L,L]
                layers = [w[0].numpy() for w in store["weights"]]
                attn = np.stack(layers, axis=0)
                case_attn[c["key"]] = attn
                summaries[c["key"]] = summarize_last_query(attn)
                summaries[c["key"]]["label"] = c["label"]
                summaries[c["key"]]["regime"] = c["regime"]
                summaries[c["key"]]["task"] = c["task"]
                summaries[c["key"]]["h5"] = str(c["h5"].relative_to(REPO))
                summaries[c["key"]]["n_layers_captured"] = int(attn.shape[0])
                summaries[c["key"]]["n_heads"] = int(attn.shape[1])
                summaries[c["key"]]["window_reward_mean"] = float(
                    windows[c["key"]]["reward"].mean()
                )
                if c["key"] in body_notes:
                    summaries[c["key"]]["body"] = body_notes[c["key"]]
    finally:
        restore_attn(store)

    # Figures
    figs = {
        "last_query_overlay": FIG / "attention_last_query_weight_by_case.png",
        "mass_bars": FIG / "attention_mass_recent_vs_distant.png",
        "entropy": FIG / "attention_last_query_entropy_by_case.png",
        "heatmap_go1": FIG / "attention_heatmap_last64q_go1_id.png",
        "heatmap_dr007": FIG / "attention_heatmap_last64q_dr007_ood.png",
    }
    plot_last_query_overlay(all_cases, summaries, figs["last_query_overlay"])
    plot_mass_bars(all_cases, summaries, figs["mass_bars"])
    plot_entropy_compare(all_cases, summaries, figs["entropy"])
    plot_heatmap(case_attn["go1_id"], "Go1 (ID)", figs["heatmap_go1"], "#1f77b4")
    plot_heatmap(
        case_attn["dr007_ood"], "DR seed007 (OOD)", figs["heatmap_dr007"], "#d62728"
    )

    # Markdown table
    lines = [
        "# D3 Attention summary (All_onegroup 0015_epoch)",
        "",
        f"- Checkpoint: `{CKPT.relative_to(REPO)}`",
        f"- Window: last **{SEQ_LEN}** steps of late H5 chunk",
        "- Attention: mean over transformer layers × heads, **last query** row",
        "- OOD tasks registered via `add_task` into `quadruped_locomotion` (stats from window)",
        "",
        "| Case | Regime | Entropy [nats] | Mass last 1 | Mass last 16 | Mass last 64 | Mass >64 | Peak lookback | Window reward mean |",
        "|------|--------|----------------|-------------|--------------|--------------|----------|---------------|--------------------|",
    ]
    for c in all_cases:
        s = summaries[c["key"]]
        lines.append(
            f"| {c['label']} | {c['regime']} | {s['entropy_nats']:.3f} | "
            f"{s['mass_last_1']:.3f} | {s['mass_last_16']:.3f} | {s['mass_last_64']:.3f} | "
            f"{s['mass_beyond_64']:.3f} | {s['peak_lookback_steps']} | "
            f"{s['window_reward_mean']:.4f} |"
        )
    lines += [
        "",
        f"Uniform entropy for L={SEQ_LEN}: "
        f"**{summaries[all_cases[0]['key']]['entropy_uniform_nats']:.3f}** nats.",
        "",
        "## Reading",
        "- High mass on last 1–16 steps → mostly local / ALiBi-local bias.",
        "- Non-trivial mass beyond 64 → uses longer context (in-context-like).",
        "- ID vs OOD: compare entropy and distant mass; large drop on OOD → "
        "history usage collapses outside training robots.",
        "",
    ]
    tab_path = TAB / "attention_summary.md"
    tab_path.write_text("\n".join(lines), encoding="utf-8")

    out = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checkpoint": str(CKPT.relative_to(REPO)),
        "seq_len": SEQ_LEN,
        "n_transformer_layers_expected": 3,
        "capture_method": "monkey_patch_FlashAliBiCausalSelfAttention.forward (in-process only)",
        "cases": summaries,
        "figures": {k: str(v.relative_to(ROOT)) for k, v in figs.items()},
        "table": str(tab_path.relative_to(ROOT)),
        "ood_definition": (
            "DR-narrow PPO history bodies (Go2 template, randomized morphology) "
            "were not in All_onegroup AD training trajectories; registered at "
            "eval time via add_task with window-estimated obs/acs stats."
        ),
    }
    # strip bulky mean_attn vectors from JSON? keep — useful, ~256 floats ×4
    res_path = RES / "d3_attention.json"
    with open(res_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: summaries[k] for k in [
        "go1_id", "go2_id", "dr007_ood", "dr086_ood"
    ]}, indent=2, default=lambda o: o if not isinstance(o, list) or len(o) < 20 else f"list[{len(o)}]"))
    print("wrote", res_path)
    for p in figs.values():
        print("fig", p)
    return out


if __name__ == "__main__":
    run()
