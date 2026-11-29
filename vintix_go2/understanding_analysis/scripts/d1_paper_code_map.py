#!/usr/bin/env python3
"""D1: Algorithm Distillation / Vintix paper ↔ this repo code map.

Reads train_config.yaml and key source files; writes tables/ad_paper_code_map.md
and results/d1_paper_code_map.json. Does not modify training code.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
VINTIX = REPO / "vintix_go2"
TAB = ROOT / "tables"
RES = ROOT / "results"

TRAIN_CFG = VINTIX / "configs" / "train_config.yaml"
ALL_ONE = VINTIX / "configs" / "all_onegroup_config.yaml"
ENC = VINTIX / "vintix" / "nn" / "individual_task_encoder.py"
HEAD = VINTIX / "vintix" / "nn" / "individual_task_head.py"
MODEL = VINTIX / "vintix" / "nn" / "model.py"
VINTIX_PY = VINTIX / "vintix" / "vintix.py"
TRAIN_UTILS = VINTIX / "vintix" / "training" / "utils" / "train_utils.py"
LOADER = VINTIX / "vintix" / "data" / "torch_dataloaders.py"
COLLECT_AD = VINTIX / "scripts" / "collect_ad_data_parallel.py"
COLLECT_PPO = VINTIX / "dr_robots_multiseed_history" / "collect.py"

PAPERS = {
    "ad": {
        "cite": "Laskin et al., In-context RL with Algorithm Distillation (ICLR 2023)",
        "arxiv": "https://arxiv.org/abs/2210.14215",
    },
    "vintix": {
        "cite": "Vintix: Action Model via In-Context Reinforcement Learning (arXiv:2501.19400)",
        "arxiv": "https://arxiv.org/abs/2501.19400",
    },
}


def _find_line(path: Path, pattern: str) -> int:
    rx = re.compile(pattern)
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if rx.search(line):
            return i
    return -1


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def build_rows(cfg: Dict[str, Any]) -> List[Dict[str, str]]:
    enc_align = _find_line(ENC, r"X: \(prev_rew, prev_acs, obs\)")
    enc_cat = _find_line(ENC, r"sar_emb = torch\.cat")
    enc_stack_doc = _find_line(ENC, r"Maps each SAR triplet into")
    loss_ln = _find_line(HEAD, r"F\.mse_loss")
    alibi_ln = _find_line(MODEL, r"class FlashAliBiCausalSelfAttention")
    forward_ln = _find_line(VINTIX_PY, r"def forward\(")
    get_act_ln = _find_line(VINTIX_PY, r"def get_action\(")
    reset_ln = _find_line(VINTIX_PY, r"def reset_model\(")
    prev_rew_ln = _find_line(LOADER, r"sample\['prev_reward'\]")
    noise_ln = _find_line(COLLECT_AD, r"scheduled_epsilon")
    ppo_hist_ln = _find_line(COLLECT_PPO, r"learning history")

    emb = (
        f"{cfg['action_emb_dim']}+{cfg['observation_emb_dim']}"
        f"+{cfg['reward_emb_dim']}={cfg['hidden_dim']}"
    )

    rows: List[Dict[str, str]] = [
        {
            "topic": "目的・枠組み",
            "paper": (
                "AD: 学習履歴を因果 Transformer で次行動予測し、"
                "パラメータ更新なしの in-context 方策改善を蒸留する"
            ),
            "code": (
                f"本リポの歩行 AD は **Vintix 実装** "
                f"(`{_rel(VINTIX_PY)}` の `Vintix`)。"
                f" encoder → Transformer → head。"
                f" forward: L{forward_ln}"
            ),
            "match": "対応（Vintix = AD のクロスドメイン実装）",
        },
        {
            "topic": "履歴データの集め方",
            "paper": (
                "AD: ソース RL（例: PPO）の真の学習履歴。"
                "Vintix: Continuous Noise Distillation"
                "（ε を徐々に下げた近似上達軌跡）も提案"
            ),
            "code": (
                f"(A) 4 機歩行データ: `{_rel(COLLECT_AD)}` の ε スケジュール"
                f"（`scheduled_epsilon` L{noise_ln}；noise-free fraction 等）。"
                f"(B) DR #11: `{_rel(COLLECT_PPO)}` で **真の PPO 学習履歴**"
                f"（L{ppo_hist_ln} 付近）"
            ),
            "match": "両方あり（用途で使い分け）",
        },
        {
            "topic": "トークン化",
            "paper": (
                "AD: S / A / R を**別トークン**。"
                "Vintix: prev_a・prev_r・obs を **1 トークンにスタック**"
                "（文脈を約 3 倍長く取れる）"
            ),
            "code": (
                f"`IndividualTaskEncoderNew` "
                f"(`{_rel(ENC)}` docstring L{enc_stack_doc})。"
                f"実装の cat 順は "
                f"`[acs_emb, rews_emb, obs_emb]`（L{enc_cat}）。"
                f"docstring の X 表記は `(prev_rew, prev_acs, obs)`（L{enc_align}）"
                f"＝意味の並びと cat 軸順は一致しないが、いずれも同一トークンへ連結"
            ),
            "match": "Vintix 方式（1 step = 1 token）",
        },
        {
            "topic": "予測ターゲット・損失",
            "paper": (
                "AD: 離散行動の NLL。"
                "Vintix: 連続行動の **MSE**（次行動予測）"
            ),
            "code": (
                f"`multitask_action_loss` "
                f"(`{_rel(HEAD)}` L{loss_ln}): `F.mse_loss`。"
                f"学習ループ: `{_rel(TRAIN_UTILS)}`"
            ),
            "match": "Vintix（連続 MSE）",
        },
        {
            "topic": "入出力アライメント",
            "paper": (
                "Vintix / AD: 履歴条件付きで現在観測に対する行動を予測。"
                "return-to-go は条件にしない"
            ),
            "code": (
                f"DataLoader が `prev_action` / `prev_reward` を 1 step ずらす"
                f"（`{_rel(LOADER)}` L{prev_rew_ln}）。"
                f"エピソード先頭 (`step_num==0`) は prev 埋め込みを padding"
                f"（`{_rel(ENC)}` encode_traj）"
            ),
            "match": "対応",
        },
        {
            "topic": "エンコーダ／デコーダ分担",
            "paper": (
                "Vintix: 観測・行動次元が同じ **group** ごとに"
                "個別 encoder/decoder MLP。"
                "タスク ID は渡さず group（次元・意味の共有）のみ"
            ),
            "code": (
                f"`obs_encoders` / `acs_encoders` / `rews_encoders` と"
                f" `acs_decoders` が `group_name` キーの ModuleDict。"
                f"本実験の `all_onegroup_config.yaml` は 4 機とも"
                f" `quadruped_locomotion`（同一 group）"
            ),
            "match": "対応（本線は 1 group）",
        },
        {
            "topic": "Transformer 骨格",
            "paper": (
                "因果 Transformer。"
                "Vintix: **ALiBi**＋KV-cache（絶対位置はスライド窓と相性が悪い）"
            ),
            "code": (
                f"`FlashAliBiCausalSelfAttention` "
                f"(`{_rel(MODEL)}` L{alibi_ln})。"
                f"深さ/幅は設定: depth={cfg['transformer_depth']}、"
                f"heads={cfg['transformer_heads']}、"
                f"hidden={cfg['hidden_dim']}、"
                f"context_len={cfg['context_len']}"
            ),
            "match": "対応（本線は小型: depth 3 / dim 256 / L=1024）",
        },
        {
            "topic": "埋め込み次元",
            "paper": (
                "Vintix 公式学習は大規模（論文: L=8192 等）。"
                "本リポ歩行は軽量設定"
            ),
            "code": (
                f"`{_rel(TRAIN_CFG)}`: action/obs/reward emb = {emb}。"
                f"norm_obs={cfg['norm_obs']}、norm_acs={cfg['norm_acs']}、"
                f"inner_ep_pos_enc={cfg['inner_ep_pos_enc']}"
            ),
            "match": "設計対応・サイズは縮小",
        },
        {
            "topic": "正規化",
            "paper": (
                "Vintix: 観測正規化＋タスク別 reward_scale。"
                "生の値でタスクが区別されにくくし、文脈に頼らせる"
            ),
            "code": (
                f"観測: `norm_obs` で mean/std（encoder）。"
                f"報酬: `reward_scale * prev_reward` のみ（mean/std なし；C3 で確認）。"
                f"行動: 既定 `norm_acs=False`"
            ),
            "match": "対応（報酬は scale のみ）",
        },
        {
            "topic": "推論（cold start / 文脈更新）",
            "paper": (
                "空文脈から逐次ロールアウトし、"
                "遷移を文脈に追加。窓超過で古いトークンを落とす"
            ),
            "code": (
                f"`reset_model` L{reset_ln} / `get_action` L{get_act_ln}"
                f"（`{_rel(VINTIX_PY)}`）。KV-cache 対応"
            ),
            "match": "対応",
        },
        {
            "topic": "本リポ独自拡張",
            "paper": "Vintix 原論文には身体ベクトル条件付けは無い",
            "code": (
                f"`body_conditioning` / `BodyParamEncoder`"
                f"（`{_rel(ENC)}`）。有効時は body トークンを先頭に prepend"
            ),
            "match": "拡張（embodiment 実験用）",
        },
        {
            "topic": "マルチタスク設定（本線）",
            "paper": "Vintix: 複数ドメイン・複数タスクを横断学習",
            "code": (
                f"`{_rel(ALL_ONE)}`: go1/go2/a1/minicheetah_walking_ad、"
                f"同一 group。reward_scale は全機 1.0"
            ),
            "match": "ドメイン内マルチロボット（クロスドメインではない）",
        },
    ]
    return rows


def render_md(rows: List[Dict[str, str]], cfg: Dict[str, Any]) -> str:
    lines = [
        "# AD / Vintix 論文 ↔ 本リポコード対応（D1）",
        "",
        "## 参照論文",
        f"- {PAPERS['ad']['cite']}: {PAPERS['ad']['arxiv']}",
        f"- {PAPERS['vintix']['cite']}: {PAPERS['vintix']['arxiv']}",
        "",
        "## 一言まとめ",
        "- 本リポの歩行 AD モデルは **Vintix 実装**（AD のクロスドメイン／連続行動版）。",
        "- AD 原論文との主な差: **1 step=1 トークン（SAR スタック）**、損失は **MSE**、位置は **ALiBi**。",
        "- データ収集は (A) ε ノイズ蒸留（既存 4 機軌跡）と (B) 真の PPO 履歴（#11 DR）の 2 系統。",
        f"- 本線ハイパー: context_len=**{cfg['context_len']}**, hidden=**{cfg['hidden_dim']}**, "
        f"depth=**{cfg['transformer_depth']}**, heads=**{cfg['transformer_heads']}**, "
        f"batch=**{cfg['batch_size']}**（`configs/train_config.yaml`）。",
        "",
        "## 対応表",
        "",
        "| 項目 | 論文の記述 | 本リポのコード | 対応 |",
        "|------|------------|----------------|------|",
    ]
    for r in rows:
        # keep cells readable; collapse newlines
        paper = r["paper"].replace("\n", " ")
        code = r["code"].replace("\n", " ")
        lines.append(f"| {r['topic']} | {paper} | {code} | {r['match']} |")

    lines += [
        "",
        "## 読み取り時の注意",
        "- docstring の `(prev_rew, prev_acs, obs)` と `torch.cat([acs, rews, obs])` の**軸順**は一致しない。"
        " 意味上は「前報酬・前行動・現観測 → 現行動」で揃っている（C1 と同じ）。",
        "- 公式 Vintix 論文の L=8192 / 8×H100 とはサイズが違う。比較実験では本リポの `train_config.yaml` を正とする。",
        "- `body_conditioning` は論文外の拡張。標準の all-onegroup 学習では通常オフ。",
        "",
        f"生成: `scripts/d1_paper_code_map.py`（{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}）",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    with open(TRAIN_CFG) as f:
        cfg = yaml.safe_load(f)

    rows = build_rows(cfg)
    md = render_md(rows, cfg)
    out_md = TAB / "ad_paper_code_map.md"
    out_md.write_text(md)

    payload: Dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "papers": PAPERS,
        "train_config": {
            "path": _rel(TRAIN_CFG),
            "context_len": cfg["context_len"],
            "hidden_dim": cfg["hidden_dim"],
            "transformer_depth": cfg["transformer_depth"],
            "transformer_heads": cfg["transformer_heads"],
            "action_emb_dim": cfg["action_emb_dim"],
            "observation_emb_dim": cfg["observation_emb_dim"],
            "reward_emb_dim": cfg["reward_emb_dim"],
            "batch_size": cfg["batch_size"],
            "norm_obs": cfg["norm_obs"],
            "norm_acs": cfg["norm_acs"],
            "inner_ep_pos_enc": cfg["inner_ep_pos_enc"],
        },
        "source_line_anchors": {
            "encoder_cat": _find_line(ENC, r"sar_emb = torch\.cat"),
            "mse_loss": _find_line(HEAD, r"F\.mse_loss"),
            "alibi_class": _find_line(MODEL, r"class FlashAliBiCausalSelfAttention"),
            "vintix_forward": _find_line(VINTIX_PY, r"def forward\("),
            "collect_epsilon": _find_line(COLLECT_AD, r"scheduled_epsilon"),
            "collect_ppo_history": _find_line(COLLECT_PPO, r"learning history"),
        },
        "rows": rows,
        "n_rows": len(rows),
    }
    out_json = RES / "d1_paper_code_map.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out_md} ({len(rows)} rows)")
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
