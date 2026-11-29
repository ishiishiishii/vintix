# AD / Vintix 論文 ↔ 本リポコード対応（D1）

## 参照論文
- Laskin et al., In-context RL with Algorithm Distillation (ICLR 2023): https://arxiv.org/abs/2210.14215
- Vintix: Action Model via In-Context Reinforcement Learning (arXiv:2501.19400): https://arxiv.org/abs/2501.19400

## 一言まとめ
- 本リポの歩行 AD モデルは **Vintix 実装**（AD のクロスドメイン／連続行動版）。
- AD 原論文との主な差: **1 step=1 トークン（SAR スタック）**、損失は **MSE**、位置は **ALiBi**。
- データ収集は (A) ε ノイズ蒸留（既存 4 機軌跡）と (B) 真の PPO 履歴（#11 DR）の 2 系統。
- 本線ハイパー: context_len=**1024**, hidden=**256**, depth=**3**, heads=**4**, batch=**4**（`configs/train_config.yaml`）。

## 対応表

| 項目 | 論文の記述 | 本リポのコード | 対応 |
|------|------------|----------------|------|
| 目的・枠組み | AD: 学習履歴を因果 Transformer で次行動予測し、パラメータ更新なしの in-context 方策改善を蒸留する | 本リポの歩行 AD は **Vintix 実装** (`vintix_go2/vintix/vintix.py` の `Vintix`)。 encoder → Transformer → head。 forward: L88 | 対応（Vintix = AD のクロスドメイン実装） |
| 履歴データの集め方 | AD: ソース RL（例: PPO）の真の学習履歴。Vintix: Continuous Noise Distillation（ε を徐々に下げた近似上達軌跡）も提案 | (A) 4 機歩行データ: `vintix_go2/scripts/collect_ad_data_parallel.py` の ε スケジュール（`scheduled_epsilon` L149；noise-free fraction 等）。(B) DR #11: `vintix_go2/dr_robots_multiseed_history/collect.py` で **真の PPO 学習履歴**（L2 付近） | 両方あり（用途で使い分け） |
| トークン化 | AD: S / A / R を**別トークン**。Vintix: prev_a・prev_r・obs を **1 トークンにスタック**（文脈を約 3 倍長く取れる） | `IndividualTaskEncoderNew` (`vintix_go2/vintix/nn/individual_task_encoder.py` docstring L312)。実装の cat 順は `[acs_emb, rews_emb, obs_emb]`（L511）。docstring の X 表記は `(prev_rew, prev_acs, obs)`（L314）＝意味の並びと cat 軸順は一致しないが、いずれも同一トークンへ連結 | Vintix 方式（1 step = 1 token） |
| 予測ターゲット・損失 | AD: 離散行動の NLL。Vintix: 連続行動の **MSE**（次行動予測） | `multitask_action_loss` (`vintix_go2/vintix/nn/individual_task_head.py` L249): `F.mse_loss`。学習ループ: `vintix_go2/vintix/training/utils/train_utils.py` | Vintix（連続 MSE） |
| 入出力アライメント | Vintix / AD: 履歴条件付きで現在観測に対する行動を予測。return-to-go は条件にしない | DataLoader が `prev_action` / `prev_reward` を 1 step ずらす（`vintix_go2/vintix/data/torch_dataloaders.py` L325）。エピソード先頭 (`step_num==0`) は prev 埋め込みを padding（`vintix_go2/vintix/nn/individual_task_encoder.py` encode_traj） | 対応 |
| エンコーダ／デコーダ分担 | Vintix: 観測・行動次元が同じ **group** ごとに個別 encoder/decoder MLP。タスク ID は渡さず group（次元・意味の共有）のみ | `obs_encoders` / `acs_encoders` / `rews_encoders` と `acs_decoders` が `group_name` キーの ModuleDict。本実験の `all_onegroup_config.yaml` は 4 機とも `quadruped_locomotion`（同一 group） | 対応（本線は 1 group） |
| Transformer 骨格 | 因果 Transformer。Vintix: **ALiBi**＋KV-cache（絶対位置はスライド窓と相性が悪い） | `FlashAliBiCausalSelfAttention` (`vintix_go2/vintix/nn/model.py` L19)。深さ/幅は設定: depth=3、heads=4、hidden=256、context_len=1024 | 対応（本線は小型: depth 3 / dim 256 / L=1024） |
| 埋め込み次元 | Vintix 公式学習は大規模（論文: L=8192 等）。本リポ歩行は軽量設定 | `vintix_go2/configs/train_config.yaml`: action/obs/reward emb = 127+127+2=256。norm_obs=True、norm_acs=False、inner_ep_pos_enc=False | 設計対応・サイズは縮小 |
| 正規化 | Vintix: 観測正規化＋タスク別 reward_scale。生の値でタスクが区別されにくくし、文脈に頼らせる | 観測: `norm_obs` で mean/std（encoder）。報酬: `reward_scale * prev_reward` のみ（mean/std なし；C3 で確認）。行動: 既定 `norm_acs=False` | 対応（報酬は scale のみ） |
| 推論（cold start / 文脈更新） | 空文脈から逐次ロールアウトし、遷移を文脈に追加。窓超過で古いトークンを落とす | `reset_model` L264 / `get_action` L154（`vintix_go2/vintix/vintix.py`）。KV-cache 対応 | 対応 |
| 本リポ独自拡張 | Vintix 原論文には身体ベクトル条件付けは無い | `body_conditioning` / `BodyParamEncoder`（`vintix_go2/vintix/nn/individual_task_encoder.py`）。有効時は body トークンを先頭に prepend | 拡張（embodiment 実験用） |
| マルチタスク設定（本線） | Vintix: 複数ドメイン・複数タスクを横断学習 | `vintix_go2/configs/all_onegroup_config.yaml`: go1/go2/a1/minicheetah_walking_ad、同一 group。reward_scale は全機 1.0 | ドメイン内マルチロボット（クロスドメインではない） |

## 読み取り時の注意
- docstring の `(prev_rew, prev_acs, obs)` と `torch.cat([acs, rews, obs])` の**軸順**は一致しない。 意味上は「前報酬・前行動・現観測 → 現行動」で揃っている（C1 と同じ）。
- 公式 Vintix 論文の L=8192 / 8×H100 とはサイズが違う。比較実験では本リポの `train_config.yaml` を正とする。
- `body_conditioning` は論文外の拡張。標準の all-onegroup 学習では通常オフ。

生成: `scripts/d1_paper_code_map.py`（2026-11-29 20:51 UTC）
