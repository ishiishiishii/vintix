# AD 観測正規化の具体内容

## 結論
- 正規化するのは **33 次元の `proprio_observation`（タスクごと）**。
- 使う統計はそのタスクの軌道全体から計算した **`obs_mean` / `obs_std`（各 33 次元）**。
- 式: `obs' = (obs - obs_mean) / (obs_std + 1e-6)`（要素ごと）。
- 本線は行動を正規化しない。報酬は `reward_scale`（通常 1.0）のみ。

## 統計は「何の」平均・分散か
- **対象データ:** そのロボットの AD 用 H5 に入っている **全遷移**（学習序盤のノイズ多め区間も含む）。
- **単位:** 環境が `obs_scales` を掛けたあとの値（H5 に保存されているものと同じ）。
- **粒度:** タスク名ごと（例: `go2_walking_ad`）。次元ごとに独立。
- **保存場所:**
  1. 収集時 sidecar JSON（例: `data/go2_trajectories/data_1M/trajectories_env_0000.json`）
  2. 学習時に全 H5 から再集計してモデルメタデータへ（`train_utils`）

注意: 表の「学習後半」統計とは母集団が違う。正規化用 μ/σ は **全履歴**、専門家の歩き方の表は **後半チャンク**。

## Go2 の具体例（env_0000 sidecar）
`total_transitions ≈ 1,000,922`

| 次元 | 意味（スケール後） | obs_mean | obs_std |
|------|-------------------|---------:|--------:|
| 0–2 | ang_vel ×0.25 | ≈0 / −0.01 / −0.003 | 0.19 / 0.16 / 0.07 |
| 3–5 | projected gravity | 0.017 / 0.017 / −0.997 | 0.055 / 0.047 / ≈0 |
| 6–8 | commands ×(2,2,0.25) | 1.0 / 0 / 0 | ≈0.001 / 0 / 0 |
| 9–20 | dof_pos − default | （関節ごと） | （関節ごと） |
| 21–32 | dof_vel ×0.05 | （関節ごと） | （関節ごと） |

例: 観測スロット 0 が 0.10 なら  
`(0.10 − (−0.0004)) / (0.1858 + 1e-6) ≈ 0.54` がネットワーク入力。

## 実装
- フラグ: `norm_obs: True`, `norm_acs: False`（`configs/train_config.yaml`）
- 適用箇所: `vintix/nn/individual_task_encoder.py` の `encode_traj`
- 推論: 同じ mean/std。未知機体では既知タスクの mean/std 平均を使う場合あり（`save_vintix.py`）
