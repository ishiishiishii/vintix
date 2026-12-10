# PPO 指令速度レンジ学習（#34）

Issue: [#34](https://github.com/ishiishiishii/vintix/issues/34)  
ブランチ: `exp/ppo-cmd-range`

## 目的

公開 RL 多数派に合わせ、指令を **前後・左右・ヨー角速度の範囲学習**にした専門家を作り、固定 0.5 m/s 本線と比較・動画確認する。続けて他機体へ展開し、高さ・姿勢などのパラメータ探索へ進む。

## 文献・設計（実装前）

| 論文・実装 | 変える量 | 指標 | 本実験への採否 |
|------------|----------|------|----------------|
| legged_gym / unitree_rl_gym 親 cfg | vx/vy ∈[-1,1], yaw∈[-1,1] | 追従報酬 | **採用**（第一候補） |
| HIMLoco | 同系 ±1（yaw より広い例あり） | 同上 | 参考 |
| MorFiC 共有 cfg | vx/vy ∈[-0.6,0.6], yaw∈[-1,1] | 多機体 | 第二候補（今回は不採用） |
| PARAMETER_DESIGN.md | 単一点 vs 範囲の使い分け | 専門家品質 | 評価は単一点も残す |
| Walk These Ways / 速度追従論文群 | 指令スイープ・RMSE | 追従 | 動画条件の参考 |

## 合意した設定（Go2 第1弾）

| 項目 | 値 |
|------|-----|
| 指令 | vx/vy/yaw = **[-1,1]/[-1,1]/[-1,1]** |
| `max_iterations` | **1000** → 最終 **`model_999.pt`**（「N 回」= `model_{N-1}`） |
| 保存 | `save_interval=100` + **`--save_one_based`** → `model_99,199,…,999` |
| 並列環境 | **4096** |
| ログ名 | `Genesis/logs/go2-walking-cmdpm1/`（本線 `go2-walking` は触らない） |
| メトリクス | TensorBoard（PPO 標準）。W&B は本入口非対応 |

## 完了条件（Go2）

- [x] 学習完了（`model_999.pt`）
- [x] 収束 ckpt 選定（TB `Train/mean_reward` の後半窓で最良 → `model_999.pt`、mean_reward **14.76**）
- [x] 動画: ランダム指令 / 前進 1.0 m/s のみ（`figures/videos/go2_*.mp4`）
- [x] Notion レポート更新（中間・2026-12-09／最終・2026-12-10）

## その後（パイプライン）

1. 他ロボット（go1, minicheetah, a1, aliengo, b1, anymalb, anymalc）も同じ指令レンジで 1000 iter
2. 各機体で高さ・デフォルト姿勢などのパラメータ探索

### 最終判定（2026-12-10・8 機 train+動画完了）

| 機体 | 収束 iter | mean reward | エピソード長 | 判定 |
|------|-----------|-------------|--------------|------|
| Aliengo | 999 | **18.49** | **991** | 成功 |
| Go2 | 999 | **14.76** | **997** | 成功 |
| A1 | 999 | **14.04** | **987** | 成功 |
| ANYmal-B | 999 | **12.31** | **948** | 成功 |
| ANYmal-C | 999 | **11.60** | **932** | 成功 |
| B1 | 999 | 1.38 | 346 | 失敗寄り |
| Mini Cheetah | 899 | 0.20 | 42 | 失敗 |
| Go1 | 899 | -0.02 | **4** | 失敗 |

- 本線固定 0.5 の `go1-walking` は最終 reward≈**22.3**・ep_len≈**1001**（対照）。
- 図: `figures/cmdpm1_train_curves_all8.png` / `figures/cmdpm1_final_reward_eplen_bars.png`
- 要約: `results/final_pipeline_summary.json`。`PIPELINE_ROBOTS_DONE`（2026-12-09 21:11 UTC）

## 実行

```bash
# #11 collect が STOP 後に GPU 空いてから
bash vintix_go2/ppo_cmd_range/run_pipeline.sh
```

## 実行ログ


### 2026-12-10 11:30 JST — 8 機一巡完了・最終集計（#11 再開）
- **結果:** 成功 5（Aliengo/Go2/A1/ANYmal-B/C）、失敗寄り 1（B1）、失敗 2（Go1/Mini Cheetah）。pipeline は 2026-12-09 21:11 UTC で `PIPELINE_ROBOTS_DONE`。
- **考察:** 公開 RL 互換 ±1 は全機一律では危険。大型〜中型の一部は高原に乗るが、Go1/MC は即失敗、B1 は半端な長さで歩行不成。
- **実行内容:** 最終 JSON・全機学習曲線・棒グラフを作成。Notion/#34 を最終更新。`STOP` 解除して #11 seed5 収集再開。
- **次:** Go1/MC/B1 の再学習レンジと高さ・姿勢探索は判断待ち。#11 seed5 残り ≈39 体。


### 2026-12-09 22:30 JST — 中間集計（Go2/Go1/MC/A1 完了・Aliengo 学習中）
- **結果:** Go2・A1 は ±1 で高原（reward≈14、ep_len≈1000）。Go1 は ep_len=4 で崩壊。Mini Cheetah は ep_len≈40 で失敗寄り。
- **進行:** pipeline PID **192806**、Aliengo≈435/1000。残り b1 / anymalb / anymalc。見込み ≈**+5 h**（≈2026-12-09 18:20 UTC）。
- **#11:** STOP 継続（seed5 **61**/100）。
- **成果物:** `results/mid_pipeline_summary.json`、学習曲線図、各 `*_converged_ckpt.json`、動画 8 本（ローカル）。

### 2026-12-09 — 着手
- #11 collect に `STOP`（現行 `dr_narrow_seed061` seed5 完了後に停止）
- `run_pipeline.sh` 待機起動（pid は `logs/pipeline.pid`）
- Notion: https://app.notion.com/p/34-PPO-Go2-431d65e6123f8167a305e0b2bda0670b
- autopilot: ON（待機 8h 既定）
