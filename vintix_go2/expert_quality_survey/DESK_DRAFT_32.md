# PPO専門家の期待性能調査（机上・一次整理）
Issue: [#32](https://github.com/ishiishiishii/vintix/issues/32)
Notion: https://app.notion.com/p/PPO-42ad65e6123f81008f0dec2b9f964c76

合格線（#16）: 完走 **≥95%**、指令比 **≥80%**、動画で歩行が分かる。

## 拡充機（既存 quality JSON・採用寄り）
| 機体 | ckpt | 指令vx | 完走率 | 実測vx | 指令比 | 報酬 | 動画 |
|---|---|---:|---:|---:|---:|---:|---|
| Aliengo | `robot_eval_expansion/logs/aliengo-walking/model_300.pt` | 0.5 | 100% | 0.494 | 98.8% | 22.64 | figures/videos/aliengo_walk_model300.mp4 |
| ANYmal-B | `.../anymalb-walking-kp40/model_300.pt` | 0.6 | 100% | 0.568 | 94.6% | 18.13 | anymalb_kp40_walk_model300.mp4 |
| B1 | `.../b1-walking-mid05/model_300.pt` | 0.5 | 100% | 0.302 | 60.4% | 6.35 | b1_mid05_walk_model300.mp4 |
| Laikago | `.../laikago-walking-unitree/model_300.pt` | 0.4 | 100% | 0.397 | 99.3% | 21.31 | laikago_unitree_walk_model300.mp4 |
| Spot | `.../spot-walking-mid07/model_300.pt` | 0.7 | 100% | 0.691 | 98.7% | 19.08 | spot_mid07_walk_model300.mp4 |

出典 JSON: `vintix_go2/robot_eval_expansion/results/*_expert_quality.json`（一次表は `existing_quality_table.csv`）。

## 既存 4 機（机上で拾えたもの）
| 機体 | ckpt | 出典 | 完走率 | 前進速度の目安 | 備考 |
|---|---|---|---:|---:|---|
| Go1 | `Genesis/logs/go1-walking/model_2000.pt` | `go1_body_scale_zeroshot` 質量1.0× expert 10 seed | ≈99.9% | 表の Vintix/Expert 列で ≈0.40 m/s | 体スケール評価で使う本。#31 比較 PPO は **model_300** 側 |
| Go1 | `.../go1-walking/model_300.pt` | AD 収集デフォルト | 未再測 | — | #31 と同系。短評価を後で揃える |
| Go2 | `Genesis/logs/go2-walking/model_*.pt` | 同形式 quality JSON なし | 未整理 | — | 評価ログ／`save` 結果から埋めるか短評価 |
| A1 | `Genesis/logs/a1-walking/model_*.pt` | 同上 | 未整理 | — | 同上 |
| Mini Cheetah | `Genesis/logs/minicheetah-walking/model_*.pt` | 同上 | 未整理 | — | 同上 |

Go1 の表出典: `vintix_go2/go1_body_scale_zeroshot/figures/summary_table_20261104.md`（質量 1.0×、Expert 完走 ≈99.9%、前進 ≈0.40 m/s）。

## 注意（一次読み）
- B1 mid05 は完走 100% だが指令比 ≈60%（#16 の現行 80% 線では不合格寄り）。動画確認と、閾値を 80% に揃えた再判定が必要。
- Laikago は Unitree URDF 採用本だけが完走 100%。Y-up 系は全滅（#23 later）。
- 既存 4 機は拡充ディレクトリに同形式 JSON がほぼ無い。論文・公式の「期待速度」列はまだ未記入。

## 次
- Go2 / A1 / Mini Cheetah の短評価（または既存ログ抽出）で表を埋める（GPU 区切りで可）
- 論文・公式の期待速度／報酬の出典を付ける
- B1 を 80% 線で不合格と書くか、採用経緯（当時 60%）を注記するかは判断待ち（`needs-decision`）
