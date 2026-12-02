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

## 既存 4 機（体スケール評価の Expert・質量 1.0×・10 seed）
出典: `robot_body_scale_zeroshot/results/{go2,a1,minicheetah}/expert/mass/s1p000_seed*`、
`go1_body_scale_zeroshot/results/expert/mass/s1p000_seed*`（episodes CSV）。
指令は各 `Genesis/logs/<robot>-walking/cfgs.pkl` の `lin_vel_x_range=[0.5,0.5]`。
実測前進速度はこの CSV に無い（指令比は未算出）。

| 機体 | ckpt | 指令vx | 完走率（frac） | 平均報酬/ep | 備考 |
|---|---|---:|---:|---:|---|
| Go1 | `Genesis/logs/go1-walking/model_2000.pt` | 0.5 | **99.9%**±0.3 | 22.48 | 体スケール本線の Expert。#31 比較 PPO は model_300 側 |
| Go2 | `Genesis/logs/go2-walking/model_300.pt` | 0.5 | **100%** | 21.33 | 完走は合格線以上。指令比は要短評価 |
| A1 | `Genesis/logs/a1-walking/model_350.pt` | 0.5 | **100%** | 20.86 | 同上 |
| Mini Cheetah | `Genesis/logs/minicheetah-walking/model_2990.pt` | 0.5 | **98.8%**±1.3 | 20.80 | 完走は ≥95%。指令比は要短評価 |

参考（速度列がある別表）: Go1 質量 1.0× の Vintix 前進 ≈0.40 m/s（`go1_body_scale_zeroshot/figures/summary_table_20261104.md`）。Expert の同定義 m/s は未再集計。

## 論文・公式の期待速度（机上・2026-12-02）
出典の正本: `vintix_go2/robot_eval_expansion/PARAMETER_DESIGN.md`（2026-11-24 再監査）。
ここでの「期待」はカタログ最大速度ではなく、**専門家の単一点指令を選ぶときの文献帯**。

| 機体 | 文献・公式の速度帯（要約） | 本リポ採用の評価指令 | 差の読み |
|---|---|---:|---|
| Go1 / Go2 / A1 / Mini Cheetah | 本線は固定巡航 **0.5 m/s**（Go2 公式 vmax は 2.5–3.7。RL cfg は ±1 系が多い） | **0.5** | 本線比較用の共通点。カタログ最大とは別物 |
| Aliengo | 公式 vmax >1.5。HIMLoco/慣用で巡航 ≈0.5·vmax→**0.75**。MorFiC 共有帯は ±0.6 | 品質評価は **0.5**（採用 ckpt） | 実測 0.494 は matched 0.5 にほぼ一致 |
| B1 | 安定最大歩行 **1.2**。RL 学習帯 ±1。採用巡航案 **0.60**、matched **0.50** | mid05 評価 **0.5** | 実測 0.302 → 指令比 ≈60%。文献巡航より遅い |
| ANYmal-B | Hutter: walk≈0.3 / trot≈0.8。SubT 実運用 ≈±0.45。採用巡航 **0.60** | **0.6** | 実測 0.568 ≈指令。中間巡航として妥当 |
| Spot | IFU: Slow **0.5** / Med **0.9** / Fast **1.6**。最大 1.6 | mid07 評価 **0.7** | 実測 0.691。Med よりやや遅いが Slow–Med のあいだ |
| Laikago | 報道 vmax ≈0.8。公開 RL 単一点は弱根拠。採用 **0.40** | **0.4** | 実測 0.397 ≈指令（Unitree URDF 本のみ） |

解釈メモ:
- 「期待性能に達しているか」は **カタログ vmax との比**ではなく、**(a) 自前合格線（完走≥95%・指令比≥80%）** と **(b) 採用した単一点指令がその機体の文献帯に入っているか** の二段で書く。
- 既存4機は (b) として 0.5 m/s 巡航は本線・比較用として妥当。足りないのは (a) の指令比実測。
- B1 だけ (a) で現行 80% 線を下回る（60.4%）。文献の 0.5–0.6 巡航帯にも届いていない。

## 注意（一次読み）
- B1 mid05 は完走 100% だが指令比 ≈60%（#16 の現行 80% 線では不合格寄り）。当時の採用は閾値 60% 時代。扱いを判断待ち。
- Laikago は Unitree URDF 採用本だけが完走 100%。Y-up 系は全滅（#23 later）。
- 既存 4 機の完走と文献期待速度は埋まった。指令比は短評価待ち。

## 次
- GPU 区切りで既存 4 機の短評価（`expert_quality` と同プロトコル）→ 指令比を埋める
- B1 を 80% 線で不合格と書くか、採用経緯（当時 60%）を注記するかは判断待ち（`needs-decision`）
