# PPO専門家の期待性能調査（机上・一次整理）
Issue: [#32](https://github.com/ishiishiishii/vintix/issues/32)
Notion: https://app.notion.com/p/PPO-42ad65e6123f81008f0dec2b9f964c76

合格線（#16）: 完走 **≥95%**、指令比 **≥80%**、動画で歩行が分かる。

## 拡充機（#16 最終採用・2026-11-25）

正本: `vintix_go2/robot_eval_expansion/EXPERT_QUALITY.md` の「採用」節。短評価は 10 env × 1000 step。合格線: 完走 ≥95%・指令比 ≥80%。

| 機体 | ckpt | 指令vx | 完走率 | 実測vx | 指令比 | 報酬 | 動画 |
|---|---|---:|---:|---:|---:|---:|---|
| Aliengo（**#16 採用**） | `.../aliengo-walking-morfic/model_300.pt` | 0.5 | 100% | 0.486 | **97.3%** | 20.73 | aliengo_morfic_walk_model300_forward.mp4 |
| ANYmal-B（**#16 採用**） | `.../anymalb-walking-morfic/model_300.pt` | 0.5 | 100% | 0.503 | **100.6%** | 18.02 | anymalb_morfic_walk_model300.mp4 |
| B1（**#16 採用**） | `.../b1-walking-morfic/model_900.pt` | 0.5 | 100% | 0.493 | **98.6%** | 15.52 | b1_morfic901_walk_model900.mp4 |
| Spot（**#16 採用**） | `.../spot-walking-isaac/model_600.pt` | 0.7 | 100% | 0.681 | **97.2%** | 20.30 | spot_isaac601_walk_model600.mp4 |
| Laikago（**#16 採用**） | `.../laikago-walking-unitree/model_300.pt` | 0.4 | 100% | 0.397 | 99.3% | 21.31 | laikago_unitree_walk_model300.mp4 |

途中経過（採用ではない・参考）:

| 機体 | ckpt | 指令vx | 完走率 | 実測vx | 指令比 | 報酬 |
|---|---|---:|---:|---:|---:|---:|
| Aliengo 旧 | `.../aliengo-walking/model_300.pt` | 0.5 | 100% | 0.494 | 98.8% | 22.64 |
| ANYmal-B kp40 | `.../anymalb-walking-kp40/model_300.pt` | 0.6 | 100% | 0.568 | 94.6% | 18.13 |
| Spot mid07 | `.../spot-walking-mid07/model_300.pt` | 0.7 | 100% | 0.691 | 98.7% | 19.08 |
| B1 mid05 | `.../b1-walking-mid05/model_300.pt` | 0.5 | 100% | 0.302 | 60.4% | 6.35 |

出典 JSON: `aliengo_morfic_expert_quality.json` / `anymalb_morfic_expert_quality.json` / `b1_morfic901_expert_quality.json` / `spot_isaac601_expert_quality.json` / `laikago_unitree_expert_quality.json`。一次 CSV は `existing_quality_table.csv`。

Aliengo 採用本の別計測: 前進のみ 1 env × 500 step では指令比 **88.7%**（`aliengo_morfic_expert_quality_forward.json`）。JSON の `pass_speed=False` は旧 90% 線。現行 80% 線では超える。本表の主値は他機と同じ 10 env × 1000 step の **97.3%**。

## 既存 4 機（体スケール評価の Expert・質量 1.0×・10 seed）
出典: `robot_body_scale_zeroshot/results/{go2,a1,minicheetah}/expert/mass/s1p000_seed*`、
`go1_body_scale_zeroshot/results/expert/mass/s1p000_seed*`（`*_episodes.csv` + `point.json`）。
指令は各学習 cfg の単一点 **0.5 m/s**（`lin_vel_x_range=[0.5,0.5]`）。
体スケール episodes CSV に前進速度列は無い → 指令比は `eval_expert_quality.py`（Go1/Go2）と実験ディレクトリ側ラッパ（A1/MC）で短評価。

### 完走・報酬・指令比（更新 2026-12-16）

| 機体 | ckpt | 指令vx | 完走率 | 平均報酬/ep | 実測vx | 指令比 | 80%線 |
|---|---|---:|---:|---:|---:|---:|---|
| Go1 | `model_2000.pt` | 0.5 | **100%** | **22.55** | **0.492** | **98.3%** | 合格 |
| Go2 | `model_300.pt` | 0.5 | **100%** | **21.36** | **0.487** | **97.5%** | 合格 |
| A1 | `model_350.pt` | 0.5 | **100%** | **20.86** | **0.486** | **97.1%** | 合格 |
| Mini Cheetah | `model_2990.pt` | 0.5 | **100%** | **21.06** | **0.486** | **97.2%** | 合格 |

判定メモ:
- 既存4機はすべて完走 ≥95% かつ指令比 ≥80% を満たす（短評価: num_envs=10・1000 step・cmd=0.5）。
- JSON: `results/{go1,go2,a1,minicheetah}_speed_ratio.json`。A1/MC は実験ディレクトリ側ラッパ `eval_speed_ratio_a1_mc.py`（共通 `eval_expert_quality.py` の map は未変更）。
- 体スケール由来の完走・報酬（10 seed）は別計測。上表の完走・報酬は短評価 1 回の参考値。体スケール側は Go1 **99.9%**±0.3 / MC **98.8%**±1.3 など。

### 補助（学習末の追従報酬・m/s ではない）
TensorBoard `Episode/rew_tracking_lin_vel` 最終値（学習ログ。評価の指令比とは別指標）:

| 機体 | step | rew_tracking_lin_vel |
|---|---:|---:|
| Go1 | 2000 | 0.991 |
| Go2 | 1000 | 0.988 |
| A1 | 353 | 0.990 |
| Mini Cheetah | 2990 | 0.987 |

学習中は指令追従報酬が高いが、**Expert 品質の合格線は評価時の平均前進速度／指令**で見る（拡充機と同じ `eval_expert_quality.py`）。

参考（速度列がある別表）: Go1 質量 1.0× の **Vintix** 前進 ≈0.40 m/s（`go1_body_scale_zeroshot/figures/summary_table_20261104.md`）。Expert の同定義 m/s は未再集計。

### GPU 短評価コマンド（実施済み / 実施中）
```bash
# Go1 / Go2（共通スクリプト）— 完了
bash vintix_go2/expert_quality_survey/run_existing4_speed_ratio.sh

# A1 / Mini Cheetah（実験ディレクトリ側ラッパ・共通 map は未変更）— 完了
bash vintix_go2/expert_quality_survey/run_a1_mc_speed_ratio.sh
```

## 論文・公式の期待速度（机上・2026-12-02）
出典の正本: `vintix_go2/robot_eval_expansion/PARAMETER_DESIGN.md`（2026-11-24 再監査）。
ここでの「期待」はカタログ最大速度ではなく、**専門家の単一点指令を選ぶときの文献帯**。

| 機体 | 文献・公式の速度帯（要約） | 本リポ採用の評価指令 | 差の読み |
|---|---|---:|---|
| Go1 / Go2 / A1 / Mini Cheetah | 本線は固定巡航 **0.5 m/s**（Go2 公式 vmax は 2.5–3.7。RL cfg は ±1 系が多い） | **0.5** | 本線比較用の共通点。カタログ最大とは別物 |
| Aliengo | 公式 vmax >1.5。HIMLoco/慣用で巡航 ≈0.5·vmax→**0.75**。MorFiC 共有帯は ±0.6 | 品質評価は **0.5**（採用 ckpt） | 採用本の 10 env 実測 0.486 は指令 0.5 に近い。前進のみ短計測は 0.444 |
| B1 | 安定最大歩行 **1.2**。RL 学習帯 ±1。採用巡航案 **0.60**、matched **0.50** | **採用** morfic901 評価 **0.5**（旧 mid05 も 0.5） | 採用本の実測 0.493 → 指令比 **98.6%**。旧 mid05 は 0.302（≈60%）で文献巡航より遅い |
| ANYmal-B | Hutter: walk≈0.3 / trot≈0.8。SubT 実運用 ≈±0.45。採用巡航 **0.60** | **0.6** | 実測 0.568 ≈指令。中間巡航として妥当 |
| Spot | IFU: Slow **0.5** / Med **0.9** / Fast **1.6**。最大 1.6 | mid07 評価 **0.7** | 実測 0.691。Med よりやや遅いが Slow–Med のあいだ |
| Laikago | 報道 vmax ≈0.8。公開 RL 単一点は弱根拠。採用 **0.40** | **0.4** | 実測 0.397 ≈指令（Unitree URDF 本のみ） |

解釈メモ:
- 「期待性能に達しているか」は **カタログ vmax との比**ではなく、**(a) 自前合格線（完走≥95%・指令比≥80%）** と **(b) 採用した単一点指令がその機体の文献帯に入っているか** の二段で書く。
- 既存4機は (a)(b) とも満たす（指令比 97.1–98.3%）。
- 拡充 5 機の **#16 最終採用本**も (a) を満たす。指令比は Aliengo **97.3%** / ANYmal-B **100.6%** / B1 **98.6%** / Spot **97.2%** / Laikago **99.3%**（いずれも 10 env × 1000 step）。
- 旧 Aliengo / kp40 / mid07 / mid05 は途中経過の参考行。

## 注意（一次読み）
- **B1 の 80% 線問題は、採用 ckpt の取り違えだった（2026-12-17 机上訂正）。**
  - 旧: `b1-walking-mid05/model_300.pt` … 指令比 **60.4%**（当時の合格線 60% 時代に暫定採用）
  - **#16 最終採用:** `b1-walking-morfic/model_900.pt` … 完走 **100%**、指令比 **98.6%**、報酬 15.52（`results/b1_morfic901_expert_quality.json`）
  - 論文・品質表で B1 を書くときは **morfic901 を正**とし、mid05 は「閾値引き上げ前の途中経過」と注記する。
- Laikago は Unitree URDF 採用本だけが完走 100%。Y-up 系は全滅（#23 later）。
- 既存4機の指令比短評価は完了（すべて ≥97%）。
- **2026-12-19:** #32 下書きの拡充機表が、B1 以外でも途中 ckpt のままだった。Aliengo 旧 / ANYmal-B kp40 / Spot mid07 は #16 の途中合格。最終採用は morfic / isaac601。定量の合否（80% 線）は最終採用本でも維持。

## 既存4機・見た目確認用動画（机上・2026-12-19）

定量（完走・指令比）は合格済み。見た目合否はユーザー判断（エージェントは断定しない）。

| 機体 | 推奨動画 | 備考 |
|------|----------|------|
| Go1 | `go1_body_scale_zeroshot/figures/demo_videos/go1_expert_mass_s1p000_nominal.mp4` | 寄りカメラ。脚が見える |
| Go2 | `isciia_presentation/videos/opening_go2_expert_on_go2.mp4` | 寄りカメラ。脚が見える |
| A1 | `expert_quality_survey/figures/videos/a1_expert_follow_cam.mp4` | 寄りカメラ。脚が見える。旧 `Expert_result/unitreea1/expert_unitreea1.mp4` は遠景 |
| Mini Cheetah | `expert_quality_survey/figures/videos/minicheetah_expert_follow_cam.mp4` | 寄りカメラ。脚が見える。旧 `Expert_result/minicheetah/expert_minicheetah.mp4` は遠景 |

## 拡充機・最終採用 ckpt の動画リスト（机上・ユーザー確認用）

パスはすべて `vintix_go2/robot_eval_expansion/figures/videos/` 配下。見た目の合否はユーザー判断（エージェントは断定しない）。

| 機体 | 採用動画 | 見る観点（短く） |
|------|----------|------------------|
| Aliengo | `aliengo_morfic_walk_model300_forward.mp4` | 寄り。旧 `aliengo_walk_model300.mp4` は白い塊で脚が見えない |
| ANYmal-B | `anymalb_morfic_walk_model300.mp4` | #16 最終採用。kp40 動画は途中経過 |
| B1 | `b1_morfic901_walk_model900.mp4` | #16 採用本（指令比≈98.6%） |
| Spot | `spot_isaac601_walk_model600.mp4` | #16 最終採用。mid07 動画は遠景の途中経過 |
| Laikago | `laikago_unitree_walk_model300.mp4` | Unitree URDF 本のみ |

## 静止画メモ（ffmpeg・合否は断定しない）

出典フレーム: `expert_quality_survey/figures/`。動画本体は git 管理外。

| 機体 | フレーム | 見えたこと |
|------|----------|------------|
| Aliengo 旧動画 | `aliengo_old_walk_model300_mesh_broken_t1p5.png` | 白い胴体だけ。脚が見えない |
| Aliengo 採用 | `aliengo_morfic_forward_adopted_t1p5.png` | 4 脚が見える。胴はおおむね水平 |
| ANYmal-B 採用 | `anymalb_morfic_adopted_t2p0.png` | 4 脚が見える。胴はおおむね水平 |
| Spot 採用 | `spot_isaac601_adopted_t2p0.png` | 4 脚が見える。胴はおおむね水平 |
| B1 採用 | `b1_morfic901_adopted_t1p5.png` | 4 脚が見える。胴はおおむね水平 |
| Laikago 採用 | `laikago_unitree_adopted_t1p5.png` | 4 脚が見える。胴はおおむね水平 |
| A1 旧遠景 | `a1_expert_distant_camera_t1p5.png` | 機体が画面内で小さい |
| Mini Cheetah 旧遠景 | `minicheetah_expert_distant_camera_t1p5.png` | 機体が画面内で小さい |
| A1 寄り | `a1_expert_follow_cam_t1p5.png` | 機体が大きく写る。胴と複数の脚が見える。旧遠景より追いやすい |
| Mini Cheetah 寄り | `minicheetah_expert_follow_cam_t1p5.png` | 4 脚が見える。胴はおおむね水平 |

## 次
- **完了（2026-12-15 21:30–23:42 UTC）:** 既存4機の指令比短評価。Go1 **98.3%** / Go2 **97.5%** / A1 **97.1%** / Mini Cheetah **97.2%**（いずれも完走 100%、合格線超え）
- **完了（2026-12-17 机上）:** B1 の定量判定を #16 採用本（morfic901・指令比 **98.6%**）に揃えた。80% 線での「B1 不合格」表記は不要
- **完了（2026-12-19 机上）:** 既存4機の見た目確認用パスを上表に追加（新規録画なし）
- **完了（2026-12-19 机上）:** 拡充機の定量表と動画パスを #16 最終採用本に揃えた。旧 Aliengo 動画はメッシュ崩れ。A1/MC は寄り動画が既存ファイルに無い
- 上の動画リストをユーザーが確認したら、見た目メモを本下書きと Notion に追記（残り判断）
- **完了（2026-12-19 12:16–12:18 UTC）:** A1 / Mini Cheetah の寄りカメラ動画を再録画。1 env × 1000 step、指令 0.5 m/s。A1 完走 100%・指令比 **97.1%**、Mini Cheetah 完走 100%・指令比 **96.4%**。静止画では脚が見える（Mini Cheetah は 4 脚を識別できる）。見た目合否はユーザー判断
- 上の動画リストをユーザーが確認したら、見た目メモを本下書きと Notion に追記（残り判断）
