# PPO 専門家の期待性能調査（#32）

Issue: [#32](https://github.com/ishiishiishii/vintix/issues/32)  
Notion: [PPO専門家の期待性能調査](https://app.notion.com/p/PPO-42ad65e6123f81008f0dec2b9f964c76)  
下書き正本: `DESK_DRAFT_32.md`

## 目的

手元の PPO 専門家が、完走率・指令速度比・文献の巡航帯で期待水準に達しているかを事実確認する。

合格線（#16）: 完走 **≥95%**、指令比 **≥80%**、動画で歩行が分かる。

## 短評価の出し方

```bash
# Go1 / Go2（共通 eval_expert_quality.py）
bash vintix_go2/expert_quality_survey/run_existing4_speed_ratio.sh

# A1 / Mini Cheetah（実験ディレクトリ側ラッパ。共通 robot map は変更しない）
bash vintix_go2/expert_quality_survey/run_a1_mc_speed_ratio.sh
```

出力: `results/{go1,go2,a1,minicheetah}_speed_ratio.json`

## 既存4機・指令比（短評価・2026-12-15）

| 機体 | ckpt | 指令 | 完走 | 実測 vx | 指令比 | 報酬 |
|------|------|-----:|-----:|--------:|-------:|-----:|
| Go1 | `go1-walking/model_2000.pt` | 0.5 | 100% | 0.492 | **98.3%** | 22.55 |
| Go2 | `go2-walking/model_300.pt` | 0.5 | 100% | 0.487 | **97.5%** | 21.36 |
| A1 | `a1-walking/model_350.pt` | 0.5 | 100% | 0.486 | **97.1%** | 20.86 |
| Mini Cheetah | `minicheetah-walking/model_2990.pt` | 0.5 | 100% | 0.486 | **97.2%** | 21.06 |

いずれも完走 ≥95%・指令比 ≥80% を満たす。拡充機の #16 最終採用本も同線超え（詳細は `DESK_DRAFT_32.md`）。

## 拡充機・#16 最終採用（10 env × 1000 step）

| 機体 | ckpt | 指令 | 完走 | 実測 vx | 指令比 | 報酬 |
|------|------|-----:|-----:|--------:|-------:|-----:|
| Aliengo | `aliengo-walking-morfic/model_300.pt` | 0.5 | 100% | 0.486 | **97.3%** | 20.73 |
| ANYmal-B | `anymalb-walking-morfic/model_300.pt` | 0.5 | 100% | 0.503 | **100.6%** | 18.02 |
| B1 | `b1-walking-morfic/model_900.pt` | 0.5 | 100% | 0.493 | **98.6%** | 15.52 |
| Spot | `spot-walking-isaac/model_600.pt` | 0.7 | 100% | 0.681 | **97.2%** | 20.30 |
| Laikago | `laikago-walking-unitree/model_300.pt` | 0.4 | 100% | 0.397 | **99.3%** | 21.31 |

旧 Aliengo / kp40 / mid07 / mid05 は途中経過。

## 実行ログ

### 2026-12-19 21:18 JST（tick 20261219_121037）— A1 / Mini Cheetah の寄り動画を録画した

- **分かったこと:** #11 seed5 完了後に GPU が空いたので、A1 と Mini Cheetah の寄りカメラ動画を撮った。1 env × 1000 step・指令 0.5 m/s。A1 は完走 **100%**・実測 vx **0.486**・指令比 **97.1%**・報酬 20.86。Mini Cheetah は完走 **100%**・実測 vx **0.482**・指令比 **96.4%**・報酬 21.05。いずれも完走 ≥95%・指令比 ≥80% を満たす。t=1.5 s の静止画では脚が見える（Mini Cheetah は 4 脚を識別できる）。見た目合否は断定していない
- **実行内容:** 実験ディレクトリ側ラッパ `eval_speed_ratio_a1_mc.py` に `--video` / `--follow_cam` を足し、共通 `eval_expert_quality.py` は変更していない。ckpt は `a1-walking/model_350.pt` と `minicheetah-walking/model_2990.pt`
- **成果物:** `figures/videos/a1_expert_follow_cam.mp4`、`figures/videos/minicheetah_expert_follow_cam.mp4`、`figures/a1_expert_follow_cam_t1p5.png`、`figures/minicheetah_expert_follow_cam_t1p5.png`、`results/{a1,minicheetah}_follow_cam_quality.json`
- **次:** ユーザーの見た目確認。Issue [#32](https://github.com/ishiishiishii/vintix/issues/32)

### 2026-12-19 13:33 JST（tick 20261219_043019）— 拡充機を #16 最終採用本に揃え、動画の見え方をメモした

- **分かったこと:** 下書きの拡充機表は B1 以外、途中 ckpt のままだった。最終採用は Aliengo morfic（指令比 **97.3%**）/ ANYmal-B morfic（**100.6%**）/ B1 morfic901（**98.6%**）/ Spot isaac601（**97.2%**）/ Laikago unitree（**99.3%**）。いずれも完走 100%・指令比 ≥80%。旧 Aliengo 動画 `aliengo_walk_model300.mp4` は白い塊で脚が見えない。A1 / Mini Cheetah の既存動画は遠景。
- **実行内容:** 机上突合と既存 mp4 からの静止画切り出しのみ。新規録画なし。GPU 未使用。#11 seed5 収集には未接触。見た目合否は断定していない。
- **成果物:** `DESK_DRAFT_32.md`、本 README、`figures/*.png`、Notion「PPO専門家の期待性能」
- **次:** ユーザーの見た目確認。A1/MC の寄り再録画は GPU 空き後

### 2026-12-18 00:10 JST（tick 20261217_150809）— B1 採用本を morfic901 に揃えた

- **分かったこと:** 下書きの「B1≈60%」は旧 `b1-walking-mid05`。#16 最終採用は `b1-walking-morfic/model_900.pt`（指令比 **98.6%**・完走 100%・報酬 15.52）。現行 80% 線でも合格。
- **実行内容:** 机上突合のみ（`b1_morfic901_expert_quality.json` / `EXPERT_QUALITY.md`）。GPU 未使用。
- **成果物:** `DESK_DRAFT_32.md`、本 README、Notion「PPO専門家の期待性能」
- **次:** 拡充機動画の見た目確認（ユーザー）。定量の B1 判断待ちは解消

### 2026-12-16 08:42 JST（tick 20261215_233921）— 既存4機の指令比短評価が揃った

- **分かったこと:** Go1 **98.3%** / Go2 **97.5%** / A1 **97.1%** / Mini Cheetah **97.2%**（いずれも完走 100%、合格線超え）。既存4機の計測ギャップは閉じた。
- **実行内容:** 前回起動分の Go1/Go2 を集計。A1/MC 用ラッパ `eval_speed_ratio_a1_mc.py` を追加し `run_a1_mc_speed_ratio.sh` で短評価（親 PID **1125539**）。
- **成果物:** `results/*_speed_ratio.json`、`DESK_DRAFT_32.md`、本 README
- **次:** B1 の 80% 線扱いと動画見た目はユーザー判断。新規 GPU 計測は不要
