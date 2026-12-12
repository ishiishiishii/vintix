# PPO 指令速度レンジ学習（#34）

Issue: [#34](https://github.com/ishiishiishii/vintix/issues/34)  
ブランチ: `exp/ppo-cmd-range`  
レポート: [`REPORT.md`](REPORT.md) ／ [Notion（研究進捗・M1 直下）](https://app.notion.com/p/34-PPO-1-8-432d65e6123f81428d29c48f40bb2674)

## 目的

公開 RL 多数派に合わせ、指令を **前後・左右・ヨー角速度の範囲学習**にした専門家を作り、固定 0.5 m/s 本線と比較・動画確認する。続けて **最大 5000 iter・飽和 ckpt** と、高さ・姿勢などのパラメータ探索まで行い、0.5 固定を維持するか判断する。

## 文献・設計（実装前）

| 論文・実装 | 変える量 | 指標 | 本実験への採否 |
|------------|----------|------|----------------|
| legged_gym / unitree_rl_gym 親 cfg | vx/vy ∈[-1,1], yaw∈[-1,1] | 追従報酬 | **採用**（第一候補） |
| HIMLoco | 同系 ±1（yaw より広い例あり） | 同上 | 参考 |
| MorFiC 共有 cfg | vx/vy ∈[-0.6,0.6], yaw∈[-1,1] | 多機体 | 第二候補（失敗機向け） |
| PARAMETER_DESIGN.md | 単一点 vs 範囲の使い分け | 専門家品質 | 評価は単一点も残す |
| Walk These Ways / 速度追従論文群 | 指令スイープ・RMSE | 追従 | 動画条件の参考 |

## 合意した設定

| 項目 | 値 |
|------|-----|
| 指令 | vx/vy/yaw = **[-1,1]/[-1,1]/[-1,1]** |
| 第1区切り | **1000** iter → `model_999.pt` |
| 第2区切り | 最大 **5000**・TB 飽和／即死で早期停止 |
| 保存 | `save_interval=100` + **`--save_one_based`** |
| 並列環境 | **4096** |
| ログ名 | `Genesis/logs/<robot>-walking-cmdpm1/`（本線 `*-walking` は触らない） |
| メトリクス | TensorBoard（PPO 標準） |

## 完了条件（Issue #34）

- [x] 8 機・1000 iter・動画（**中間区切り**）
- [x] 〜5000 延長は不要と判断して中止（2026-12-10・ユーザー）
- [x] Go1 高さ 0.90/1.00/1.10×（いずれも即死・2026-12-10）
- [x] Mini Cheetah 高さ 0.90/1.00/1.10×（**h0.90× のみ成功**・2026-12-10）
- [x] B1 高さ 0.90/1.00/1.10×（**h1.00× のみ成功**・2026-12-11）
- [x] Go2 高さ確認（**h0.90/h1.00× 成功・h1.10× 即死**・2026-12-11）
- [x] パラメータ探索（姿勢対照・Go1 MorFiC 立位・**成功**。計画は `PARAM_SEARCH.md`）
- [x] Go1 姿勢の寄与分離（関節のみ＝失敗／高さ+初期 z のみ＝**成功**・2026-12-12）
- [ ] 本線 0.5 固定を維持する／変える判断と根拠を Notion + Issue に残す
- [ ] 区切りごとに実験レポート更新（方針メモのみは不可）

## 中間結果（1000 iter・2026-12-10）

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

詳細・図・本線対照: `REPORT.md` / `results/final_pipeline_summary.json`。

## 実行

```bash
# 第1区切り（完了）
bash vintix_go2/ppo_cmd_range/run_pipeline.sh

# 第2区切り: GPU 空き後に延長〜飽和
bash vintix_go2/ppo_cmd_range/run_extend_saturate.sh
```

## 実行ログ

### 2026-12-12 12:46 JST — 高さのみ条件の評価動画
- **内容:** height-only 収束 ckpt `model_999.pt` で前進 1.0 / ランダム ±1（各 500 step）。
- **成果物:** `figures/videos/go1_pose_height_only_*.mp4`

### 2026-12-12 12:42 JST — Go1 姿勢寄与分離が完了（高さ+初期 z が本命）
- **結果:** joints-only @999: reward≈**-0.028** / ep_len≈**4**（失敗）。height+init z 0.34 @999: reward≈**15.02** / ep_len≈**986** / tracking_lin≈**0.888**（成功）。フル MorFiC は 14.64 / 960（成功）。
- **言えること:** Go1 の ±1 救済は **関節角ではなく高さ+初期 z=0.34 m**。先の高さ探索全滅（目標高さのみ・初期 z 未変更）とは条件が違う。
- **成果物:** `results/param_pose/go1_pose_summary.json`、`figures/go1_cmdpm1_pose_factor_ablation_reward_eplen_bars.png`、`logs/PARAM_POSE_GO1_ABLATION_DONE`

### 2026-12-12 09:34 JST — Go1 姿勢の寄与分離を起動
- **内容:** ±1 固定のまま、(1) MorFiC 関節のみ（高さは本線 0.32 / 初期 z 0.42）、(2) 高さ+初期 z のみ 0.34 m（関節は本線）を各 1000 iter・seed=1。フル MorFiC（関節+高さ）成功との対比。
- **起動:** `run_param_search_pose_go1_ablation.sh` PID **565858** / train joints-only **565878**。共通コード非変更（実験 dir ラッパ）。
- **見積もり:** 約 2.5 h（1 本 ≈75 分 ×2）。#11 は STOP 維持。狭い指令／本線姿勢採用／#11 再開の判断は維持。
- **成果物（予定）:** `Genesis/logs/go1-walking-cmdpm1-pose-joints-only/`、`...-pose-height-only/`、`results/param_pose/*_converged.json`

### 2026-12-11 17:25 JST — Go1 MorFiC 姿勢対照が成功
- **結果:** ±1 固定＋MorFiC 立位（関節角＋高さ/初期 z=0.34 m）。@999: **reward≈14.64 / ep_len≈959.6 / tracking_lin≈0.858（成功）**。対照の ±1 基準姿勢・±1 h1.00× のみはいずれも ep_len≈4。本線固定0.5は 22.34 / 1001。収束 ckpt 選定は iter **799**（reward 14.68）。
- **言えること（当時）:** Go1 の ±1 崩壊は高さ ±10% では説明できないが、MorFiC 立位セットでは成功線を超える。寄与分離は後続で完了。
- **成果物:** `results/param_pose/go1_pose_summary.json`、`figures/go1_cmdpm1_pose_reward_eplen_bars.png`、`figures/videos/go1_pose_morfic_*.mp4`（SHA `d7e79f69`）、`logs/PARAM_POSE_GO1_DONE`

### 2026-12-11 16:06 JST — Go2 高さ 3 点完了（h1.10× のみ失敗）
- **結果:** 基準高さ 0.30 m の 0.90/1.00/1.10×（0.27 / 0.30 / 0.33 m）。@999: **h0.90× reward≈13.46 / ep_len≈979（成功）**、**h1.00× 14.42 / 970（成功）**、**h1.10× -0.02 / 4.0（失敗）**。元 ±1 は 14.76 / 997。本線固定0.5は 21.58 / 1001。
- **言えること:** 成功機 Go2 でも高め（1.10×）は即死。低め・基準は元 ±1 と同程度に成功。成功機でも高さの上側に崖がある。
- **まだ言えないこと:** 姿勢対照で Go1 が救えるか。狭い指令。
- **実行中:** Go1 姿勢対照（MorFiC 立位・`run_param_search_pose_go1.sh`）。#11 は STOP 維持（seed5 **72**/100）。
- **成果物:** `results/param_height/go2_height_summary.json`、`figures/go2_cmdpm1_height_reward_eplen_bars.png`

### 2026-12-11 09:35 JST — B1 高さ 3 点完了（h1.00× のみ成功）
- **結果:** 基準高さ 0.56 m の 0.90/1.00/1.10×（0.504 / 0.56 / 0.616 m）。最終 TB @999: **h1.00× reward≈8.61 / ep_len≈907（成功）**、h0.90× 3.65 / 548、h1.10× 7.08 / 877。元 ±1（同高さ 0.56）は 1.38 / 346。
- **言えること:** B1 は基準高さの再実行で成功線超え。低めは失敗、高めは境界下。元 ±1 と同条件でも結果が分かれた（seed=1・非決定性の余地）。
- **まだ言えないこと:** 姿勢対照・狭い指令。Go2（成功機）で高さ感度があるか。
- **実行中:** Go2 高さ確認（`run_param_search_height_go2.sh`）。#11 は STOP 維持（seed5 **72**/100）。
- **成果物:** `results/param_height/b1_height_summary.json`、`figures/b1_cmdpm1_height_reward_eplen_bars.png`

### 2026-12-11 03:05 JST — Mini Cheetah 高さ 3 点完了（h0.90× のみ成功）
- **結果:** 基準高さ 0.30 m の 0.90/1.00/1.10×（0.27 / 0.30 / 0.33 m）。最終 TB @999: **h0.90× reward≈10.69 / ep_len≈924（成功）**、h1.00× -0.05 / 6.3、h1.10× 0.38 / 89.7。元 ±1（高さ未変更）は 0.14 / 39.4。本線固定0.5は 20.90 / 1001。
- **言えること:** Mini Cheetah では高さを 0.90× に下げると ±1 でも成功線（reward≥8・ep_len≥900）を超える。基準・高めでは失敗のまま。Go1（高さでは救えない）と対照的。
- **まだ言えないこと:** B1 で同様か。姿勢・狭い指令との相互作用。seed 再現性。
- **実行中:** B1 h0.90×（train PID **383032**・iter≈790/1000）。続けて 1.00/1.10×。
- **成果物:** `results/param_height/minicheetah_height_summary.json`、`figures/minicheetah_cmdpm1_height_reward_eplen_bars.png`

### 2026-12-10 19:35 JST — Go1 高さ 3 点完了（いずれも即死）
- **結果:** ±1 固定で `base_height_target` = 0.288 / 0.32 / 0.352 m（0.90/1.00/1.10×）。最終 mean reward ≈ **-0.05 / -0.03 / -0.01**、ep_len ≈ **4**（本線固定0.5は reward≈22.3・len=1001）。
- **言えること:** Go1 の ±1 崩壊は目標高さ ±10% では救えない（seed=1・1000 iter）。
- **実行中:** Mini Cheetah h0.90×（PID **352695**）。続けて MC 1.00/1.10 → B1 3点。
- **成果物:** `results/param_height/go1_height_summary.json`、`figures/go1_cmdpm1_height_reward_eplen_bars.png`

### 2026-12-10 15:50 JST — 5000延長中止・高さ探索開始
- **判断:** 1000 iter で十分高原寄り → 延長不要。延長中の Go2 追加学習を停止。
- **実行内容:** `run_param_search_height.sh` 起動。Go1 高さ 0.90×（0.288 m）から。
- **次:** Go1 0.90/1.00/1.10 → Mini Cheetah → B1。格子点ごとに Notion 更新。

### 2026-12-10 15:40 JST — 中間レポート整備・延長武装
- **実行内容:** `REPORT.md` 作成。Notion 更新。延長スクリプト武装（後に中止）。
- **結果:** 1000 iter 区切りは成功5／失敗寄り1／失敗2。

### 2026-12-10 15:35 JST — ユーザー指摘の反映
- 1000 打ち切り不可 → 最大 5000・飽和採用。パラメータ探索必須。#11 STOP 再設置。「最終集計」扱いは誤り。

### 2026-12-10 11:30 JST — 8 機一巡（中間集計・誤って最終扱い）
- 成功5・失敗寄り1・失敗2。図・JSON 作成。誤って #11 を再開 → 後に STOP 再設置。

### 2026-12-09 22:30 JST — 中間（Go2/Go1/MC/A1）
- Go2・A1 成功、Go1/MC 失敗。

### 2026-12-09 — 着手
- #11 STOP、`run_pipeline.sh` 起動。
