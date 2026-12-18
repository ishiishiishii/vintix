# PPO 終了条件（ロール／ピッチ）調査

## 問い

Genesis 歩行環境の終了条件 `|roll| > θ` / `|pitch| > θ`（既定 **10°**、B1 のみ 20°）は、四足歩行 RL の一般的な設定と比べて厳しすぎるか。厳しすぎるなら、±1 指令で失敗している機体（特に Go1）の学習失敗に寄与しているか。

## Issue / ブランチ / Notion

- Issue: [#35](https://github.com/ishiishiishii/vintix/issues/35)
- ブランチ: `exp/ppo-term-orient`
- Notion: https://app.notion.com/p/35-PPO-434d65e6123f81498012e3e1c7959d42
- 関連: [#34](https://github.com/ishiishiishii/vintix/issues/34)（指令レンジ・高さ・姿勢）

## 自リポの実装

- 判定: `abs(base_euler) > termination_if_*`（`base_euler` は **度**、`quat_to_xyz(..., degrees=True)`）
- 既定: 大半の機体 **10°** / B1 **20°**（`Genesis/examples/locomotion/train.py` の `get_*_cfgs`）
- CLI override: `--termination_roll_deg` / `--termination_pitch_deg`

## 文献調査（実装前・5本以上）

| 論文・実装 | 終了の仕方 | 閾値の目安 | 本実験への採否 |
|------------|------------|------------|----------------|
| Genesis 公式 locomotion 例 | roll/pitch 角度 | **10°** | 現状の出発点 |
| RMA (Kumar et al., RSS 2021) | roll / pitch / 高さ | roll **0.4 rad≈23°**, pitch **0.2 rad≈11.5°**, z&lt;0.28 m | 参考（角度終了だが pitch は本リポと同程度、roll は緩い） |
| Rudin et al. 2022 / legged_gym | ベース接触力 | 角度閾値なし（接触 &gt;1 N） | 参考（方式が違う） |
| Walk These Ways (Margolis & Agrawala) | 接触＋任意の高さ | 角度閾値なし | 参考 |
| Extreme Parkour | roll/pitch | **1.5 rad≈86°** | 参考（かなり緩い） |
| Unitree RL Lab (Go2, Isaac Lab) | `bad_orientation` + 接触 | **limit_angle=0.8 rad≈46°** | **採用候補**（現代 Unitree 公式系） |
| EmbodiChain Go1 flat | tilt（projected gravity） | **70°** | 参考（さらに緩い） |
| Kim & Lee 2021 (非剛体地形) | pitch + 高さ + 接触 | pitch **±15°** | 参考（角度系でやや狭い） |
| MATEC 2024 (task-space quadruped) | roll/pitch | 推奨 roll **±23°**, pitch **±30°**。**±10°/±20° は局所解で悪化**と明記 | **採用根拠**（10°が厳しすぎる実証に近い） |

### 設計判断

- 文献上、**角度 10° は厳しめ〜最厳寄りの部類**。Isaac Lab / Unitree RL Lab 系は **約 46°**、parkour 系は **約 86°**、接触終了のみの系も多い。
- RMA だけは pitch≈11.5° と近いが、roll は≈23°。
- MATEC 2024 は **±10° が探索を潰す**と報告しており、本リポの仮説と一致。
- サイド実験: Go1・指令 ±1・他条件固定で θ∈{10, 25, 45}° を比較。成功判定は #34 と同じ（`ep_len≥900` かつ `mean_reward≥8` @ 最終付近）。

## 実行

```bash
# オーケストレーション（Go1 ±1、閾値スイープ）
nohup bash vintix_go2/ppo_term_orient/run_term_sweep_go1.sh \
  > vintix_go2/ppo_term_orient/logs/term_sweep.out 2>&1 &
```

## 完了条件

- [x] 文献 5 本以上＋採否
- [x] Go1 ±1 で θ=10/25/45 の学習結果（報酬・ep_len）
- [x] 厳しすぎる／足りないの結論（数値付き）→ **10°厳しすぎ、25°で十分**
- [x] 失敗3機へ θ=25° 適用（Go1 / MC / B1 すべて成功）
- [x] 成功機 term25 再学習（全8機完了。副作用なし）
- [x] Notion / REPORT 更新

## 実行ログ

### 2026-12-12 Mini Cheetah term25 成功

| 条件 | term | reward @999 | ep_len | 判定 |
|------|------|------------:|-------:|------|
| MC ±1 既定 | 10° | 0.14 | 39.4 | 失敗 |
| MC ±1 term25 | 25° | **13.35** | **995.3** | **成功** |

- 図: `figures/failrobots_cmdpm1_term25_reward_eplen_bars.png`
- 次: B1 ±1 term25（学習中）

### 2026-12-14 — 成功機 Go2 / A1 / Aliengo の ±1+term25 完了（ANYmal-B/C は一時停止）

成功判定: `ep_len≥900` かつ `mean_reward≥8`（最終付近 @≈999）。

| 機体 | 既定 term | 既定 reward / ep_len | term25 reward / ep_len | tracking_lin @999 | 判定 |
|------|-----------|---------------------:|-----------------------:|------------------:|------|
| Go2 | 10° | 14.76 / 996.6 | **15.18 / 995.2** | 0.903 | 成功→成功（副作用なし） |
| A1 | 10° | 14.04 / 987.4 | **14.48 / 985.6** | 0.902 | 成功→成功 |
| Aliengo | 10° | 18.49 / 991.1 | **19.15 / 1001.0** | 0.946 | 成功→成功 |

- 失敗機3台（Go1 / MC / B1）は既報どおり term25 で失敗→成功。
- 完了6機の比較図: `figures/completed6_cmdpm1_term25_reward_eplen_bars.png`
- 数値: `results/all8_term25_summary.json`
- **未完了:** ANYmal-B は iter≈448 でユーザー指示により一時停止（`TERM25_PAUSED_FOR_USER_TASKS`）。ANYmal-C は未着手。再開は `RESUME_TERM25_AFTER_TASKS.sh`。
- **読み:** もともと ±1 で成功していた3機では 25° に緩めても報酬・長さは維持〜微増。本線デフォルト変更の副作用懸念は、完了分では出ていない。

### 2026-12-15 — ANYmal-B term25 再開を監視（未接触）

- 06:53 UTC: `anymalb anymalc` 再武装。`model_399.pt` から再開（PID **1017872**）
- 本 tick 時点: iter ≈490/1399、reward≈11.7、ep_len≈980
- ETA 概算: B 残り ≈2.7 h + C ≈3 h → 合計 ≈2026-12-15 12:53 UTC
- 本線 θ=25° デフォルト採用は引き続き判断待ち

### 2026-12-15 16:36 UTC — #37 完了後に ANYmal-B/C 再再開

- #37 頭打ち完了で GPU が空いたため、`TERM25_PAUSED_FOR_USER_TASKS` を外し `RESUME_TERM25_AFTER_TASKS.sh` を再実行
- 再開: `anymalb-walking-cmdpm1-term25`（既存ログから resume、親 PID **1081198** / train PID **1081216**）
- 前回停止付近: `model_499.pt`・iter ≈536/1399
- ETA 概算: B 残り ≈2.5–3 h + C ≈3 h → 合計 ≈**2026-12-15 22:00 UTC**
- 本線 θ=25° デフォルト採用は引き続き判断待ち

### 2026-12-15 19:40 UTC — ANYmal-B term25 完了（成功維持）・ANYmal-C 開始

成功判定: `ep_len≥900` かつ `mean_reward≥8`（@≈999。再開延長後の最終 step 1498 ではなく比較点は 999）。

| 機体 | 既定 reward / ep_len | term25 reward / ep_len | tracking_lin @999 | 判定 |
|------|---------------------:|-----------------------:|------------------:|------|
| ANYmal-B | 12.31 / 948.0 | **12.48 / 984.9** | 0.858 | 成功→成功（副作用なし） |

- 完了7機の比較図: `figures/completed7_cmdpm1_term25_reward_eplen_bars.png`
- 数値: `results/all8_term25_summary.json`
- **稼働:** 親 PID **1081198** / train PID **1099146**（`anymalc-walking-cmdpm1-term25`、0/1000 から新規）
- ETA 概算: ANYmal-C ≈3 h → ≈**2026-12-15 22:40 UTC**
- 本線 θ=25° デフォルト採用は引き続き判断待ち

### 2026-12-15 21:12 UTC — ANYmal-C 完了・全8機 term25 揃え

成功判定: `ep_len≥900` かつ `mean_reward≥8`（@≈999）。

| 機体 | 既定 reward / ep_len | term25 reward / ep_len | tracking_lin @999 | 判定 |
|------|---------------------:|-----------------------:|------------------:|------|
| ANYmal-C | 11.60 / 932.0 | **11.75 / 993.2** | 0.843 | 成功→成功（副作用なし） |

全8機の term25 結果（同判定）:

| 機体 | 既定 | term25 | 判定 |
|------|------|--------|------|
| Go2 | 14.76 / 996.6 | **15.18 / 995.2** | 成功維持 |
| Go1 | -0.02 / 4.0 | **15.16 / 982.7** | 失敗→成功 |
| A1 | 14.04 / 987.4 | **14.48 / 985.6** | 成功維持 |
| Aliengo | 18.49 / 991.1 | **19.15 / 1001.0** | 成功維持 |
| B1 | 1.38 / 346.3 | **8.99 / 956.0** | 失敗寄り→成功 |
| Mini Cheetah | 0.20 / 41.9 | **13.35 / 995.3** | 失敗→成功 |
| ANYmal-B | 12.31 / 948.0 | **12.48 / 984.9** | 成功維持 |
| ANYmal-C | 11.60 / 932.0 | **11.75 / 993.2** | 成功維持 |

- 全8機図: `figures/all8_cmdpm1_term25_reward_eplen_bars.png`
- 数値: `results/all8_term25_summary.json`
- 学習完了印: `logs/TERM25_REMAINING_DONE`（20:53 UTC）
- 評価動画完了: `logs/TERM25_VIDEOS_DONE`（21:15 UTC）。全8機の forward / random ±1 は `figures/videos/term25/`
- **読み:** もともと ±1 成功機への 25° 副作用は全8機でも見えない。失敗3機は 25° だけで成功線を超える。±1 系収集の θ=25° 暫定確定を維持。本線デフォルト変更は `needs-decision`

### 2026-12-18 — term25 動画を Notion 埋め込み・Spot/#41 方針

- **動画:** 全8機の forward / random ±1（計16本）を `git add -f` → コミット `f38aee99`。jsDelivr で Notion 合併ページに横並び埋め込み済み（CDN `content-type: video/mp4` 確認）。
- **ユーザー合意:** Spot は ±1+term25 を **他ロボット収集のあと**に揃えてから今回の履歴収集へ入れる（Issue [#41](https://github.com/ishiishiishii/vintix/issues/41)、`later`）。Laikago は今回の収集・term25 追実験の対象外（#23 は調査メモのまま later）。
- **判断待ち（変更なし）:** 本線デフォルト θ を 25° にするか。
