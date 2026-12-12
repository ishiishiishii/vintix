# ロール／ピッチ終了条件の厳しさ — 実験レポート

> やったこと: 文献 9 件比較。Go1 ±1 で θ∈{10,25,45}° → **10°失敗・25°/45°成功**。Mini Cheetah ±1 も **θ=25° で成功**（reward **13.35** / ep_len **995**）。  
> これから: B1 ±1+term25 学習中。完了後に失敗機まとめ。  
> Issue: [#35](https://github.com/ishiishiishii/vintix/issues/35)　｜　Notion: https://app.notion.com/p/35-PPO-434d65e6123f81498012e3e1c7959d42  
> ブランチ: `exp/ppo-term-orient`　｜　実験ディレクトリ: `vintix_go2/ppo_term_orient/`

---

### 概要

自リポの転倒終了 `|roll|,|pitch| > 10°` は文献上厳しめ。Go1・指令 ±1・他条件固定で θ だけ変えると、**10° は即死（ep_len≈4）、25° と 45° は成功線を超える**。Mini Cheetah 元 ±1（10°）も失敗だったが、**θ=25° だけで成功**した。終了条件の厳しさが ±1 失敗の主因の一つ。

### 目的

- 一般的な終了条件を文献で把握する。
- 自リポ 10° が厳しすぎるかを、失敗機（Go1 ±1）の学習成否で実証する。

### 方法

- 文献調査（下表・README）。
- サイド実験: Go1・指令 ±1・高さ／姿勢は本線既定、θ∈{10, 25, 45}°。
- 成功判定: `mean_reward ≥ 8` かつ `mean_episode_length ≥ 900`（#34 と同じ）。

### 実験内容・設定

| 項目 | 値 |
|------|-----|
| 機体 | Go1 |
| 指令 | vx/vy/yaw ∈ [-1, 1] |
| 終了閾値 | 10°（既存）／25°／45°（roll=pitch） |
| iter / env / seed | 1000 / 4096 / 1 |
| CLI | `--termination_roll_deg` `--termination_pitch_deg` |

### 結果

| 条件 | term [°] | mean reward @999 | ep_len @999 | 判定 |
|------|----------|------------------|-------------|------|
| ±1 既定 | 10 | -0.025 | 4.0 | 失敗 |
| ±1 term25 | 25 | **15.16** | **982.7** | **成功** |
| ±1 term45 | 45 | **15.73** | **1001.0** | **成功** |

![Go1 ±1 終了閾値スイープ（報酬・エピソード長）](figures/go1_cmdpm1_term_reward_eplen_bars.png)

- **読み方:** 左=最終 mean reward、右=最終 mean episode length。緑=成功、赤=失敗。点線は成功目安（reward≥8 / ep_len≥900）。
- **要点:** 10° だけ即死。25° と 45° は同水準で成功（45° の方が報酬・ep_len がわずかに高い）。

### 結果（Mini Cheetah ±1・θ=25°・2026-12-12）

| 条件 | term [°] | mean reward @999 | ep_len @999 | tracking_lin | 判定 |
|------|----------|------------------|-------------|--------------|------|
| ±1 既定（#34） | 10 | 0.14 | 39.4 | 0.026 | 失敗 |
| ±1 term25 | 25 | **13.35** | **995.3** | **0.878** | **成功** |

![失敗機 ±1 と θ=25°（報酬・エピソード長）](figures/failrobots_cmdpm1_term25_reward_eplen_bars.png)

- **要点:** Mini Cheetah も Go1 と同様、終了閾値を 25° にするだけで ±1 が成功線を超える。B1（既定 20°・失敗寄り）は term25 学習中。

### うまくいかなかったこと → 修正

- 当初は文献のみの仮説だった → Go1 ±1 で実証し、**緩和だけで成功**したため追加閾値（70°）は不要と判断。

### 考察・いま言えること

- **文献:** 10° は厳しめ（Unitree RL Lab≈46°、Extreme Parkour≈86°、接触終了のみも多い）。MATEC 2024 は ±10° が局所解を招くと明記。
- **実証:** θ=25°（RMA roll≈23° / MATEC 推奨に近い）で Go1・Mini Cheetah の ±1 が立ち上がる。本線既定の 10° は学習を潰す。
- **採用案:** 少なくとも失敗機・±1 指令では **θ=25°** を採用候補。本線デフォルト変更は B1 結果と他機への影響確認後。

### 次の予定

1. タスク1: B1 ±1+term25 完走 → 失敗機まとめ。
2. 必要なら #34 の高さ+初期 z と組み合わせ。
3. タスク3: #31 のロス／エポック調査。

<details>
<summary>詳細</summary>

#### 文献調査

| 出典 | 終了 | 閾値 | 採否 |
|------|------|------|------|
| Genesis locomotion 例 | roll/pitch [deg] | 10° | 現状（厳しすぎ） |
| RMA (RSS 2021) | roll/pitch/height | 0.4 / 0.2 rad | 参考 |
| Rudin 2022 / legged_gym | base contact | >1 N | 参考 |
| Walk These Ways | contact (+height) | 角度なし | 参考 |
| Extreme Parkour | roll/pitch | 1.5 rad≈86° | 参考 |
| Unitree RL Lab Go2 | bad_orientation + contact | 0.8 rad≈46° | 採用候補 |
| EmbodiChain Go1 | tilt | 70° | 参考 |
| Kim & Lee 2021 | pitch 等 | ±15° | 参考 |
| MATEC 2024 | roll/pitch | 推奨 ±23°/±30°。±10°は悪化 | 採用根拠 |

#### 生データ

- TB: `Genesis/logs/go1-walking-cmdpm1` / `...-term25` / `...-term45`
- 要約: `results/go1_term_sweep_summary.json`
- 図: `figures/go1_cmdpm1_term_reward_eplen_bars.png`
- ログ: `logs/term_sweep.out`
- Mini Cheetah: TB `Genesis/logs/minicheetah-walking-cmdpm1` / `...-term25`、要約 `results/failrobots_term25_summary.json`、図 `figures/failrobots_cmdpm1_term25_reward_eplen_bars.png`

### 実行ログ

#### 2026-12-12 Mini Cheetah term25 成功

- **結果:** 既定 10° は reward=0.14 / ep_len=39.4（失敗）。term25 は **13.35 / 995.3**（成功）。tracking_lin≈0.878。
- **実行:** `run_term_failrobots.sh`（MC 完了後 B1 自動起動）。
- **次:** B1 term25 完走待ち。

</details>

---

Notion: https://app.notion.com/p/35-PPO-434d65e6123f81498012e3e1c7959d42  
page_id: `434d65e6-123f-8149-8012-e3e1c7959d42`
