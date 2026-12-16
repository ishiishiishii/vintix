# #31 10専門家 Vintix：ロスとエポック数の診断

Issue: [#36](https://github.com/ishiishiishii/vintix/issues/36)（元 [#31](https://github.com/ishiishiishii/vintix/issues/31)）  
ブランチ: `exp/ppo-term-orient`（作業継続）／実験ディレクトリ: `vintix_go2/go1_multiexpert_loss_diag/`  
Notion: https://app.notion.com/p/36-10-Vintix-434d65e6123f819c8d95d4abd100acb9

## 問い

#31 の Vintix（5 epoch）は基準質量 1.0× で完走 ≈14%。学習 loss はどう推移したか。エポックを増やせば改善するか。

## 既知（#31 側）

- 1.0× 完走 14.2% / return 4.08（PPO は 99.9% / 22.48）
- 専門家行動衝突が大きい（ペア平均行動 L2 ≈1.43 vs 単一専門家 0.01）

## 発見

### 元 5 epoch の loss

- `train_vintix.py` の loss は **wandb.log のみ**。
- 元ログに wandb URL / loss 文字列が無く、**当時の loss 曲線は復元不可**。
- チェックポイント `0000_epoch`〜`0004_epoch` は残存。

### 15 epoch 再学習（完了 2026-12-12 20:57 UTC）

- 同一 AD データ・seed=5・15 epoch・`WANDB_MODE=offline`
- run: `wandb/offline-run-20261212_152702-z56e1fd6`（146250 step）
- **action_loss:** 序盤で ≈3.6→≈1.8 に下がったあと、epoch 1〜15 は **約 1.5〜1.8 で頭打ち**（epoch 平均: ep5≈1.63 / ep10≈1.58 / ep15≈1.54）
- 図: `figures/go1_multiexpert_15epochs_action_loss.png`
- 数値: `results/wandb_action_loss.json`

→ **追加 epoch だけでは imitation loss はほとんど下がらない**（衝突による下限の可能性は残る）。

### 質量 1.0× 評価（完了・一次ソース `results/epoch05|10|15/`＋#37 ep20/25）

| 学習 epoch | 完走率 mean±std | return mean±std |
|-----------:|----------------:|----------------:|
| 5 | **39.4%±13.4** | **8.87±2.74** |
| 10 | **77.5%±4.3** | **16.38±0.87** |
| 15 | **89.5%±1.7** | **19.22±0.37** |
| **20（#37）** | **3.7%±6.7** | **1.46±1.38** |
| **25（#37）** | **12.5%±7.9** | **3.39±1.65** |

- 比較: 元 #31 @5ep = 14.2% / 4.08。Go1-only Vintix（#18）= 91.2% / 20.5。
- 図: `figures/go1_multiexpert_mass1_completion_return_vs_epoch_incl25_mean_std.png`
- 数値: `results/extra_epochs_mass1_summary.json`、`results/mass1_epochs_incl25_summary.json`
- **読み:** ep5→15 は改善、**ep20 で崩壊**、ep25 は ep20 より僅かに戻るが ep15 には遠く及ばない。直前点比較では「改善」扱いとなり streak がリセットされた。

## 方針（残り）

1. ~~15 epoch 再学習 + loss 図化~~（済）
2. ~~epoch 5 / 10 / 15 の質量 1.0× 評価（完走＋報酬）~~（済）
3. ~~`0014_epoch` 質量格子~~（済）。崖 **lo=0.25 / hi=1.2**
4. ~~追加 epoch（#37）~~（済・頭打ち ep35・採用 **ep15 / `0014`**）
5. ~~採用 ckpt の質量デモ動画~~（済 2026-12-16）。`figures/demo_videos/`

## 実行

```bash
# 学習（完了済み）
bash vintix_go2/go1_multiexpert_loss_diag/train_15epochs.sh

# loss 抽出・図
python vintix_go2/go1_multiexpert_loss_diag/extract_and_plot_loss.py

# 質量 1.0× @ epoch 5/10/15
setsid nohup python -u vintix_go2/go1_multiexpert_loss_diag/eval_mass1_epochs.py \
  > vintix_go2/go1_multiexpert_loss_diag/logs/eval_mass1_epochs.out 2>&1 < /dev/null &
```

## 実行ログ

### 2026-12-13 06:45 UTC — loss 頭打ち確認・質量評価起動

- **結果:** 15 epoch の `train/action_loss` は早期に平坦。ep5→ep15 の epoch 平均は 1.63→1.54 と僅差。
- **起動:** `eval_mass1_epochs.py`（PID 親プロセス、並列3）。見積もり ≈2 h（30 job × ~12 min / 3）。
- **次:** 評価完了後に完走率・報酬を ep5/10/15 で比較し Notion / Issue に追記。

### 2026-12-13 18:20 UTC — 質量 1.0× 集計（loss 平坦でも歩行は改善）

- **きっかけ:** 初回評価は `results/epoch05|10|15` に完了していたが、集計パス不一致で summary が null。再評価（`mass1_*`）は確認用に継続中。
- **結果（10 seeds）:** ep5 完走 39.4% / return 8.87 → ep10 77.5% / 16.38 → ep15 **89.5% / 19.22**（#18 は 91.2% / 20.5）。
- **考察:** imitation loss の頭打ちと基準体歩行の改善は両立する。「5 epoch 未収束だから基準体が崩れる」だけでは説明不足で、**追加 epoch は歩行に効く**。衝突仮説は loss 下限の話として残す。
- **成果物:** `results/mass1_epochs_summary.json`、`figures/go1_multiexpert_mass1_completion_return_vs_epoch_mean_std.png`、`REPORT.md`
- **次:** 再評価ジョブ完了の監視。OOD／本線 epoch は判断待ち。

### 2026-12-14 04:00 UTC — 質量格子（0014）高側完了・低側実行中

- **高側（10 seeds）:** 1.0× 完走 **89.5%** / return **19.22** → 1.1× **49.7%** / **10.94** → 1.15× **5.4%** / **2.06** → 1.2× **0%** / **0.73**。`cliffs.hi=1.2`（1.25×以降スキップ）。
- **#31（5 epoch）比較:** 高側崖は **1.1×（0%）**。15 epoch では 1.1× でも約半数が完走し、崖は **1.2×** まで後退。
- **いま:** 軽い側 0.9× seed0–1 実行中（status `done=40` / skipped=90 / 残り≈80）。ETA 目安 ≈2 h。
- **図:** `figures/go1_multiexpert_mass_grid_0014_highside_partial_completion_return_mean_std.png`
- **数値:** `results/mass_grid_0014_partial_summary.json`

### 2026-12-14 17:05 UTC — 質量格子低側中間（0.55–0.9 完了・崖なし）

- **低側（10 seeds、0.5× は 2/10）:** 0.55–0.9× 完走 **93–99%** / return **17.2–19.2**。基準 1.0×（89.5% / 19.22）より軽い側の方が完走が高い。return は 1.0× 付近が最大。
- **崖:** 高側のみ `hi=1.2`。低側は未確定（0.5× 実行中 → 0.4 / 0.25）。
- **状態:** parent PID 849782、`done=92` / skipped=90 / 残り≈28 jobs。ETA ≈5–6 h。
- **図:** `figures/go1_multiexpert_mass_grid_0014_partial_completion_return_mean_std.png`
- **数値:** `results/mass_grid_0014_partial_summary.json`
- **自律探索:** #37 に文献メモ（loss ではなく歩行指標で ckpt 選定）を追記。起動はしない。

### 2026-12-15 06:40 UTC — 質量格子最終（崖 0.25–1.2）

- **完了:** `EVAL_MASS_GRID_0014_DONE`（2026-12-14 21:29）。done **120** / skipped **90** / total 210。
- **最終（10 seeds）:** 低側崖 **0.25×（0%）**、0.4× 完走 **95.9%** / return **10.45**、1.0× **89.5%** / **19.22**、高側崖 **1.2×（0%）**。
- **#31 比較:** 低側崖は同じ 0.25×。高側だけ 1.1×→1.2×。軽い側は完走が高くても return は 1.0× 付近最大。
- **図:** `figures/go1_multiexpert_mass_grid_0014_completion_return_mean_std.png`
- **数値:** `results/mass_grid_0014_summary.json`
- **次:** 追加 epoch は #37（判断待ち・起動なし）。

### 2026-12-15 07:25 UTC — #37 追加 epoch 起動を監視（15→20）

- **変化:** ユーザー合意で #37 着手。#35 ANYmal-B term25 を再停止（`TERM25_PAUSED_FOR_USER_TASKS`、再開先 `anymalb anymalc`）。
- **稼働:** `run_extra_epochs_until_plateau.py` PID **1022245** → `train_vintix.py` PID **1022265**（15→20、≈7.2 it/s、≈21%）。
- **設定:** 5 epoch 刻み・質量 1.0× 評価・完走が連続 2 点で改善しなければ頭打ち・上限 50。W&B offline: `wandb/offline-run-20261215_072117-elkclbpi`。
- **見積もり:** 15→20 学習 ≈1.9 h + 質量1.0×評価 ≈50 m → 初回サイクル完了目安 **≈10:10–10:30 UTC**。頭打ちまで続く可能性あり。
- **結果は未出。** 本 tick は監視＋記録のみ（プロセス未接触）。

### 2026-12-15 10:25 UTC — #37 ep20 質量1.0×で崩壊・20→25 学習中

- **変化:** 15→20 学習完了（09:12）→ 質量1.0×評価完了（09:31）→ 改善なし（streak 1/2）→ 20→25 学習再開。
- **結果（10 seeds）:** ep15 完走 **89.5%** / return **19.22** → ep20 **3.7%±6.7** / **1.46±1.38**。
- **考察:** 追加 epoch は単調改善ではない。最良は現状 ep15。スクリプトは崩壊 ckpt（`0019`）から継続学習する設計のため、25 でも回復しない可能性が高い（未確認）。頭打ち後の採用は `pick_best` で ep15。
- **稼働:** 親 PID **1022245**、学習 PID **1036221**（20→25、ckpt まで `0021_epoch`）。ETA 目安 学習完了 ≈11:30 UTC・評価込み ≈11:50 UTC。
- **図:** `figures/go1_multiexpert_mass1_completion_return_vs_epoch_incl20_mean_std.png`
- **数値:** `results/extra_epochs_mass1_summary.json`
- **プロセス未接触。**

### 2026-12-15 12:00 UTC — #37 ep25 僅かな回復・25→30 学習へ

- **変化:** 20→25 学習完了（11:22）→ 質量1.0×評価完了（11:55）→ 直前点より改善（3.7%→12.5%）で streak **0** → 25→30 学習開始。
- **結果（10 seeds）:** ep20 **3.7%±6.7** / **1.46±1.38** → ep25 **12.5%±7.9** / **3.39±1.65**（ep15 は 89.5% / 19.22）。
- **考察:** 崩壊後のわずかな戻りを「改善」と数えると頭打ち判定が延びる。最良は依然 ep15。ep30 でも ep15 に戻るかは未確認。
- **稼働:** 親 PID **1022245**、学習 `train_vintix.py`（25→30、`logs/train_cont_to_30.log`、W&B offline `wandb/offline-run-20261215_115518-qd61akv2`）。ETA 目安 学習+質量1.0× ≈**14:20 UTC**。
- **図:** `figures/go1_multiexpert_mass1_completion_return_vs_epoch_incl25_mean_std.png`
- **数値:** `results/extra_epochs_mass1_summary.json`
- **プロセス未接触。**

### 2026-12-15 14:20 UTC — #37 ep30 未改善・30→35 学習へ

- **変化:** 25→30 学習完了（13:47）→ 質量1.0×評価完了（14:16）→ 直前点より未改善（12.5%→11.0%）で streak **1/2** → 30→35 学習開始。
- **結果（10 seeds）:** ep25 **12.5%±7.9** / **3.39±1.65** → ep30 **11.0%±7.7** / **3.11±1.56**（ep15 は 89.5% / 19.22）。
- **考察:** 崩壊後は 11–12% 台に張り付き、ep15 へは戻らない。次点で未改善なら頭打ち停止・採用 ep15（`pick_best`）。
- **稼働:** 親 PID **1022245**、学習 `train_vintix.py`（30→35、`logs/train_cont_to_35.log`、W&B offline `wandb/offline-run-20261215_141603-l9hgn44f`）。ETA 目安 学習+質量1.0× ≈**16:35 UTC**。
- **図:** `figures/go1_multiexpert_mass1_completion_return_vs_epoch_incl30_mean_std.png`
- **数値:** `results/extra_epochs_mass1_summary.json`、`results/mass1_epochs_incl30_summary.json`
- **プロセス未接触。**

### 2026-12-15 16:36 UTC — #37 頭打ち完了（採用 ep15）・#35 ANYmal 再開

- **変化:** 30→35 学習完了（16:06）→ 質量1.0×評価完了（16:23）→ 直前点より未改善（11.0%→2.5%）で streak **2/2** → `plateau_2_points` 停止。
- **結果（10 seeds）:** ep30 **11.0%±7.7** / **3.11±1.56** → ep35 **2.5%±5.9** / **1.20±1.20**（ep15 は **89.5%** / **19.22**）。
- **採用:** `pick_best`＝**ep15 / `0014_epoch`**（完走 89.5% / return 19.22）。
- **考察:** 追加 epoch（15超）は基準体を回復させない。崩壊後の継続学習では 2.5–12.5% 帯に留まる。
- **図:** `figures/go1_multiexpert_mass1_completion_return_vs_epoch_final_mean_std.png`
- **数値:** `results/extra_epochs_mass1_summary.json`、`logs/EXTRA_EPOCHS_PLATEAU_DONE`
- **次:** #37 close。GPU 空きで #35 ANYmal-B/C term25 を `RESUME_TERM25_AFTER_TASKS.sh` 再開（親 PID **1081198**）。

### 2026-12-16 14:12 UTC — 採用 ckpt（0014）の質量デモ動画

- **内容:** 質量 **1.0×（歩ける）／1.1×（少し歩けない）／1.2×（崖）／0.5×（軽い側）**。各 240 step、seed=0、前進指令。
- **格子との対応（10 seeds）:** 1.0× 完走 89.5% / return 19.22、1.1× 49.7% / 10.94、1.2× 0% / 0.73、0.5× 99.3% / 16.70。
- **成果物:** `figures/demo_videos/go1_vintix_mass_s{1p000_nominal,1p100_upper_edge,1p200_upper_fail,0p500_lower_ok}.{mp4,gif}`、`mass_demo_summary.json`
- **再現:** `python -u go1_multiexpert_loss_diag/record_mass_demo_videos.py`
- **次:** Notion #36 と 12/14 進捗へ埋め込み。#39 評価再開済み。#30 追加 epoch は #39 完了後。
