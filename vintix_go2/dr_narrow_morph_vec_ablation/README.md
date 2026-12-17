# 形態ベクトル内容アブレーション（#30 既存 ckpt・評価時のみ）

Issue: [#39](https://github.com/ishiishiishii/vintix/issues/39)  
ブランチ: `exp/dr-narrow-morph-vec-ablation`  
比較: [#30](https://github.com/ishiishiishii/vintix/issues/30) 観測連結 / [#21](https://github.com/ishiishiishii/vintix/issues/21) 形態なし / [#38](https://github.com/ishiishiishii/vintix/issues/38) FiLM（判断待ち）  
Notion: [形態情報付きAD（DR履歴→Go1評価）](https://app.notion.com/p/AD-DR-Go1-428d65e6123f816993faec2cc9b65518)

## 目的・問い

#30 は基準体では立てるが、質量崖が形態なし（#21）より内側。形態ベクトルの **z-L2 は崖でも学習分布内** なので、「未知すぎるベクトル」では説明できない。  
**同じ #30 重みのまま、評価時に渡す 8 次元だけを壊す／切り出すと、基準・崖近傍の完走率と return はどう変わるか。**  
再学習なしで「ベクトル内容をモデルが使っているか／質量次元だけか／ノイズに過敏か」を切り分ける。

## 仮説

1. `zero`（学習平均＝z ゼロ）や `mismatch`（物理は倍率、告知は 1.0×）で基準 1.0× が崩れる → 連結入力は実質使われている。
2. 質量崖近傍（1.15–1.25×）で `mismatch` / `mass_only` の差が大きい → 質量次元の告知が崖に効いている。
3. どの摂動でも崖が動かない → 内容より入れ方／条件付け自体の問題（#38 FiLM や条件付け廃止の根拠）。

## 方法・設定

| 項目 | 値 |
|------|-----|
| モデル | `#30` `dr_narrow_morph_obs_concat_5epochs/0004_epoch`（学習しない） |
| 物理 | 質量 **1.0 / 1.15 / 1.25**（true/zero/mismatch）。大きさ **1.0 / 1.1**（5 ablation） |
| シード | 0–4（5）・10 env・10 ep |
| アブレーション | 下記。質量軸では `mass_only≡true`・`size_only≡mismatch` のため省略 |
| 共通コード | **変更なし**（`body_params.json` の中身だけ差し替え） |

### アブレーション定義

| 名 | 告知ベクトル |
|----|--------------|
| `true` | 物理倍率どおり（#30 と同じ） |
| `zero` | 正規化後を全 0（学習セット平均） |
| `mismatch` | 常に 1.0× Go1（物理だけ倍率） |
| `mass_only` | 質量 2 次元だけ倍率、寸法は 1.0× |
| `size_only` | 寸法 6 次元だけ倍率、質量は 1.0× |

## 起動

```bash
setsid nohup python -u vintix_go2/dr_narrow_morph_vec_ablation/run_pipeline.py \
  > vintix_go2/dr_narrow_morph_vec_ablation/logs/pipeline.out 2>&1 &
```

進捗: `status.json`。停止: `touch STOP`（稼働ワーカーは排水のみ）。

## 見積もり

95 点（質量 45＋大きさ 50）。1 本は 10 env × 10 ep。  
**`MAX_PARALLEL=1` 必須**（並列 4 だと GPU 競合で 1 本 ≈59 分。2026-12-16 実測）。  
直列の実測は 1 本 ≈**17 分**（当初の 6–8 分見積もりは甘い）。残り **35** 点なら約 **10 時間**（ETA ≈2026-12-17 09:53 UTC）。完了済み点は再開時にスキップされる。

### パス注意（2026-12-16 修正）

`robot_body_scale_zeroshot` の `canonical_axis` は scale=1.0 を常に `mass/` に畳む。  
本実験の `eval_worker` がそれを使うと、大きさ 1.0× の結果が `mass/` に書き込まれ、パイプラインの完了判定（`size/` を見る）が永遠に外れ、さらに `mass_only`/`size_only` が質量基準結果を上書きする。  
**対策:** `eval_worker.point_dir` は要求された `axis` をそのまま使う（共通コードは変更しない）。

## 文献調査（実装前）

| 論文 | 変える量 / 入れ方 | 指標 | 正規化 | 本実験への採否 |
|------|-------------------|------|--------|----------------|
| DMAP (NeurIPS 2022) | 評価時に形態エンコードを外す ablation | return・早期終了 | — | **採用**: test-time で形態入力を消す切り分けの先例 |
| MorFiC (arXiv:2603.14554) | 形態潜在・concat vs FiLM | ゼロショット速度 | 形態正規化 | **参考**: 入れ方は #38。本実験は **内容**側 |
| MorphMimic | 形態記述子＋FiLM | 横断 return | 記述子正規化 | **参考**: 条件付けは使う前提。内容 ablation は別 |
| Embedding Morphology into Transformers | 関節記述子→FiLM | クロスロボット | 関節属性 | **参考**: 次元の意味づけ。本実験は質量/寸法の分割 |
| GenLoco (CoRL 2022) | 質量・寸法 DR。OOD サイズ評価 | 歩行成功 | α スケール | **採用**: 質量と寸法を分けて見る評価軸 |
| #30 / DESIGN.md（自前） | 8d z-score・崖 L2 分析 | 完走・return | global z | **比較相手** |

## 状態

- [x] 設計・文献・スクリプト
- [x] 評価（**95/95**・`phase=complete`・failed なし。2026-12-17 08:04 UTC 完了）
- [x] 集計・図・Notion / Issue 追記（最終: 大きさ崖は寸法告知が害。`size_only≡true` 全滅・`mass_only≡mismatch` 歩行）

## 最終結果サマリ（5 seed・完走% / return）

| 条件 | true | zero | mismatch | mass_only | size_only |
|------|------|------|----------|-----------|-----------|
| 質量 1.0× | 100 / 7.65 | 100 / 8.60 | 100 / 7.65 | （≡true） | （≡mismatch） |
| 質量 1.15× | 91.6 / 7.82 | 100 / 8.95 | 98.2 / 8.07 | — | — |
| 質量 1.25× | **0 / 4.04** | **100 / 9.08** | **93.2 / 8.05** | — | — |
| 大きさ 1.0× | 100 / 7.65 | 100 / 8.60 | 100 / 7.65 | 100 / 7.65 | 100 / 7.65 |
| 大きさ 1.1× | **0 / 2.17** | **100 / 8.82** | **98.8 / 7.93** | **98.8 / 7.93** | **0 / 2.17** |

図: `figures/go1_mass_ablation_*.png`、`figures/go1_size_ablation_*.png`、`figures/go1_size1p1_ablation_*.png`

## 実行ログ

### 2026-12-17（tick 20261217_090251）— #39 完了: 大きさ崖は寸法告知が害（95/95）

- **分かったこと:** 全 95 点完了。大きさ 1.1× で `true`/`size_only` は完走 **0%**/return **2.17**、`zero` は **100%**/8.82、`mismatch`/`mass_only` は **98.8%**/7.93。崖を起こすのは **寸法 6 次元の告知**。質量だけ倍率しても崖にならない。仮説1（zero で崩壊）は棄却。仮説2は「真の寸法告知が崖で害」方向で支持。
- **実行内容:** `summarize_ablation.py` 最終集計。`make_size1p1_figure.py` で五 ablation 棒図を作成。#30 追加 epoch 学習（PID **1322638**、親 **1210488**）は未接触。
- **次:** #39 close。#38 は「同じ 8 次元の FiLM 化だけでは足りない」材料を強化。#30 追加 epoch の完了待ち。

### 2026-12-17（tick 20261217_060054）— 大きさ1.1×で true 全滅・zero/mismatch 歩行（84/95）

- **分かったこと:** 大きさ 1.1× で `true` 完走 **0%**/5・return **2.17±0.02**（観測連結 #30 と同崖）。`zero` 完走 **100%**/5・return **8.82**。`mismatch` 完走 **98.8%±1.0**/4・return **7.94±0.04**（seed4 実行中）。質量 1.25× と同型: **同じ大きい体でも告知ベクトルで崖の有無が分かれる**。仮説1（zero で崩壊）は大きさ崖でも棄却。
- **実行内容:** `scripts/summarize_ablation.py` 再集計。`scripts/make_size_figure.py` で大きさ図を作成。稼働ジョブ（親 PID **1273473**）未接触。#30 追加 epoch 待ち（PID **1210488**）未接触。
- **次:** 残り 11 点（mismatch seed4＋mass_only/size_only 各 5）。ETA ≈**2026-12-17 09:08 UTC**。mass_only vs size_only で寸法告知の切り分け。

### 2026-12-17（tick 20261217_025858）— 大きさ1.0×五ablation確定・1.1×true途中（71/95）

- **分かったこと:** 大きさ 1.0× で `true`/`zero`/`mismatch`/`mass_only`/`size_only` が各 5 seed 確定。完走はいずれも **100%**。return は `true`/`mismatch`/`mass_only`/`size_only` が **7.65**（1.0× では告知が同値）、`zero` だけ **8.60**（質量 1.0× と同型）。大きさ 1.1× `true` seed0 は完走 **0%**/return **2.16**（観測連結 #30 の大きさ崖と同値）。seed1 実行中。
- **実行内容:** `scripts/summarize_ablation.py` 再集計。大きさ 1.0× 棒図 `figures/go1_size1p0_ablation_completion_return_mean_std.png` を作成。稼働ジョブ（親 PID **1273473**）未接触。#30 追加 epoch 待ち（PID **1210488**）未接触。
- **次:** 残り 24 点（1.1× true 残り＋zero/mismatch/mass_only/size_only）。ETA ≈**2026-12-17 09:47 UTC**。1.1× で内容効き（特に mass_only vs size_only）を見る。

### 2026-12-16（tick 20261216_234625）— 大きさ1.0×パス崩落を修正し再開（60/95）

- **分かったこと:** 大きさ軸 1.0× の評価ログは進んでいたが、`canonical_axis(size,1.0)→mass` のため成果物が `results/.../mass/s1p000_*` に上書きされ、`status.json` の done は **45** のまま止まっていた。このままでは `mass_only`/`size_only`（大きさ1.0×）が質量基準セルを破壊する。質量軸の数値結論（1.25× で true 全滅・zero/mismatch は歩行）は不变。
- **実行内容:** `STOP` で排水（旧親 **1214853**）。`eval_worker.point_dir` を要求 axis のままに修正。`true`/`zero`/`mismatch` の大きさ1.0× 15 点を `mass/`→`size/` へコピーして完了扱い。パイプライン再起動（親 PID **1273473**、残り 35、ETA ≈2026-12-17 09:53 UTC）。#30 追加 epoch 待ち（PID **1210488**）は未接触。
- **次:** 残り 35 点（大きさ 1.0× mass_only/size_only＋1.1× 全 ablation）→ 大きさ最終表・図。質量結論は既報のまま。

### 2026-12-16（tick 20261216_204423）— 質量軸完了: 1.25× で zero/mismatch が崖を跨ぐ（45/95）

- **分かったこと:** 質量 1.0 / 1.15 / 1.25× の `true`/`zero`/`mismatch` が各 5 seed で確定（質量軸 45/45）。1.25× では `true` 完走 **0%**/return **4.04** に対し、`zero` 完走 **100%**/return **9.08**、`mismatch` 完走 **93.2%±0.8**/return **8.05±0.08**。真の形態ベクトルを渡すと崖で全滅するが、学習平均（zero）や「1.0× と告知」（mismatch）なら同じ物理でも歩ける。仮説1（zero で崩壊）は棄却。仮説2（質量告知が崖に効く）は「真の告知が害」方向で支持。
- **実行内容:** `scripts/summarize_ablation.py` 再集計。`scripts/make_mass_figure.py` で質量図を作成。稼働ジョブ（親 PID **1214853**）未接触。#30 追加 epoch 待ち（PID **1210488**）は継続。
- **次:** 残り 50 点（大きさ軸・ETA ≈2026-12-17 10:55 UTC）→ 大きさの最終表・図。#38 は「同じ 8 次元の乗法化」より、ベクトル内容／条件付けの要否を再検討する材料が揃った。

### 2026-12-16（tick 20261216_174223）— 質量 1.15× 三条件＋1.25× true 確定（35/95）

- **分かったこと:** 質量 1.15× で `true`/`zero`/`mismatch` が各 5 seed 確定。完走・return とも **zero（100% / 8.95）> mismatch（98.2% / 8.07）> true（91.6% / 7.82）**。質量 1.25× `true` は完走 **0%**/5・return **4.04±0.05**（観測連結 #30 と同崖）。仮説1（zero で崩壊）は崖手前でも棄却。真の形態ベクトルは崖手前で害になっている。
- **実行内容:** `scripts/summarize_ablation.py` 再集計。稼働ジョブ（親 PID **1214853**）未接触。#30 追加 epoch 待ち（PID **1210488**）は継続。
- **次:** 残り 60 点（ETA ≈2026-12-17 10:43 UTC）→ 1.25× の `zero`/`mismatch` と大きさ軸を揃えて最終表・図。

### 2026-12-16（tick 20261216_144018）— 質量 1.15× true 確定・動画割り込み後再開（22/95）

- **分かったこと:** ユーザーが #36/#37 デモ動画のため一時 `STOP` → 動画完了後に直列再開（親 PID **1214853**）。質量 1.15× の `true` は 5 seed で完走 **91.6%±0.9**・return **7.82±0.07**（観測連結 #30 の同条件 ≈92% / ≈7.8 と同水準）。`zero` は途中 2 seed で完走 **100%**・return **8.95**（`true` より完走も return も高い暫定）。`mismatch` と 1.25× は未了。
- **実行内容:** 監視と再集計のみ。稼働ジョブ未接触。#30 追加 epoch 待ち（`run_extra_epochs_after_39.sh` PID **1210488**）は #39 完了後に起動する想定。
- **次:** 残り 73 点（ETA ≈2026-12-17 11:20 UTC）→ 崖近傍の `zero`/`mismatch` と大きさ軸を揃えて最終表・図。

### 2026-12-16（tick 20261216_130740）— 質量 1.0× 三条件確定（18/95）

- **分かったこと:** 質量 1.0× で `true` / `zero` / `mismatch` いずれも完走 **100%**/5。`mismatch` は 1.0× では `true` と同入力で return も seed ごと同一（**7.65**）。`zero`（正規化全 0）は return **8.60** で形態なし（#21 **8.54**）に近く、真の Go1 ベクトル（z-L2≈**1.86**）を渡すと return が約 **0.95** 下がる。仮説1（zero で基準崩壊）は棄却方向。質量 1.15× `true` は途中 **92%**/3・return **7.84**。
- **実行内容:** 稼働中パイプライン（親 PID **1187149**）を監視のみ。再集計。ジョブ未接触。
- **次:** 残り 77 点（ETA ≈2026-12-17 11:00 UTC）→ 最終表・図。崖での `zero`/`mismatch` 差を見る。

### 2026-12-16（tick 20261216_100413）— ゾンビ待ち停止の復旧・直列再起動

- **分かったこと:** 前回の `wait_stop_then_restart.sh` は排水後に止まっていた。原因は旧パイプライン PID がゾンビ（`<defunct>`）のまま残り、`kill -0` が成功し続けること。部分結果（8/95）では質量 1.0× で `true` 完走 **100%**/5・return **7.65**、`zero` 完走 **100%**/3・return **8.60**（正規化ベクトルが全 0 でも基準は倒れず、return は暫定で高い）。
- **実行内容:** 止まっていた waiter を終了。waiter スクリプトをゾンビ判定付きに修正。`STOP` を消し `run_pipeline.py` を直列再起動（親 PID **1187149**、残り 87 点）。
- **次:** 直列完了後に完走率＋ return を ablation×scale で集計。仮設1（zero で基準崩壊）は現状支持されない方向。

### 2026-12-16（tick 20261216_083144）— 並列度修正・直列再開

- **分かったこと:** `true` / 質量 1.0× / seed0–3 は完走 **100%**・平均 return **≈7.65** で、観測連結（#30）の同条件と一致（評価経路は壊れていない）。一方、`MAX_PARALLEL=4` では 1 本あたり壁時計 **≈59 分**（単独なら約 6–8 分相当）になり、95 点だと総壁時計が約 24 時間になる。
- **実行内容:** `STOP` で排水。`MAX_PARALLEL=1` に変更。`logs/wait_stop_then_restart.sh` で排水後に再開。集計スクリプト `scripts/summarize_ablation.py` を追加。
- **次:** 直列パイプライン完了後に完走率＋ return を ablation×scale で集計し、#30/#38 への含意を書く。

### 2026-12-16（tick 20261216_065554）— 実験起票・パイプライン起動

- **分かったこと（起動時点）:** #38 FiLM は共通フラグ判断待ち。質量崖はベクトル分布外では説明できないため、**再学習なしの内容アブレーション**を先に切る。
- **実行内容:** `exp/dr-narrow-morph-vec-ablation`、本ディレクトリ、Issue [#39](https://github.com/ishiishiishii/vintix/issues/39) 起票、`run_pipeline.py` を nohup 起動（親 PID **1167987**）。
- **次:** 完了後に完走率＋ return を ablation×scale で集計し、#30/#38 への含意を書く。
