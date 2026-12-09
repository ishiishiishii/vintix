# Go1 multi-expert noise distillation (#31)

Issue: [#31](https://github.com/ishiishiishii/vintix/issues/31)  
Branch: `exp/go1-multiexpert-noise-ad`  
Notion: [体スケールのゼロショット限界（3方策比較）](https://app.notion.com/p/41ad65e6123f816093d0ebc4bb281f25) ／ 質量まとめ: [Go1質量スケール評価（#30/#31）](https://app.notion.com/p/430d65e6123f81f19c73e6a0756019c0)

## 目的

ノイズ蒸留の履歴が単一 PPO からしか取れていないことが、Go1-only Vintix の体スケール限界の一因かを調べる。学習シード違いの Go1 専門家 10 本から履歴を集め、同量で Vintix を学習して比較する。

## 今回（300 版）

| 項目 | 値 |
|------|-----|
| 専門家 | 既存 `go1-walking/model_300.pt` + 新規 seed02–10（`--max_iterations 301`） |
| 保存 | `Genesis/logs/go1-walking-seed02` … `seed10` |
| 蒸留 | 1 専門家 = 1 軌跡 × 100 万ステップ（並列 10 env） |
| 比較 PPO | 上記 10 本の `model_300.pt`（`model_2000` は使わない） |
| 起動 | `#30` mass×0.25 完了後に一時停止してから（案B）。`#11` より優先。`#30` の size は後回し、size_density はやらない |

## 文献調査（実装前・要約）

| 論文 | 変える量 / 手法 | 指標 | 本実験への採否 |
|------|-----------------|------|----------------|
| Vintix (Polubarov et al., 2025) | 連続ノイズ蒸留・多タスク履歴 | return / in-context | **採用**: 収集プロトコル（ε スケジュール・1M×10）の正本 |
| AD^ε (Zisman et al., 2024) | ノイズ注入で学習履歴を近似 | in-context RL | **採用**: 単一方策ノイズだけでは多様性が限られる、という対比の根拠 |
| Algorithm Distillation (Laskin et al., 2023) | 真の学習履歴の蒸留 | 新タスク汎化 | **参考**: 本実験は近似履歴（ノイズ）だが「履歴の多様性」仮説と整合 |
| Parkour multi-expert distillation (2025) | 地形別専門家→DAgger 蒸留 | success rate | **参考**: 多専門家蒸留は一般化に効くが、本実験は同一形態・シード差 |
| Multi-Morphology KD (2024) | 形態別教師→単一制御器 | zero-shot 形態 | **参考**: 多様性蒸留の方向。本実験は形態ではなく方策シードの多様性 |
| COMPASS (2025) | 専門家→embodiment 条件付き一般化 | 未見ロボット成功率 | **不採用（条件付け）**: 本実験は体ベクトル無しのノイズ蒸留比較に限定 |

## 状態

- [x] 専門家 10 本（`model_300.pt`）用意（2026-12-03 14:44 UTC）
- [x] 文献調査を Issue / README に記載
- [x] ノイズ蒸留収集（10/10 軌跡・遷移 **10,004,565**・壁時計 **21394 s ≈5.9 h**。2026-12-03 21:49 UTC 完了）
- [x] Vintix 学習（`train_vintix_300.sh`、5/5 epoch・`0004_epoch`。壁時計 ≈**1.83 h**。2026-12-04 08:59 UTC 完了）
- [x] Go1 体スケール評価（mass+size・early-stop。2026-12-05 15:32 UTC 完了。done **180**/380・skipped **200**）

## 質量・最終集計（2026-12-08 更新・10 seeds）

主比較: **Go1 PPO 専門家**（`go1_body_scale_zeroshot/results/expert/mass`）。完走 = 1000 step 転倒なし。報酬 = 平均エピソード return。崖: `#31` lo=**0.25** / hi=**1.1**。

| 質量倍率 | #31 完走 | #31 return | Go1 PPO 完走 | Go1 PPO return |
|----------|----------|------------|--------------|----------------|
| **0.25×** | **0%** | 0.08 | 0% | 0.16 |
| **0.4×** | **93.9%** | **12.61** | **0%** | 0.61 |
| 0.6× | 94.7% | 16.98 | 96.3% | 16.89 |
| 0.9× | 79.3% | 16.45 | 100% | 22.02 |
| **1.0×** | **14.2%** | **4.08** | **99.9%** | **22.48** |
| **1.1×** | **0%** | 0.51 | 96.4% | 20.55 |
| 1.2× | （スキップ） | — | **0%** | 3.22 |

図: `figures/go1_mass_multiexpert_vs_expert_completion_return_mean_std.png`（完走＋報酬の二段）

## 基準体崩壊の候補原因（専門家行動の衝突・2026-12-08）

各専門家の履歴後半は単独なら step 報酬 ≈0.021（歩ける）だが、シード違いで**似た観測でも行動が食い違う**。単一専門家の #18 元データ（同じ専門家×10 並列）と比べると差が明確。

| 指標 | #31 複数専門家 | #18 単一専門家 |
|------|----------------|----------------|
| ペア平均行動 L2（平均） | **1.429** | 0.011 |
| \\|\\|専門家平均 − 全体平均\\|\\| | **0.949** | 0.009 |
| 観測クラスタ内 専門家間/内 L2 | **1.43** | 0.19 |

- 図: `figures/go1_expert_action_conflict_summary_bars.png` ほか同ディレクトリ
- 数値: `results/analysis/expert_action_conflict_summary.csv`
- 再現: `python go1_multiexpert_noise_ad/analyze_expert_action_conflict.py`
- Notion: Issue #31 結果ページに同内容を記載

## 再学習（偶然の不安定性チェック・2026-12-08）

同じ AD データで Vintix を **seed=17**（元は seed=5）で 5 epoch 再学習し、基準質量 1.0× だけ再評価する。

| 項目 | 値 |
|------|-----|
| データ | 同じ `data/go1_multiexpert_300/` |
| 学習 | `train_vintix_300_retrain_seed17.sh` → `models/go1_multiexpert_300_5epochs_seed17/` |
| 評価 | `eval_retrain_seed17_mass1.py` → `results_retrain_seed17/`（元結果は上書きしない） |
| 起動 | `#30` size 評価の GPU 解放待ち: `logs/wait_gpu_then_retrain_seed17.sh` |

### 再学習の結果（2026-12-09 01:11 UTC・完了）

同じ AD データ・5 epoch・`0004_epoch`。学習 seed だけ **5 → 17**。基準質量 1.0× を 10 eval seed で再評価。

| 学習 seed | 完走（mass 1.0×） | return | 備考 |
|-----------|-------------------|--------|------|
| **5（本実験）** | **14.2±4.1%** | **4.08±0.79** | 元結果 |
| **17（再学習）** | **28.3±13.0%** | **6.68±2.71** | 11–52%（seed 依存大） |
| 参考 #18 | **91.2±0.7%** | **20.50** | 単一専門家 |

- 学習: `TRAIN_300_RETRAIN_SEED17_DONE`（**2026-12-09 00:13 UTC**）。W&B offline `vintix_go2/wandb/offline-run-20261208_222237-2pd37v9k`
- 評価: `eval_retrain_seed17_mass1.py` 完了（**01:11 UTC**）。要約 `results_retrain_seed17/mass1_summary.json`
- **言えること:** 基準体崩壊は seed=5 の偶然ではない。seed=17 は平均がやや高いが、#18（91%）には遠く及ばない
- **次:** #30 size 残り再開（本 tick で起動済み）

## 大きさ・最終集計（2026-12-05 15:32 UTC・10 seeds）

size 1.0× は質量 1.0× と同じ体なので格子から省略（表では質量 1.0× を流用）。高側崖 **1.1×**。低側は 0.5× でも平均 **24.7%**（崖未達・`cliffs.size.lo=null`）。

| 大きさ倍率 | #31 複数専門家 | #18 単一専門家 |
|------------|----------------|----------------|
| 0.5× | **24.7±7.3%** | 0% |
| 0.55× | **91.6±1.0%** | 0% |
| 0.6× | **93.1±1.6%** | 9.7±1.5% |
| 0.65× | 92.0±1.7% | 97.6±1.6% |
| 0.7× | 91.0±1.5% | 97.6±1.7% |
| 0.8× | 88.2±2.6% | 94.9±1.6% |
| 0.9× | 77.1±2.0% | 92.9±1.4% |
| **1.0×（質量流用）** | **14.2±3.9%** | **91.2±0.7%** |
| **1.1×** | **0%（高側崖）** | 58.9±2.9% |
| 1.15× | （スキップ） | **0%（崖）** |

図: `figures/go1_size_multiexpert_vs_go1data1m_completion_mean_std.png`

## 一覧

`configs/experts_300.json`

## 実行ログ

### 2026-12-09 01:20 UTC: seed17 再学習完了・基準体崩壊は再現

- **分かったこと:** 同データ・seed=17 再学習の mass 1.0× 完走 **28.3±13.0%**・return **6.68±2.71**（元 seed=5 は 14.2%・4.08）。#18 は 91.2%・20.5。崩壊は学習 seed 単独では説明できない
- **実行内容:** 学習＋評価パイプライン完了を確認。#30 size を STOP 解除して再開（pipeline PID **154917**、size 0.55 seed6–9）
- **考察:** 専門家行動衝突（複数歩き方の無条件混合）仮説と整合。seed17 の分散が大きいが、最良でも 52% で #18 に届かない
- **成果物:** `models/go1_multiexpert_300_5epochs_seed17/`、`results_retrain_seed17/`、`mass1_summary.json`、`logs/RETRAIN_SEED17_PIPELINE_DONE`
- **次:** #30 size 0.55 残り＋0.5× → #21 最終比較 → #11 再開判断

### 2026-12-05 22:15 UTC: 評価完了・質量／大きさ最終比較

- **分かったこと:** `eval_go1 finished`（**15:32 UTC**）。done **180**/380・skipped **200**。質量崖 lo=**0.25** / hi=**1.1**。大きさ高側崖 **1.1×**、低側は 0.5× **24.7±7.3%**（崖なし）。基準 **1.0× は 14.2%** のまま。大きさ 0.55× **91.6%**（#18 は 0%）
- **実行内容:** 最終集計。`make_mass_figure.py` / `make_size_figure.py`。#30 size 再開を同 tick で起動
- **考察:** 「専門家シード多様性で高側崖が外へ」は質量・大きさとも支持されない。歩行帯が軽い／小さい側へずれ、基準体で崩れる。小型側（0.5–0.6×）では #18 より広い
- **成果物:** `figures/go1_{mass,size}_multiexpert_vs_go1data1m_completion_mean_std.png`、`results/go1/vintix/{mass,size}/`、`eval_go1_status.json`
- **次:** #30 size 再開（残り ≈73 jobs）。#11 は #30 size 完了後に判断。size_density は案Bどおりやらない

### 2026-12-05 13:00 UTC: 質量完了（崖 0.25–1.1）・size 高側崖 1.1×

- **分かったこと:** 評価 **162/380**（skipped **200**）。質量は最終（lo=**0.25** / hi=**1.1**）。**0.4× は 93.9%** と軽量側で強く、**1.0× は 14.2%** のまま。size 高側崖も **1.1×**（#18 は 1.15×）。size 0.6–0.9× は高完走で、0.6× は #18（9.7%）より高い。残りは size **0.55 / 0.5**（≈18 jobs）
- **実行内容:** 質量最終集計・size 途中集計。`make_mass_figure.py` / `make_size_figure.py`。eval PID **2587004** には未接触
- **考察:** 「専門家シード多様性で崖が外へ」は質量・大きさの高側とも支持されない。歩行帯が軽い／小さい側へずれ、基準体（1.0×）で崩れるパターンが両軸で一致。軽量・小型側では逆に #18 より広い
- **成果物:** `figures/go1_mass_multiexpert_vs_go1data1m_completion_mean_std.png`、`figures/go1_size_multiexpert_vs_go1data1m_completion_mean_std.png`、`results/go1/vintix/{mass,size}/`
- **次:** size 0.55/0.5 完了 → 最終比較。その後 #30 size / #11 再開判断

### 2026-12-04 21:00 UTC: 質量高側崖 1.1×・基準体で完走崩壊

- **分かったこと:** 評価 **70/380**（skipped **110**）。`cliffs.mass.hi=1.1`（1.15×以降スキップ）。質量 **1.0× 完走 14.2±3.9%**（#18 は 91.2%）。**1.1× 全シード 0%**（#18 は 61%、崖は 1.15×）。軽い側 0.55–0.8× は高完走で、0.55× は #18（17%）より高い
- **実行内容:** `make_mass_figure.py` で #18 比較図を作成。稼働中の eval（PID **2587004**）には未接触
- **考察:** 「専門家シード多様性で崖が外へ動く」仮説は、この質量高側・基準体では支持されない。むしろ歩行帯が軽い側へずれ、基準質量で崩れる。学習設定は go1_data1M と同型なので、差は履歴の中身（複数専門家ノイズ）側の可能性が高い。size 軸と質量低側（0.5→0.25）は未了
- **成果物:** `figures/go1_mass_multiexpert_vs_go1data1m_completion_mean_std.png`、`results/go1/vintix/mass/`、`eval_go1_status.json`
- **次:** 質量低側完了 → size。完了後に最終比較。`#11` STOP / `#30` size 後回し維持

### 2026-12-04 09:04 UTC: 学習完了 → Go1 体スケール評価起動

- **分かったこと:** Vintix 5 epoch 完了（`TRAIN_300_DONE` **2026-12-04T08:59:16Z**）。チェックポイント `models/go1_multiexpert_300_5epochs/.../0004_epoch`（group `go1_locomotion`、params 同型）。学習壁時計 ≈**1.83 h**（見積もり 1.8 h どおり）
- **実行内容:** `eval_go1_pipeline.py` / `eval_go1_worker.py` を追加（#30 と同格子・early-stop・mass+size のみ）。`setsid nohup` で評価起動（pipeline PID **2587004**、並列 4）
- **結果:** 380 jobs 予定。いま mass 1.0× seed0–3 実行中。ETA 目安 ≈**10–12 h**（崖が go1_data1M と同程度なら **2026-12-04 21:00 UTC** 前後）。`#11` STOP・`#30` size 後回しは維持
- **次:** 崖が出たら途中集計 → go1_data1M（#18）と比較図

### 2026-12-04 07:09 UTC: 収集完了確認 → Vintix 学習起動

- **分かったこと:** 並列蒸留は予定どおり完了。env0–9 に expert_seed 1–10 が付き、遷移合計 **10,004,565**（目標 10×1M）。steps/epoch=**9750**・params=**1,231,706** で go1_data1M と同型
- **実行内容:** `train_vintix_300.sh` を `setsid nohup` で起動（bash PID **2582273**、python **2582279**）。出力 `models/go1_multiexpert_300_5epochs/`
- **結果:** 学習開始（≈7.5 it/s）。ETA 目安 **≈1.8 h**（**2026-12-04 09:00 UTC** 前後）。`#11` STOP・`#30` size 後回しは維持
- **次:** 学習完了（`TRAIN_300_DONE`）→ Go1 体スケール評価（mass/size）→ 単一専門家 go1_data1M と比較

### 2026-12-03 15:53 UTC: 専門家完了 → 並列蒸留を起動

- **分かったこと:** 案Bどおり #30 質量完了後に専門家 seed02–10 の 300 iter 学習が完了。smoke（20k×10）で 10 専門家それぞれに軌跡が付き、壁時計 **504.8 s** → 1M 換算 ≈**7.0 h**（12 h ガード内）
- **実行内容:** `collect_multiexpert_parallel.py`（env i ← 専門家 i）を `setsid nohup` で起動（親 PID **2557213**）。`#11` STOP 維持
- **結果:** 収集開始。出力先 `data/go1_multiexpert_300/`。ETA 目安 **2026-12-03 23:08 UTC**（実測完了 21:49 UTC）
- **次:** 収集完了 → `train_vintix_300.sh` → 体スケール評価。その後 #30 size 再開 / #11 再開判断

### 2026-12-02 予約

- `#30` 評価完了待ちの waiter を武装
- 机上調査 `#32` `#33` を並行開始
