# Go1 multi-expert noise distillation (#31)

Issue: [#31](https://github.com/ishiishiishii/vintix/issues/31)  
Branch: `exp/go1-multiexpert-noise-ad`  
Notion: [体スケールのゼロショット限界（3方策比較）](https://app.notion.com/p/41ad65e6123f816093d0ebc4bb281f25)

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
- [ ] Go1 体スケール評価（mass 高側崖確定・低側と size 進行中）

## 質量・途中集計（2026-12-04 21:00 UTC・10 seeds）

比較相手: 単一専門家 `go1_data1M`（#18 / `same_body_scale_zeroshot`）。完走 = 1000 step 転倒なし。

| 質量倍率 | #31 複数専門家 | #18 単一専門家 |
|----------|----------------|----------------|
| 0.55× | **95.3±2.1%** | 17.3±5.0% |
| 0.6× | 94.7±1.9% | 96.8±2.5% |
| 0.7× | 92.9±2.0% | 97.5±1.0% |
| 0.8× | 89.9±1.1% | 95.8±1.2% |
| 0.9× | 79.3±4.3% | 93.6±0.8% |
| **1.0×** | **14.2±3.9%** | **91.2±0.7%** |
| **1.1×** | **0%（高側崖）** | 61.0±4.6% |
| 1.15× | （early-stop でスキップ） | **0%（崖）** |

図: `figures/go1_mass_multiexpert_vs_go1data1m_completion_mean_std.png`

## 一覧

`configs/experts_300.json`

## 実行ログ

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
