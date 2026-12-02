# 観測に形態を連結する AD

Issue: [#30](https://github.com/ishiishiishii/vintix/issues/30)  
ブランチ: `exp/dr-narrow-morph-obs-concat`  
比較: [#21](https://github.com/ishiishiishii/vintix/issues/21) 形態なし / [#29](https://github.com/ishiishiishii/vintix/issues/29) 専用エンコーダ＋先頭  
Notion: [形態情報付きAD（DR履歴→Go1評価）](https://app.notion.com/p/AD-DR-Go1-428d65e6123f816993faec2cc9b65518)

## 目的・問い

形態の要約ベクトルを、**毎ステップの観測末尾に連結して既存の観測エンコーダに通す**と、#29（専用エンコーダ＋先頭トークン）より安定に効くか。#21 より Go1 適応は良くなるか。

## 方法・設定

| 項目 | 値 |
|------|-----|
| データ | #21/#29 と同じ narrow 成功 65 体 |
| 形態 | #29 と同じ 8 次元 z-score（`configs/body_params.json`） |
| 入れ方 | `obs_body_concat=true`（専用 body トークンなし） |
| 学習 | epochs=5, context=2048, sparsity=128, batch=8 |
| 起動 | #11 の現ジョブ区切りで STOP → 学習 → 収集再開 |

## 状態

- [x] Issue #30・本 README・共通フラグ `obs_body_concat`
- [x] 学習開始（#11 seed5 を 55/100 で区切り）
- [ ] 学習完了（0004_epoch）→ Go1 評価（early-stop）
- [ ] #21/#29 比較と Notion 詳細更新

## 実行ログ

### 2026-12-02 01:40 UTC: 学習が epoch≈3/5、評価 waiter を追加

- **分かったこと:** #11 を seed5 **55/100** で区切ったあと、観測連結の学習が走っている。ckpt は `0000`–`0002` 済み。いま 4 本目の epoch が約 **82%**（1 epoch ≈3.19 h）
- **実行内容:** `eval_go1_pipeline.py` / `eval_go1_worker.py` / `run_eval_and_report.sh` を実験ディレクトリに用意。`wait_train_then_eval_resume.sh` を起動（PID **2459158**）。学習プロセスには未接触
- **結果:** 学習 ETA ≈**2026-12-02 05:25 UTC**。学習後の train waiter が #11 を一度再開 → 次ジョブ区切りで本評価 → 再再開
- **次:** 学習完了・Go1 1.0× の完走率を #21/#29 と比較

### 2026-12-01 22:30 JST: 実験ディレクトリと学習予約

- **分かったこと:** #29 は専用エンコーダ方式。次は観測連結で入れ方を比較する
- **実行内容:** `obs_body_concat` を `train_vintix` / dataloader / `save_vintix` に追加。本ディレクトリと `wait_collect_job_then_train.sh` を用意
- **結果:** 学習は未開始（#11 現ジョブ完了待ち）
- **次:** 学習完了後に評価・Notion 追記
