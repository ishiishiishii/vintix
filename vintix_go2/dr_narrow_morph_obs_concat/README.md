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
- [ ] 学習（waiter 予約）
- [ ] Go1 / ID 評価と #21/#29 比較
- [ ] Notion 詳細更新

## 実行ログ

### 2026-12-01 22:30 JST: 実験ディレクトリと学習予約

- **分かったこと:** #29 は専用エンコーダ方式。次は観測連結で入れ方を比較する
- **実行内容:** `obs_body_concat` を `train_vintix` / dataloader / `save_vintix` に追加。本ディレクトリと `wait_collect_job_then_train.sh` を用意
- **結果:** 学習は未開始（#11 現ジョブ完了待ち）
- **次:** 学習完了後に評価・Notion 追記
