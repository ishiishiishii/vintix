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

→ **追加 epoch だけでは imitation loss はほとんど下がらない。** 未収束というより、多専門家の行動衝突で下限が高い可能性が強い。

## 方針（残り）

1. ~~15 epoch 再学習 + loss 図化~~（済）
2. **実行中:** epoch 5 / 10 / 15 の ckpt で質量 1.0× を 10 seed 評価（完走＋報酬）
3. 評価で改善しなければ、行動衝突仮説を主因としデータ／蒸留設計側へ戻る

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
