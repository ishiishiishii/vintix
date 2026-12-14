# #36 10専門家 Vintix：ロスとエポック診断（報告）

Issue: [#36](https://github.com/ishiishiishii/vintix/issues/36)（元 [#31](https://github.com/ishiishiishii/vintix/issues/31)）  
実験: `vintix_go2/go1_multiexpert_loss_diag/`／ブランチ: `exp/ppo-term-orient`  
Notion: https://app.notion.com/p/36-10-Vintix-434d65e6123f819c8d95d4abd100acb9

## いまの結論

action loss は 15 epoch までほぼ平坦（ep0 末≈1.64 → ep14 末≈1.54）だが、**基準質量 1.0× の歩行は epoch を増やすほど大きく改善**する。15 epoch では完走 **89.5%±1.8**・return **19.22±0.39**（10 seeds）で、Go1 のみ学習の同体 Vintix（#18: 91.2% / 20.5）に近づく。loss の頭打ち＝歩行の頭打ちではない。

## 主な結果（質量 1.0×・10 env × 10 ep × 10 seeds）

| 学習 epoch | ckpt | 完走率 mean±std | return mean±std |
|-----------:|------|----------------:|----------------:|
| 5 | `0004_epoch` | **39.4%±14.1** | **8.87±2.89** |
| 10 | `0009_epoch` | **77.5%±4.6** | **16.38±0.91** |
| 15 | `0014_epoch` | **89.5%±1.8** | **19.22±0.39** |

比較: 元 #31 の 5 epoch モデルは 14.2% / 4.08。Go1-only Vintix（#18）は 91.2% / 20.5。

図: `figures/go1_mass1_completion_return_by_epoch.png`、`figures/train_action_loss_vs_step.png`  
数値: `results/mass1_epochs_summary.json`、`results/loss_by_epoch.json`

## いま言えること

- imitation loss の追加低下は小さいが、**基準体の完走・報酬は ep5→15 で明確に上がる**。
- 再学習の 5 epoch 時点でも元 #31（14%）より高い（39%）。学習の確率性や設定差の可能性あり。切り分けは未実施。
- 専門家行動衝突（ペア L2≈1.43）は loss 下限の説明としては残るが、「5 epoch で基準体が崩れるのは未収束だけ」という単純仮説は、**epoch を増やせば基準体はほぼ直る**方向に修正される。

## 質量格子（0014・高側中間・2026-12-14）

| 質量倍率 | 完走 mean±std | return mean±std |
|---------:|--------------:|----------------:|
| 1.0× | **89.5%±1.8** | **19.22±0.39** |
| 1.1× | **49.7%±9.7** | **10.94±1.87** |
| 1.15× | **5.4%±5.6** | **2.06±1.15** |
| **1.2×** | **0%**（高側崖） | **0.73±0.05** |

比較: #31（5 epoch）の高側崖は **1.1×（0%）**。図: `figures/go1_multiexpert_mass_grid_0014_highside_partial_completion_return_mean_std.png`

## まだ言えないこと

- 軽い側（0.9×以下）の崖位置（評価中）。
- 元 #31 の 5 epoch と再学習 5 epoch の差の原因。
- 15 より多い epoch でさらに崖が動くか（ユーザーメモ・未着手）。

## 次

- 質量格子の低側完了後に最終集計・図更新。
- 追加 epoch（30/50 等）は別 Issue。実行は判断後。
