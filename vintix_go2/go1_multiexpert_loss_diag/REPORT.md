# #36 10専門家 Vintix：ロスとエポック診断（報告）

Issue: [#36](https://github.com/ishiishiishii/vintix/issues/36)（元 [#31](https://github.com/ishiishiishii/vintix/issues/31)）  
実験: `vintix_go2/go1_multiexpert_loss_diag/`／ブランチ: `exp/ppo-term-orient`  
Notion: https://app.notion.com/p/36-10-Vintix-434d65e6123f819c8d95d4abd100acb9

## いまの結論

action loss は 15 epoch までほぼ平坦（ep5≈1.63 → ep15≈1.54）だが、**基準質量 1.0× の歩行は epoch を増やすほど大きく改善**する。15 epoch では完走 **89.5%**・return **19.22**（10 seeds）で、Go1 のみ学習の同体 Vintix（#18: 91.2% / 20.5）に近づく。loss の頭打ち＝歩行の頭打ちではない。

## 主な結果（質量 1.0×・10 env × 10 ep × 10 seeds）

| 学習 epoch | ckpt | 完走率 mean±std | return mean±std |
|-----------:|------|----------------:|----------------:|
| 5 | `0004_epoch` | **39.4%±13.4** | **8.87±2.74** |
| 10 | `0009_epoch` | **77.5%±4.3** | **16.38±0.87** |
| 15 | `0014_epoch` | **89.5%±1.7** | **19.22±0.37** |

比較: 元 #31 の 5 epoch モデルは 14.2% / 4.08。Go1-only Vintix（#18）は 91.2% / 20.5。

図: `figures/go1_multiexpert_mass1_completion_return_vs_epoch_mean_std.png`  
数値: `results/mass1_epochs_summary.json`（一次ソース: `results/epoch05|10|15/`）

## いま言えること

- imitation loss の追加低下は小さいが、**基準体の完走・報酬は ep5→15 で明確に上がる**。
- 再学習の 5 epoch 時点でも元 #31（14%）より高い（39%）。学習の確率性や設定差の可能性あり。切り分けは未実施。
- 専門家行動衝突（ペア L2≈1.43）は loss 下限の説明としては残るが、「5 epoch で基準体が崩れるのは未収束だけ」という単純仮説は、**epoch を増やせば基準体はほぼ直る**方向に修正される。

## まだ言えないこと

- 15 epoch モデルが質量 OOD（例: 0.25×・1.1×）でどうなるか（未評価）。
- 元 #31 の 5 epoch と再学習 5 epoch の差の原因。
- 本線の学習 epoch を 15 に固定すべきか（計算コストとのトレードオフ）。

## 次

- パス修正再評価（`mass1_0004/0009/0014`）が終わるまで監視（一次数値は上記で確定）。
- OOD 質量や学習 epoch 方針は判断材料として Issue / Notion に残す。
