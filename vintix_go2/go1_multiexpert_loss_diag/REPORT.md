# #36 10専門家 Vintix：ロスとエポック診断（報告）

Issue: [#36](https://github.com/ishiishiishii/vintix/issues/36)（元 [#31](https://github.com/ishiishiishii/vintix/issues/31)）  
実験: `vintix_go2/go1_multiexpert_loss_diag/`／ブランチ: `exp/ppo-term-orient`  
Notion: https://app.notion.com/p/36-10-Vintix-434d65e6123f819c8d95d4abd100acb9

## いまの結論

action loss は 15 epoch までほぼ平坦（≈1.54–1.64）だが、基準質量 1.0× の歩行は **ep5→15 で改善**（完走 **89.5%±1.8** / return **19.22±0.39**）したあと、**ep20 で崩壊**（完走 **3.7%±6.7** / return **1.46±1.38**）。その後 ep25–30 は 11–12% 台、**ep35 は 2.5%±5.9** / **1.20±1.20** まで再悪化し、連続 2 点未改善で頭打ち停止（#37 完了）。**採用 ckpt は ep15（`0014_epoch`）**。追加 epoch は単調改善ではない。質量格子（`0014_epoch`・15ep）の崖は **低側 0.25× / 高側 1.2×**。

## 主な結果（質量 1.0×・10 env × 10 ep × 10 seeds）

| 学習 epoch | ckpt | 完走率 mean±std | return mean±std |
|-----------:|------|----------------:|----------------:|
| 5 | `0004_epoch` | **39.4%±14.1** | **8.87±2.89** |
| 10 | `0009_epoch` | **77.5%±4.6** | **16.38±0.91** |
| **15（採用）** | `0014_epoch` | **89.5%±1.8** | **19.22±0.39** |
| 20（#37） | `0019_epoch` | **3.7%±6.7** | **1.46±1.38** |
| 25（#37） | `0024_epoch` | **12.5%±7.9** | **3.39±1.65** |
| 30（#37） | `0029_epoch` | **11.0%±7.7** | **3.11±1.56** |
| **35（#37・停止）** | `0034_epoch` | **2.5%±5.9** | **1.20±1.20** |

比較: 元 #31 の 5 epoch モデルは 14.2% / 4.08。Go1 のみ学習の同体 Vintix（#18）は 91.2% / 20.5。

図: `figures/go1_multiexpert_mass1_completion_return_vs_epoch_final_mean_std.png`、`figures/train_action_loss_vs_step.png`  
数値: `results/extra_epochs_mass1_summary.json`、`results/mass1_epochs_summary.json`  
停止理由: `plateau_2_points`（完走が連続 2 点で改善せず。`logs/EXTRA_EPOCHS_PLATEAU_DONE`）

## 質量格子（0014・最終・2026-12-14 21:29 UTC）

評価: 10 env × 10 ep × 10 seeds。early-stop で遠方 90 jobs スキップ（done 120 / total 210）。崖: `lo=0.25` / `hi=1.2`。

| 質量倍率 | 完走 mean±std | return mean±std |
|---------:|--------------:|----------------:|
| **0.25×** | **0%（低側崖）** | **0.01±0.06** |
| 0.4× | **95.9%±2.6** | **10.45±0.17** |
| 0.5× | **99.3%±1.1** | **16.70±0.17** |
| 0.55× | **99.2%±0.9** | **17.46±0.15** |
| 0.6× | **99.1%±1.1** | **17.19±0.18** |
| 0.7× | **98.1%±1.3** | **17.49±0.22** |
| 0.8× | **96.8%±1.6** | **18.50±0.30** |
| 0.9× | **93.4%±1.5** | **19.19±0.32** |
| 1.0× | **89.5%±1.8** | **19.22±0.39** |
| 1.1× | **49.7%±9.7** | **10.94±1.87** |
| 1.15× | **5.4%±5.6** | **2.06±1.15** |
| **1.2×** | **0%（高側崖）** | **0.73±0.05** |

#31（5 epoch）との崖比較: 低側とも **0.25×**。高側は #31 **1.1×** → 本実験 **1.2×**。

図: `figures/go1_multiexpert_mass_grid_0014_completion_return_mean_std.png`  
数値: `results/mass_grid_0014_summary.json`

## いま言えること

- imitation loss の追加低下は小さいが、**基準体の完走・報酬は ep5→15 で明確に上がる**。
- **ep15→20 では基準体が崩壊する**（89.5%→3.7%）。ep25–30 は 11–12% 台、ep35 は 2.5% まで再悪化し、**ep15 には戻らない**。
- #37 は頭打ち規則どおり **ep35 で停止**。採用は `pick_best`＝**ep15（`0014`）**。
- 崩壊 ckpt からの継続学習では回復しにくい（本曲線では未回復）。
- 15 epoch までの追加学習は重い側の耐性を少し伸ばす（高側崖 1.1×→1.2×）。軽い側の崖位置は動かない。
- 軽い側は完走が高くても return は 1.0× 付近が最大。完走だけでは OOD 品質を誤る。

## まだ言えないこと

- 崩壊の原因（過学習・数値・データ衝突のどれか）。
- 元 #31 の 5 epoch と再学習 5 epoch（39%）の差の原因。
- 大きさ軸での同 ckpt 評価（本 Issue の範囲外）。

## デモ動画（0014・2026-12-16）

採用 ckpt（15 epoch / `0014_epoch`）で質量を変えたときの歩行クリップ（各 240 step）。

| 質量 | 役割 | 格子（10 seeds） | 動画 |
|-----:|------|------------------|------|
| 1.0× | 基準・歩ける | 完走 89.5% / return 19.22 | `figures/demo_videos/go1_vintix_mass_s1p000_nominal.mp4` |
| 1.1× | 少し歩けない | 完走 49.7% / return 10.94 | `figures/demo_videos/go1_vintix_mass_s1p100_upper_edge.mp4` |
| 1.2× | 崖・歩けない | 完走 0% / return 0.73 | `figures/demo_videos/go1_vintix_mass_s1p200_upper_fail.mp4` |
| 0.5× | 軽い側 | 完走 99.3% / return 16.70 | `figures/demo_videos/go1_vintix_mass_s0p500_lower_ok.mp4` |

## 次

- [#37](https://github.com/ishiishiishii/vintix/issues/37) は完了（頭打ち・採用 ep15）。以降の本線 ckpt は `0014_epoch`。
- 本 Issue（#36）の完了条件（loss 図＋質量1.0×＋質量格子＋デモ動画）は満たした。
- 形態観測連結（#30）の追加 epoch は同一 Issue で、#39 評価完了後に起動する。
