# 形態ベクトル定義（第1波・#29）

## 次元（8・固定順）

| # | 名前 | 単位 | 出典 |
|---|------|------|------|
| 0 | total_mass_kg | kg | URDF 慣性合計（履歴 `body.json`） |
| 1 | base_mass_kg | kg | base link |
| 2 | base_length_m | m | 胴 AABB |
| 3 | base_width_m | m | 胴 AABB |
| 4 | base_height_m | m | 胴 AABB |
| 5 | thigh_length_m | m | 大腿相当長 |
| 6 | calf_length_m | m | 下腿相当長 |
| 7 | leg_length_m | m | thigh+calf |

- スキーマ: `scripts/embodiment_schema.py` の `BODY_PARAM_NAMES`（v1）
- **入れないもの（第1波）:** 摩擦・PD・トルク限界・GenLoco α などの生成係数（#21 比較を質量・寸法系に揃える）

## 正規化

- 方式: **学習セット（narrow 成功 65 体）上の成分ごと z-score**（`normalization=global`）
- 統計: `body_params.json` の `body_stats.mean` / `std`
- 評価の Go1（`go1_walking_ad`）も同じ統計で正規化（holdout）

## ファイル

- `configs/body_params.json` … `train_vintix.py --body_params_path` に渡す
- 再生成: `python dr_narrow_morph_conditioned/scripts/build_body_params.py`

## 体スケール評価時

倍率付き Go1 は `scripts/scaled_go1_body_params.py` で、基準 Go1 の raw 8 次元に
`robot_body_scale_zeroshot.robots.body_scales` と同じ倍率（mass: 質量のみ / size: 寸法のみ・質量一定 /
size_density: 寸法×s・質量×s³）を掛け、学習時の `body_stats` で z-score する。
`eval_go1_worker.py` が点ごとに `body_params_eval.json` を書き `save_vintix --body_params_path` へ渡す。
