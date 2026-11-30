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

倍率付き Go1 は、評価パイプライン側でスケール後 URDF／質量から同 8 次元を作り、同じ `body_stats` で正規化する（学習開始前に eval 側へ接続）。
