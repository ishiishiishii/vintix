# 行動パイプライン（コード追跡）

## 結論
- 行動は **トルクではなく、関節角の目標オフセット（無次元ネットワーク出力）**。
- 実行式（Go1 / Go2 / A1 / MiniCheetah 共通）:
  `target_dof_pos = clip(action) * action_scale + default_dof_pos`
- 出典: `Genesis/examples/locomotion/go1_env.py`（他 `*_env.py` も同型）、
  `action_scale` / `default_joint_angles` は `train.py` の `get_*_cfgs()`。
- 4 機とも `action_scale=0.25`、`clip_actions=100`（事実上クリップ無し）。
- 観測に入る「前回行動」は **スケール前の生 action**（`self.actions`）。

## 単位
| 量 | 単位 | 意味 |
|----|------|------|
| action（ネットワーク出力） | 無次元 | 方策の生出力。概ね数 rad 相当のオフセットを scale で割った値 |
| action * action_scale | rad | デフォルト姿勢からの目標オフセット |
| target_dof_pos | rad | PD 位置制御に渡す絶対目標関節角 |
| default_dof_pos | rad | 立位の基準関節角 |

## 仮説との関係
- 「絶対行動」: 方策はロボット固有の `default_dof_pos` に足すオフセットを出す。
  オフセット分布が機体で系統的に違うなら、共有表現だけでは外挿が難しい根拠になる。
- 統計は学習後半チャンク（収束寄り）から取得（下記 CSV）。

### go1
- scale=0.25, default mean=-0.233 rad, steps=50746, chunks=['950000-999999', '1000000-1000745'], reward_mean=0.0225
- action raw: mean=0.329, std=0.878, p05/p95=-0.99/2.02
- offset [rad]: mean=0.082, std=0.220
- target [rad]: mean=-0.151, std=0.962

### go2
- scale=0.25, default mean=-0.200 rad, steps=50922, chunks=['950000-999999', '1000000-1000921'], reward_mean=0.0213
- action raw: mean=0.166, std=0.846, p05/p95=-1.05/1.84
- offset [rad]: mean=0.041, std=0.211
- target [rad]: mean=-0.159, std=0.970

### a1
- scale=0.25, default mean=-0.200 rad, steps=50101, chunks=['950000-999999', '1000000-1000100'], reward_mean=0.0208
- action raw: mean=-0.002, std=0.890, p05/p95=-1.62/1.68
- offset [rad]: mean=-0.000, std=0.222
- target [rad]: mean=-0.200, std=1.028

### minicheetah
- scale=0.25, default mean=0.233 rad, steps=50837, chunks=['950000-999999', '1000000-1000836'], reward_mean=0.0204
- action raw: mean=-0.485, std=1.190, p05/p95=-3.00/1.20
- offset [rad]: mean=-0.121, std=0.298
- target [rad]: mean=0.112, std=1.019

## ロボット間のオフセット比較（学習後半）
| robot | offset mean [rad] | offset std [rad] | action mean | action std |
|-------|-------------------:|-----------------:|------------:|-----------:|
| go1 | 0.0822 | 0.2196 | 0.3286 | 0.8783 |
| go2 | 0.0414 | 0.2114 | 0.1655 | 0.8456 |
| a1 | -0.0005 | 0.2224 | -0.0018 | 0.8896 |
| minicheetah | -0.1212 | 0.2976 | -0.4849 | 1.1905 |

- offset mean の機体間レンジ: -0.1212 … 0.0822 rad （差 0.2034）
- offset std の機体間レンジ: 0.2114 … 0.2976 rad
- 注意: 軌道は各機 `*_trajectories` の env_0000・学習後半チャンク。 指令分布・エピソード長が完全同一ではないため、差は「系統的機体差の候補」まで。
