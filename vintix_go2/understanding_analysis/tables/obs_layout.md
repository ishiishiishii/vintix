# Observation layout (A2)

出典: 各 `*_env.py` の `obs_buf = torch.cat([...])`。Go1 / Go2 / A1 / MiniCheetah は **同一の 45 次元レイアウト**（`train.py` の `obs_cfg["num_obs"]=45` と一致）。

## 共通レイアウト（45 次元）

| インデックス | 次元数 | 意味 | 単位（スケール前） | 観測スケール | コード |
|---:|---:|---|---|---:|---|
| 0–2 | 3 | 胴体角速度 `base_ang_vel` | rad/s | `obs_scales["ang_vel"]`（既定 0.25） | `*_env.py` step 内 |
| 3–5 | 3 | 投影重力 `projected_gravity`（胴体座標での重力方向） | 無次元（単位ベクトル成分） | なし（そのまま） | 同上 |
| 6–8 | 3 | 速度指令 `commands`（vx, vy, yaw_rate）× `commands_scale` | m/s, m/s, rad/s | 指令側スケール | 同上 |
| 9–20 | 12 | 関節角 − デフォルト姿勢 `(dof_pos - default_dof_pos)` | rad | `obs_scales["dof_pos"]`（既定 1.0） | 同上 |
| 21–32 | 12 | 関節角速度 `dof_vel` | rad/s | `obs_scales["dof_vel"]`（既定 0.05） | 同上 |
| 33–44 | 12 | **直前ステップの行動** `actions`（ネットワーク出力そのもの。PD 前） | 無次元（× `action_scale` で rad） | なし | 同上 |

合計: 3+3+3+12+12+12 = **45**。

## ロボットごとの違い

| robot | num_obs | レイアウト差 | 関節名の並び（`joint_names`） | 備考 |
|-------|--------:|--------------|-------------------------------|------|
| go1 | 45 | なし（共通） | FR/FL/RR/RL × hip/thigh/calf | `go1_env.py` |
| go2 | 45 | なし（共通） | 同上 | `go2_env.py`。DR narrow もこの env を流用 |
| a1 | 45 | なし（共通） | 同上（Unitree 命名） | `a1_env.py` |
| minicheetah | 45 | なし（共通） | `torso_to_abduct_*` / `abduct_*_to_thigh_*` / `thigh_*_to_knee_*` | スロット意味は同じ 12 関節。名前だけ異なる |

## 統計メモ（コード上の既定スケール）

Go2 既定（他 3 機も同値を `get_*_cfgs` で使用）:

| キー | 値 | 効き |
|------|---:|------|
| `obs_scales.ang_vel` | 0.25 | 角速度を小さく見せる |
| `obs_scales.dof_pos` | 1.0 | 関節角オフセットはそのまま |
| `obs_scales.dof_vel` | 0.05 | 関節速度を大きく圧縮 |
| `obs_scales.lin_vel` | 2.0 | **観測には未使用**（コメント上の lin_vel スロット無し） |

## 気づき

1. **線形速度は観測に入っていない**（指令と角速度・重力・関節・前回行動のみ）。「自分の前進速度」はポリシーから直接は見えない。
2. 関節角は **絶対角ではなくデフォルト姿勢からの差分**。ただし行動側は「差分に `action_scale` を掛けた目標」なので、デフォルト姿勢そのもののロボット差は観測・行動の両方に残る（A3 で定量化）。
3. MiniCheetah だけ関節命名が違うが、**次元割当は同じ**。埋め込みや CKA でロボット差を見るときは名前ではなくインデックスで揃えてよい。
