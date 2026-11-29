# Robot specs (A1)

出典: URDF = `embodiment_schema.parse_urdf_physics` / 関節 limit。制御 = `train.py` の各 `get_*_cfgs`。

| robot | mass [kg] | thigh [m] | calf [m] | leg [m] | base L [m] | base W [m] | base H [m] | τ mean [N·m] | ω max [rad/s] | kp | kd | action_scale [rad] | init z [m] | num_obs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| go1 | 13.1 | 0.213 | 0.213 | 0.426 | 0.3762 | 0.0935 | 0.114 | 27.65 | 30.1 | 20 | 0.5 | 0.25 | 0.42 | 45 |
| go2 | 15.02 | 0.213 | 0.213 | 0.426 | 0.3762 | 0.0935 | 0.114 | 27.65 | 30.1 | 20 | 0.5 | 0.25 | 0.42 | 45 |
| a1 | 13.74 | 0.2 | 0.2 | 0.4 | 0.267 | 0.194 | 0.114 | 33.5 | 21 | 20 | 0.5 | 0.25 | 0.42 | 45 |
| minicheetah | 8.252 | 0.2705 | 0.2146 | 0.4851 | 0.2755 | 0.197 | 0.0985 | None | None | 20 | 0.5 | 0.25 | 0.4 | 45 |

## DR narrow Go2（生成 100 体の分布）

- ディレクトリ: `vintix_go2/dr_robots_ppo_history/dr_narrow_genloco/generated`
- 質量 [kg]: min=10.628476180000003 max=19.519088600000003 mean=14.8928045699 std=2.5754966027131414 n=100
- 脚長 [m]: min=0.205888 max=0.756514 mean=0.43906994 std=0.13233246695847697
- alpha: min=0.80414966155428 max=1.19560460539024 mean=0.9894920942322006
- 制御: DR narrow 個体は Go2 の env_cfg（kp=20, kd=0.5, action_scale=0.25）を流用。形態は URDF 生成で変動。go2_domain_randomized_env の質量スケール (0.9–1.1) とは別系統。

## 単位メモ

- 質量: kg / 長さ: m / 角度・関節速度: rad, rad/s / トルク上限: N·m（URDF `limit/@effort`）
- kp, kd: Genesis `set_dofs_kp` / `set_dofs_kv` に渡すスカラー（全関節同一）
- action_scale: ネットワーク出力 × scale + default_dof_pos → 目標関節角 [rad]

