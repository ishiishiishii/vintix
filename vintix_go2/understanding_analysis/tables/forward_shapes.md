# D2: 順伝播 shape 追跡

- 設定: `vintix_go2/configs/train_config.yaml`（context_len=1024, depth=3, hidden=256）
- メタデータ: `vintix_go2/all_robots_onegroup_20260601/checkpoints/0015_epoch/metadata.json`
- タスク: `go1_walking_ad` / batch=1 / device=cpu
- 入力: 入力は shape 確認用の合成 SAR（seed=0）。数値の mean/std は意味を持たない。学習済み重みは未ロード（shape は重み非依存）。
- manual 経路 vs `model.forward` の max|Δ|: **0.00e+00**

## 各段の shape

| 段 | shape | dtype | mean | std | 単位 |
|----|-------|-------|------|-----|------|
| `input_observation` | `[1024, 33]` | float32 | -0.01308 | 1.001 | proprio (scaled as in H5) |
| `input_prev_action` | `[1024, 12]` | float32 | -0.0001203 | 0.999 | action (pre-scale, env units) |
| `input_prev_reward` | `[1024, 1]` | float32 | -5.399e-05 | 0.02004 | reward |
| `obs_embedding` | `[1024, 127]` | float32 | -1.259e-09 | 0.9999 | emb |
| `action_embedding` | `[1024, 127]` | float32 | 3.41e-10 | 1 | emb |
| `reward_embedding` | `[1024, 2]` | float32 | 0.3084 | 0.05649 | emb |
| `sar_tokens_after_encoder` | `[1, 1024, 256]` | float32 | 0.0026 | 0.9964 | emb |
| `transformer_block_0` | `[1, 1024, 256]` | float32 | 0.001247 | 1.006 | hidden |
| `transformer_block_1` | `[1, 1024, 256]` | float32 | 0.001491 | 1.015 | hidden |
| `transformer_block_2` | `[1, 1024, 256]` | float32 | 0.003259 | 1.024 | hidden |
| `transformer_ln_f` | `[1, 1024, 256]` | float32 | -1.133e-10 | 1 | hidden |
| `head_predicted_action` | `[1024, 12]` | float32 | -0.01297 | 0.05822 | action |

## エンコーダ／デコーダ分担

- タスク数: **4** / グループ数: **1** （`quadruped_locomotion`）
- Transformer パラメータ: **991,616**（共有）
- デコーダ（group あたり）: **200,460**
- 総パラメータ: **1,231,706**
- All_onegroup では 4 機が同一 group のためエンコーダもデコーダも 1 組だけ。「デコーダがロボット差を担う」は構造上はグループ分割時にのみ分離される。同一グループ内の機体差は共有エンコーダ＋共有 Transformer＋共有デコーダが担う。

