# AD データセット構造（C1）

参照設定: `train_config.yaml`（context_len=1024, batch_size=4）＋`all_onegroup_config.yaml`。

## ディスク上の H5（1 env ファイル）

| ロボット | chunks | proprio shape（先頭 chunk） | action | reward |
|---------|--------|------------------------------|--------|--------|
| go1 | 21 | `[50001, 33]` | `[50000, 12]` | `[50000]` |
| go2 | 21 | `[50001, 33]` | `[50000, 12]` | `[50000]` |
| a1 | 21 | `[50001, 33]` | `[50000, 12]` | `[50000]` |
| minicheetah | 21 | `[50001, 33]` | `[50000, 12]` | `[50000]` |

## DataLoader が返す 1 サンプル（Go1 sample0）

| キー | shape | min | max | mean | std | 単位メモ |
|------|-------|-----|-----|------|-----|----------|
| `observation` | `[1024, 33]` | -1.904 | 3.463 | 0.05571 | 0.4515 | scaled proprio (no physical unit; train may re-normalize) |
| `prev_action` | `[1024, 12]` | -6.668 | 14.62 | 1 | 4.308 | network action (pre action_scale; ~[-1,1] typical) |
| `prev_reward` | `[1024, 1]` | -0.2223 | 0.001496 | -0.06387 | 0.04006 | reward [dimensionless env units] |
| `action` | `[1024, 12]` | -6.668 | 14.62 | 0.9981 | 4.306 | network action (pre action_scale; ~[-1,1] typical) |
| `step_num` | `[1024]` | 0 | 31 | 6.921 | 5.858 | int steps within episode (0 = episode start) |

- ウィンドウ内の `step_num==0` 回数: **82**（複数エピソードをまたぐ連続窓）
- Go1 dataset 長（窓の数）: **624635**

## バッチ shape（Go1, batch_size=4）

| テンソル | shape |
|----------|-------|
| `observation` | `[4, 1024, 33]` |
| `prev_action` | `[4, 1024, 12]` |
| `prev_reward` | `[4, 1024, 1]` |
| `action` | `[4, 1024, 12]` |
| `step_num` | `[4, 1024]` |

## トークン対応

- **1 ステップ = 1 トークン**（S/A/R を埋め込み連結）
- 入力アライメント: `(prev_reward, prev_action, observation) → action`
- emb: obs 127 + action 127 + reward 2 = **256**（`train_config.yaml`）

詳細 JSON: `results/batch_sample.json`
