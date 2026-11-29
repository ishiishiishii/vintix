# B1: Same input → expert output difference

学習コード未変更。各機の ActorCritic を CPU で読み、**同じ 45 次元観測**を入れて行動を比較。

## チェックポイント

| robot | ckpt | action_scale |
|-------|-----:|-------------:|
| Go1 | 2000 | 0.25 |
| Go2 | 1000 | 0.25 |
| A1 | 350 | 0.25 |
| MiniCheetah | 2990 | 0.25 |

## 主な数値（平均ペアワイズ L2、対角除く）

| set | n | action raw | offset [rad] | target [rad] | Unitree-only offset [rad] |
|-----|--:|----------:|-------------:|-------------:|--------------------------:|
| synthetic | 8 | 4.493 | 1.123 | 3.912 | 0.732 |
| go1_late | 2000 | 4.821 | 1.205 | 3.810 | 0.905 |
| pool_late | 2000 | 4.638 | 1.160 | 3.764 | 0.763 |

## 読み方

- **action raw**: ネットワーク出力（PD 前）。`target = clip(action)*0.25 + default`
- **offset [rad]**: `action * action_scale`（相対目標）。4 機とも scale=0.25
- **target [rad]**: 絶対関節目標 = offset + 機体ごとの default。MiniCheetah は thigh/calf の default 符号が逆のため絶対値差が大きく出やすい
- **Unitree-only**: Go1/Go2/A1 の 3 機間だけ（default 符号が近い）

相対オフセットでも差が大きい → 単なる姿勢オフセット差ではなく、戦略／制御構造の差の候補。

