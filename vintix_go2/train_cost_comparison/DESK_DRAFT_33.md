# Go1 PPO と Vintix の学習コスト（確定）

Issue: [#33](https://github.com/ishiishiishii/vintix/issues/33)
Notion: [PPOとVintixの訓練コスト・モデル規模比較](https://www.notion.so/42bd65e6123f811f8ee3e8544fa0e763)

2026-12-09 に保存ファイルを数え直した。2000 イテレーションと、別データの Vintix は比較から外した。Vintix は Go1 の履歴だけで学習した `go1_data1M_5epochs` を指す。

## 結果

| 項目 | Go1 PPO（model_300） | Vintix |
|---|---:|---:|
| パラメータ | 377,241 | 1,231,706 |
| 重みの更新 | 6,020 | 6,090 |
| 環境とのやり取り | 3,698,688 ステップ | 履歴 10,004,367 遷移 |
| 壁時計 | 0.88 時間 | 約 1.83 時間（エポック 0 は間隔からの推定） |

パラメータ比は 1,231,706 / 377,241 = 3.27。

## 数え方

### PPO
- 設定: `Genesis/logs/go1-walking/cfgs.pkl`。`num_steps_per_env=24`、`num_learning_epochs=5`、`num_mini_batches=4`、`max_iterations=2001`。
- 並列環境数は pkl に無い。TensorBoard の `fps × (収集+更新) / 24` が全イテレーションで 511.4〜512.0。この実行は **512**。コード既定の 4096 ではない。24 ステップごとの歩き方は、この環境数とは別に下の節。
- `model_300.pt` の `iter` は 300。ループは 0 始まりなので収集と更新は 301 回。
- 環境ステップ 301×512×24 = 3,698,688。重み更新 301×20 = 6,020。
- 壁時計はイテレーション 0 の開始から 300 の終了まで 0.878 時間。収集と更新の合計は 0.832 時間。
- パラメータは `model_state_dict` の要素数。actor 189,324、critic 187,905、std 12。

### Vintix
- チェックポイント: `same_body_scale_zeroshot/models/go1_data1M_5epochs/go1_data1M_5epochs/0004_epoch/model.pth`（1,231,706）。
- ログ `same_body_scale_zeroshot/logs/train_go1.log`: サンプル 78,003、バッチ 8、steps/epoch 9,750、epoch 5。`Total updates: 48750` はデータローダの回数。
- `grad_accum_steps=8` で、`step_num` が 8 の倍数のときだけ `optimizer.step`。1 epoch 1,218 回、5 epoch で 6,090 回。
- 履歴: `data/go1_trajectories/trajectories_env_*.json` の `total_transitions` 合計 10,004,367。
- 壁時計: 0000→0004 の 4 間隔は 21.94〜21.99 分。0000 はエポック 0 の終了時に上書きされるので、エポック 0 も同じ 22.0 分として 1.83 時間。

## 24 ステップごとに何が起きるか

各環境は、転ぶか約 20 秒に達するまで歩き続ける。24 ステップごとに、その間に貯めた経験だけで重みを更新する。

1 ステップは、方策が行動を 1 つ出し、シミュレータが物理を 1 回進めること。制御周期は 0.02 秒なので、24 ステップは 0.48 秒分。

1 イテレーションは次の 3 つで 1 セット。

1. 各環境が、いまの重みで 24 回行動する。その経験が空のバッファに入る。
2. バッファが埋まったら、その中身だけで重みを 20 回更新する（学習 5 周 × ミニバッチ 4）。このあいだは `env.step` を呼ばず、シミュレータは止まる。ロボットの姿勢はそのまま。
3. 学習が終わると `storage.clear()` でバッファを空にする。姿勢・速度・経過時間は残し、更新後の重みで次の 24 ステップを歩く。

バッファは、歩き始めから終わりまでを貯め続ける記録ではない。毎回ゼロから 24 ステップ分だけ貯め、学習後に捨て、次のイテレーションで貯め直す。残るのは重みと、各環境の体の状態。

24 ステップの終わりで、全員を初期姿勢に戻す処理はない。初期姿勢・関節速度 0・経過時間 0 に戻るのは、次のどちらかに当てはまった環境だけ。

- 胴体のロールまたはピッチの絶対値が 10 度を超えたとき。その環境だけ `reset_idx` で戻す。
- 経過ステップが 1000 を超えたとき（0.02 秒 × 1000 で約 20 秒。`episode_length_s=20`）。

この戻りが 24 ステップの途中で起きた環境は、その場で初期姿勢に戻り、同じバッファの残りの枠を新しい歩きで埋める。

学習の最初だけ、各環境の経過時間を 0〜20 秒の範囲でばらす（`init_at_random_ep_len=True`）。全員が同じ瞬間に 20 秒へ達しないようにするためで、24 ステップごとのリセットではない。歩く指令を引き直す間隔は 4 秒（200 ステップ）で、24 ステップとは別の周期。

`model_300.pt` は、このセットをカウンタ 0 から 300 まで終えた時点の重み。カウンタは 0 始まりなので、セットの回数は 301。

出典: `Genesis/examples/locomotion/train.py` の `num_steps_per_env=24` と `learn(..., init_at_random_ep_len=True)`、`go1_env.py` の `step` と `reset_idx`（`dt=0.02`）、`rsl_rl` の `OnPolicyRunner.learn` と `PPO.update`（末尾の `storage.clear()`）。


## 追記（2026-12-17・机上・#30/#29 パラメータ）

既存 ckpt の `model.pth` を CPU で要素数カウント（学習ジョブ未接触）。

| モデル | パラメータ数 | 備考 |
|---|---:|---|
| Go1 PPO `model_300` | 377,241 | 既報 |
| Vintix `go1_data1M_5epochs` | 1,231,706 | 本比較の正 |
| #30 obs-concat `0004_epoch` | **1,232,722** | body 連結で +1,016 |
| #29 morph-conditioned `0004_epoch` | **1,301,082** | body token 系で +69,376 |

Go1 のみ比較表の「Vintix」列は引き続き `go1_data1M`。#30/#29 は参考行。比較範囲の判断は従来どおり needs-decision。

## 追記（2026-12-18・机上・#30 追加学習の壁時計）

#30 obs-concat の追加 epoch（5→10、同一データ・同一設定）の実測。本比較表の正（`go1_data1M_5epochs` ≈1.83 h）とは別行。

| 項目 | 値 |
|------|-----|
| 区間 | start_epoch=5 → epochs=10（ckpt `0009_epoch`） |
| 壁時計 | **≈16.1 h**（2026-12-17 08:06 → 2026-12-18 00:14 UTC） |
| 1 epoch | ≈ **3.22 h**（連続 ckpt の mtime 間隔） |
| ログ | `dr_narrow_morph_obs_concat/logs/train_cont_to_10.log` / W&B offline `.../74m3fccu` |

`go1_data1M`（≈22 min/epoch）より 1 epoch が長い主因は、narrow 成功 65 体・`context_len=2048`・`steps/epoch=85280` 側のデータ規模差。公平比較の単位を揃える判断は従来どおり needs-decision。
